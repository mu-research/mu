"""CPU device seam: allocation and compilation for one host.

`CpuAllocator` owns host memory (`bytearray`, native little-endian).
`CpuCompiler` turns C sources into loaded shared libraries (single sources
or one bundled translation unit), cached on disk by content hash and
in-process by the same key. `CpuDevice` composes the two.

Backends produce labeled C sources; they never compile, load, or allocate.
They call this device instead (see `backends/c/`). Launching is the
compiled artifact's own `ctypes` call; this device provides the allocation
and the callable.
"""

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile


def _artifact_key(source: str) -> str:
    """Content hash of the source plus the flags it will be compiled with."""
    h = hashlib.sha256(source.encode())
    h.update(b"\x00".join(f.encode() for f in _CODEGEN_FLAGS))
    return h.hexdigest()


class CpuAllocator:
    """Host memory: fresh zeroed bytes of an exact size."""

    def alloc(self, nbytes: int) -> bytearray:
        """Fresh zeroed host bytes of an exact size."""
        if nbytes < 0:
            raise ValueError(f"cannot allocate {nbytes} bytes")
        return bytearray(nbytes)


_LIBM = [] if sys.platform == "darwin" else ["-lm"]

# Kernel codegen flags. Part of the artifact identity: changing a flag
# must miss the cache, or an old -O2 library would satisfy an -O3 build.
_CODEGEN_FLAGS = ("-O2", "-fno-math-errno", "-ffp-contract=off")


class CpuCompiler:
    """System-compiler backend: C source -> loaded shared library.

    `compile_source` builds one source file; `bundle_and_load` links many
    renamed sources into one translation unit (one clang invocation, one
    `dlopen`). Both are cached on disk by content hash, so repeat processes
    pay one load, and in-process by the same key. Object-file helpers
    (`compile_object`/`link_bundle`) exist for a future parallel build;
    nothing uses them on the hot path today.
    """

    def __init__(self) -> None:
        self._libs: dict[str, ctypes.CDLL] = {}
        self.compile_count = 0

    @staticmethod
    def cache_dir() -> str:
        """Disk cache root, overridable via `MU_KERNEL_CACHE`."""
        return os.environ.get(
            "MU_KERNEL_CACHE",
            os.path.join(tempfile.gettempdir(), "mu_kernels"),
        )

    @staticmethod
    def _compiler() -> str:
        for name in ("cc", "gcc", "clang"):
            path = shutil.which(name)
            if path:
                return path
        raise RuntimeError("no C compiler found (tried cc, gcc, clang)")

    def _cmd(self, *extra: str) -> list[str]:
        return [self._compiler(), *_CODEGEN_FLAGS, *extra]

    def compile_source(self, source: str) -> ctypes.CDLL:
        """Compile one C source to a cached shared library."""
        key = _artifact_key(source)
        if key in self._libs:
            return self._libs[key]
        cache = self.cache_dir()
        os.makedirs(cache, exist_ok=True)
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        c_path = os.path.join(cache, key + ".c")
        so_path = os.path.join(cache, key + ext)
        if not os.path.exists(so_path):
            with open(c_path, "w") as f:
                f.write(source)
            flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            try:
                subprocess.run(
                    self._cmd(flag, "-o", so_path, c_path, *_LIBM),
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"C compile failed:\n{e.stderr}") from e
        lib = ctypes.CDLL(so_path)
        self._libs[key] = lib
        self.compile_count += 1
        return lib

    @staticmethod
    def rename_kernel(source: str, name: str) -> str:
        """Rename the single `void kernel(` definition so bundles link."""
        found = source.count("void kernel(")
        if found != 1:
            raise ValueError(
                f"expected exactly one kernel definition to rename, found {found}"
            )
        return source.replace("void kernel(", f"void {name}(", 1)

    def _object_path(self, source: str) -> tuple[str, str]:
        key = _artifact_key(source)
        return os.path.join(self.cache_dir(), "objects", key + ".o"), key

    def compile_object(self, source: str) -> tuple[str, str]:
        """Compile one source to a cached object file (future parallel build)."""
        path, key = self._object_path(source)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as f:
                f.write(source)
                c_path = f.name
            try:
                subprocess.run(
                    self._cmd("-c", "-fPIC", "-o", path, c_path),
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"C compile failed:\n{e.stderr}") from e
            finally:
                os.unlink(c_path)
        return path, key

    def link_bundle(self, obj_paths: list[str], out_path: str) -> str:
        """Link object files into one shared library."""
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        try:
            subprocess.run(
                [self._compiler(), "-shared", "-o", out_path, *obj_paths, *_LIBM],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"C link failed:\n{e.stderr}") from e
        return out_path

    @staticmethod
    def load_bundled(so_path: str, func: str):
        """Load one symbol from an already-built bundle."""
        return getattr(ctypes.CDLL(so_path), func)

    def bundle_and_load(self, sources: list[str]) -> tuple[ctypes.CDLL, list[str]]:
        """Compile many sources as one translation unit; one clang, one dlopen."""
        renamed = [self.rename_kernel(src, f"mu_k{i}") for i, src in enumerate(sources)]
        bundle_src = "\n".join(renamed)
        key = _artifact_key(bundle_src)
        if key in self._libs:
            return self._libs[key], [f"mu_k{i}" for i in range(len(sources))]
        cache = os.path.join(self.cache_dir(), "bundles")
        os.makedirs(cache, exist_ok=True)
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        c_path = os.path.join(cache, key + ".c")
        so_path = os.path.join(cache, key + ext)
        if not os.path.exists(so_path):
            with open(c_path, "w") as f:
                f.write(bundle_src)
            flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            try:
                subprocess.run(
                    self._cmd(flag, "-o", so_path, c_path, *_LIBM),
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"C bundle compile failed:\n{e.stderr}") from e
        lib = ctypes.CDLL(so_path)
        self._libs[key] = lib
        self.compile_count += 1
        return lib, [f"mu_k{i}" for i in range(len(sources))]


class CpuDevice:
    """One host: allocator plus compiler, composed for backends to call."""

    def __init__(self) -> None:
        self.allocator = CpuAllocator()
        self.compiler = CpuCompiler()

    def allocate(self, nbytes: int) -> bytearray:
        """Allocate host bytes via the composed allocator."""
        return self.allocator.alloc(nbytes)

    def build(self, sources: list[str]) -> tuple[ctypes.CDLL, list[str]]:
        """Bundle-and-load via the composed compiler."""
        return self.compiler.bundle_and_load(sources)
