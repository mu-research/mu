"""Metal device seam: discovery and Objective-C++ extension compilation.

The Metal C/Objective-C++ runtime lives in `mu/backends/metal/runtime.mm` and is
compiled lazily with the system `clang++` into the user kernel cache. Non-Darwin
hosts never compile or load it. `has_metal()` is the single availability probe.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path
from types import ModuleType
from typing import Any

__all__ = [
    "MetalCompiler",
    "has_metal",
    "metal_cache_dir",
    "metal_compiler",
    "metal_device_info",
    "metal_limits",
]

_IS_DARWIN: bool = sys.platform == "darwin"
_FLAGS = (
    "-std=c++17",
    "-O2",
    "-fobjc-arc",
    "-bundle",
    "-undefined",
    "dynamic_lookup",
)
_LOCK = threading.Lock()
_LOADED: ModuleType | None = None
_LOAD_ERROR: Exception | None = None


def metal_cache_dir() -> str:
    env = os.environ.get("MU_METAL_CACHE") or os.environ.get("MU_KERNEL_CACHE")
    if env:
        root = Path(env) / "metal"
    else:
        root = Path.home() / "Library" / "Caches" / "mu" / "metal"
    return str(root)


def _runtime_source() -> Path:
    return Path(__file__).resolve().parent.parent / "backends" / "metal" / "runtime.mm"


def _tool_version() -> str:
    try:
        out = subprocess.run(
            ["clang++", "--version"], check=True, capture_output=True, text=True
        )
        return out.stdout.splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("clang++ is required for the Metal runtime") from exc


def _sdk_path() -> str:
    try:
        out = subprocess.run(
            ["xcrun", "--show-sdk-path"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


class MetalCompiler:
    """Compile/cache the Objective-C++ Metal extension with system `clang++`."""

    compile_count = 0
    cache_hits = 0

    def __init__(self) -> None:
        self.compile_count = 0
        self.cache_hits = 0

    @staticmethod
    def artifact_path() -> Path:
        source = _runtime_source().read_text(encoding="utf-8")
        include = sysconfig.get_paths()["include"]
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        key_src = "\0".join(
            (
                source,
                _tool_version(),
                _sdk_path(),
                include,
                ext_suffix,
                *_FLAGS,
            )
        )
        key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()
        return Path(metal_cache_dir()) / f"_metal_runtime_{key}{ext_suffix}"

    def load(self) -> ModuleType:
        global _LOADED, _LOAD_ERROR
        if not _IS_DARWIN:
            raise RuntimeError("Metal runtime is only available on macOS")
        with _LOCK:
            if _LOADED is not None:
                self.cache_hits += 1
                return _LOADED
            try:
                path = self.artifact_path()
                cache_hit = path.exists()
                if not cache_hit:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    include = sysconfig.get_paths()["include"]
                    source = _runtime_source()
                    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
                    cmd = [
                        "clang++",
                        *_FLAGS,
                        f"-I{include}",
                        "-framework",
                        "Metal",
                        "-framework",
                        "Foundation",
                        "-o",
                        str(tmp),
                        str(source),
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    if proc.returncode != 0:
                        tmp.unlink(missing_ok=True)
                        raise RuntimeError(
                            "Metal runtime compile failed:\n" + proc.stderr.strip()
                        )
                    os.replace(tmp, path)
                spec = importlib.util.spec_from_file_location("_metal_runtime", path)
                if spec is None or spec.loader is None:
                    raise RuntimeError("could not create Metal runtime spec")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _LOADED = module
                self.cache_hits += int(cache_hit)
                self.compile_count += int(not cache_hit)
                MetalCompiler.cache_hits += int(cache_hit)
                MetalCompiler.compile_count += int(not cache_hit)
                return module
            except Exception as exc:  # noqa: BLE001 - cached for has_metal()
                _LOAD_ERROR = exc
                raise

    @staticmethod
    def available() -> bool:
        if not _IS_DARWIN:
            return False
        try:
            module = metal_compiler().load()
            return bool(module.available())
        except Exception:  # noqa: BLE001 - unavailable host/toolchain means skip
            return False

    @staticmethod
    def device_info() -> dict[str, Any]:
        module = metal_compiler().load()
        return dict(module.device_info())

    @staticmethod
    def limits() -> dict[str, Any]:
        info = MetalCompiler.device_info()
        width, height, depth = info.get("max_threads_per_threadgroup", (1, 1, 1))
        return {
            "device_name": info.get("name", ""),
            "recommended_max_working_set_size": int(
                info.get("recommended_max_working_set_size", 0)
            ),
            "max_threadgroup_memory_length": int(
                info.get("max_threadgroup_memory_length", 0)
            ),
            "max_threads_per_threadgroup": (int(width), int(height), int(depth)),
            "has_unified_memory": bool(info.get("has_unified_memory", False)),
        }


_DEFAULT_COMPILER: MetalCompiler | None = None


def metal_compiler() -> MetalCompiler:
    global _DEFAULT_COMPILER
    if _DEFAULT_COMPILER is None:
        _DEFAULT_COMPILER = MetalCompiler()
    return _DEFAULT_COMPILER


def has_metal() -> bool:
    return MetalCompiler.available()


def metal_device_info() -> dict[str, Any]:
    return MetalCompiler.device_info()


def metal_limits() -> dict[str, Any]:
    return MetalCompiler.limits()
