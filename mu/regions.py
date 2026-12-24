"""Fused-region descriptors and selection (Stage 3A/3C).

These types fix the contract the scheduler, executor, and planner share;
[the region contract](../docs/region-ir.md) records the rules.

`should_fuse_region` is the one selection seam: legality plus the measured
Stage 3C thresholds, called with the active backend by the scheduler (forward)
and backward seam. Structural matchers are backend-neutral. Below the
thresholds the composed path is selected, so short workloads do not regress;
unsupported shapes always fall back.
"""

from dataclasses import dataclass, field

__all__ = [
    "ATTENTION_MIN_SEQ",
    "ATTENTION_TILE",
    "LAYERNORM_MIN_COLS",
    "LAYERNORM_MIN_ELEMS",
    "MASK_KINDS",
    "SUPPORTED_DTYPES",
    "AttentionRegion",
    "LayerNormRegion",
    "MaskSpec",
    "attention_legal",
    "should_fuse_region",
]

MASK_KINDS = ("none", "additive", "causal")
SUPPORTED_DTYPES = ("float32",)


def _positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


@dataclass(frozen=True)
class MaskSpec:
    """Normalized mask description for an attention region.

    `none` and `causal` need no tensor; `additive` carries the broadcast shape
    of its bias. Bool and padding masks are not in the surface yet.
    """

    kind: str = "none"
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in MASK_KINDS:
            raise ValueError(
                f"mask kind must be one of {MASK_KINDS}, got {self.kind!r}"
            )
        if self.kind == "additive":
            if not self.shape:
                raise ValueError("additive mask needs a broadcast shape")
            for dim in self.shape:
                _positive("mask dim", dim)
        elif self.shape:
            raise ValueError(f"{self.kind} mask takes no shape, got {self.shape}")


@dataclass(frozen=True)
class AttentionRegion:
    """A self-attention chain described for region selection.

    Shapes are concrete in Stage 3.0; symbolic dims arrive with Stage 4. The
    numeric policy is explicit: storage (`dtype`), accumulation (`acc_dtype`,
    for QK and PV), and softmax statistics (`stat_dtype`) are descriptor
    fields, never guessed by an emitter.
    """

    batch: int
    heads: int
    seq: int
    head_dim: int
    dtype: str = "float32"
    acc_dtype: str = "float32"
    stat_dtype: str = "float32"
    mask: MaskSpec = field(default_factory=MaskSpec)

    def __post_init__(self) -> None:
        for name, value in (
            ("batch", self.batch),
            ("heads", self.heads),
            ("seq", self.seq),
            ("head_dim", self.head_dim),
        ):
            _positive(name, value)
        for field_name, dtype in (
            ("dtype", self.dtype),
            ("acc_dtype", self.acc_dtype),
            ("stat_dtype", self.stat_dtype),
        ):
            if dtype not in SUPPORTED_DTYPES:
                raise ValueError(
                    f"{field_name} must be one of {SUPPORTED_DTYPES}, got {dtype!r}"
                )

    @property
    def score_bytes(self) -> int:
        """Bytes of one `(B, H, S, S)` score tensor in the current dtype."""
        itemsize = 4 if self.dtype == "float32" else 0
        return self.batch * self.heads * self.seq * self.seq * itemsize


@dataclass(frozen=True)
class LayerNormRegion:
    """A row-wise LayerNorm chain described for region selection."""

    rows: int
    cols: int
    eps: float = 1e-5
    dtype: str = "float32"
    acc_dtype: str = "float32"

    def __post_init__(self) -> None:
        _positive("rows", self.rows)
        _positive("cols", self.cols)
        if isinstance(self.eps, bool) or not isinstance(self.eps, (int, float)):
            raise ValueError(f"eps must be a number, got {self.eps!r}")
        for field_name, dtype in (
            ("dtype", self.dtype),
            ("acc_dtype", self.acc_dtype),
        ):
            if dtype not in SUPPORTED_DTYPES:
                raise ValueError(
                    f"{field_name} must be one of {SUPPORTED_DTYPES}, got {dtype!r}"
                )


def attention_legal(
    desc: AttentionRegion, *, single_consumer: bool, keep: bool
) -> bool:
    """The Stage 3 legality matrix for one attention chain.

    A region is legal only when it is a float32 self-attention chain whose
    scores have exactly one consumer and which is not a `keep` boundary.
    """
    return (
        isinstance(desc, AttentionRegion)
        and desc.dtype in SUPPORTED_DTYPES
        and desc.mask.kind in MASK_KINDS
        and single_consumer
        and not keep
    )


ATTENTION_TILE = 32
# Measured crossover after the Stage 3.5a-1 region Matmul schedule: on the
# threaded composed path at (8, 8, S, 64), region wins time and memory at every
# tile-aligned size measured (S=32: 1.23x forward, 1.42x training; S>=128:
# 1.4-3.8x). 32 is the tile minimum, so every tile-divisible sequence selects
# the region; non-divisible short sequences keep the composed path.
ATTENTION_MIN_SEQ = 32
# Region LayerNorm only wins once columns are wide enough to amortize the loop
# and the total element count is >= 131072 (measured 2026-12-18).
LAYERNORM_MIN_ELEMS = 131072
LAYERNORM_MIN_COLS = 128


def should_fuse_region(
    desc: AttentionRegion | LayerNormRegion,
    *,
    single_consumer: bool,
    keep: bool,
    backend: str = "c",
    backward: bool = False,
) -> bool:
    """One policy seam for selecting the fused region.

    Legality plus the measured crossover thresholds and tile divisibility.
    Backend capability is delegated to descriptor-level
    `backend.supports_region_desc(desc)`; the policy thresholds stay here.
    """
    from mu.backends import get_backend

    backend_obj = get_backend(backend) if isinstance(backend, str) else backend
    supported, _reason = backend_obj.supports_region_desc(desc)
    if not supported:
        return False
    if backward:
        can_backward = getattr(backend_obj, "supports_backward_region_desc", None)
        if can_backward is not None:
            ok, _why = can_backward(desc)
            if not ok:
                return False
    if isinstance(desc, LayerNormRegion):
        if not single_consumer or keep:
            return False
        if desc.dtype not in SUPPORTED_DTYPES:
            return False
        return (
            desc.cols >= LAYERNORM_MIN_COLS
            and desc.rows * desc.cols >= LAYERNORM_MIN_ELEMS
        )
    if not attention_legal(desc, single_consumer=single_consumer, keep=keep):
        return False
    if desc.seq < ATTENTION_MIN_SEQ:
        return False
    return desc.seq % ATTENTION_TILE == 0
