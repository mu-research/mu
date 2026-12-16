"""Fused-region descriptors and selection (Stage 3.0).

No region is built or lowered yet. These types fix the contract that the
scheduler, executor, and planner will share when the first fused region lands;
[the region contract](../docs/region-ir.md) records the rules.

`should_fuse_region` is the one selection seam. Until Stage 3A ships a fused
lowerer it returns False, so every graph keeps the composed path.
"""

from dataclasses import dataclass, field

__all__ = [
    "MASK_KINDS",
    "SUPPORTED_DTYPES",
    "AttentionRegion",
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


def should_fuse_region(
    desc: AttentionRegion,
    *,
    single_consumer: bool,
    keep: bool,
    backend: str = "c",
) -> bool:
    """One policy seam for selecting the fused region.

    Stage 3.0 defines the seam only: no fused lowerer exists, so nothing is
    selected. Stage 3A returns `attention_legal(...)` combined with the measured
    short-sequence threshold here; no caller compares shapes itself.
    """
    return False
