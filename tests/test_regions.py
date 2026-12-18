"""Stage 3.0 region contract: mask/descriptor validation and legality.

No fused region is implemented yet, so `should_fuse_region` must keep selecting
the composed path even for a legal descriptor. These tests pin the rules the
scheduler, route, and planner will share in Stage 3A.
"""

import pytest

from mu.regions import (
    AttentionRegion,
    LayerNormRegion,
    MaskSpec,
    attention_legal,
    should_fuse_region,
)


def _desc(**kwargs):
    base = {"batch": 8, "heads": 8, "seq": 1024, "head_dim": 64}
    base.update(kwargs)
    return AttentionRegion(**base)


def test_mask_defaults_to_none():
    assert MaskSpec().kind == "none"
    assert MaskSpec().shape == ()


@pytest.mark.parametrize("kind", ["none", "additive", "causal"])
def test_mask_kinds_accept_the_supported_surface(kind):
    shape = (1, 8, 1, 1024) if kind == "additive" else ()
    assert MaskSpec(kind, shape).kind == kind


@pytest.mark.parametrize("kind", ["bool", "padding", "window", "varlen", ""])
def test_unknown_mask_kind_rejected(kind):
    with pytest.raises(ValueError, match="mask kind"):
        MaskSpec(kind)


def test_additive_mask_needs_a_shape():
    with pytest.raises(ValueError, match="broadcast shape"):
        MaskSpec("additive")


def test_non_additive_mask_rejects_a_shape():
    with pytest.raises(ValueError, match="takes no shape"):
        MaskSpec("causal", (1, 1, 8, 8))


def test_mask_shape_dims_must_be_positive_ints():
    with pytest.raises(ValueError, match="mask dim"):
        MaskSpec("additive", (1, 8, 0, 1024))


def test_descriptor_rejects_non_positive_dims():
    with pytest.raises(ValueError, match="seq"):
        _desc(seq=0)


def test_descriptor_rejects_unsupported_dtype():
    with pytest.raises(ValueError, match="dtype"):
        _desc(dtype="float16")


def test_score_bytes_counts_the_s_x_s_tensor():
    # B*H*S^2*4 = 8*8*1024*1024*4 = 256 MiB
    assert _desc(seq=1024).score_bytes == 256 * 2**20


@pytest.mark.parametrize(
    ("single_consumer", "keep", "expected"),
    [
        (True, False, True),
        (False, False, False),
        (True, True, False),
        (False, True, False),
    ],
)
def test_legality_matrix(single_consumer, keep, expected):
    assert (
        attention_legal(_desc(), single_consumer=single_consumer, keep=keep) is expected
    )


def test_policy_selects_legal_long_attention_on_cpu():
    below = _desc()  # seq=1024 is below the measured training crossover
    long = _desc(seq=2048)
    assert should_fuse_region(below, single_consumer=True, keep=False) is False
    assert should_fuse_region(long, single_consumer=True, keep=False) is True
    assert should_fuse_region(long, single_consumer=False, keep=False) is False
    assert should_fuse_region(long, single_consumer=True, keep=True) is False
    assert should_fuse_region(_desc(seq=128), single_consumer=True, keep=False) is False
    assert should_fuse_region(_desc(seq=300), single_consumer=True, keep=False) is False
    assert (
        should_fuse_region(long, single_consumer=True, keep=False, backend="metal")
        is False
    )


def test_layernorm_policy_selects_large_float32():
    big = LayerNormRegion(1024, 128)
    assert should_fuse_region(big, single_consumer=True, keep=False) is True
    # Below the element threshold, or too narrow even at large element count.
    assert (
        should_fuse_region(LayerNormRegion(512, 128), single_consumer=True, keep=False)
        is False
    )
    assert (
        should_fuse_region(LayerNormRegion(8192, 64), single_consumer=True, keep=False)
        is False
    )
    assert (
        should_fuse_region(LayerNormRegion(8, 8), single_consumer=True, keep=False)
        is False
    )
    assert should_fuse_region(big, single_consumer=True, keep=True) is False
    assert (
        should_fuse_region(big, single_consumer=True, keep=False, backend="metal")
        is False
    )
    with pytest.raises(ValueError, match="rows"):
        LayerNormRegion(0, 4)
    with pytest.raises(ValueError, match="dtype"):
        LayerNormRegion(4, 4, dtype="float16")
