from __future__ import annotations

import pytest
import torch

from mini_infer.model.attention import (
    manual_causal_attention,
)
from mini_infer.model.gqa import (
    grouped_query_attention,
)


def expanded_gqa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """
    Reference implementation.

    Physically repeat KV heads so that standard MHA can
    process them.

    This is intentionally memory-inefficient and is used
    only for correctness testing.
    """

    query_heads = q.shape[1]
    kv_heads = k.shape[1]

    groups = query_heads // kv_heads

    k_expanded = torch.repeat_interleave(
        k,
        repeats=groups,
        dim=1,
    )

    v_expanded = torch.repeat_interleave(
        v,
        repeats=groups,
        dim=1,
    )

    return manual_causal_attention(
        q,
        k_expanded,
        v_expanded,
    )


def test_gqa_output_shape() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        2,
        12,
        16,
        64,
    )

    k = torch.randn(
        2,
        2,
        16,
        64,
    )

    v = torch.randn(
        2,
        2,
        16,
        64,
    )

    output = grouped_query_attention(
        q,
        k,
        v,
    )

    assert output.shape == q.shape


def test_gqa_matches_expanded_reference_cpu() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        2,
        12,
        16,
        64,
        dtype=torch.float32,
    )

    k = torch.randn(
        2,
        2,
        16,
        64,
        dtype=torch.float32,
    )

    v = torch.randn(
        2,
        2,
        16,
        64,
        dtype=torch.float32,
    )

    actual = grouped_query_attention(
        q,
        k,
        v,
    )

    expected = expanded_gqa_reference(
        q,
        k,
        v,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_gqa_attention_probabilities_sum_to_one() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        1,
        12,
        8,
        32,
    )

    k = torch.randn(
        1,
        2,
        8,
        32,
    )

    v = torch.randn(
        1,
        2,
        8,
        32,
    )

    _, weights = grouped_query_attention(
        q,
        k,
        v,
        return_weights=True,
    )

    sums = weights.sum(
        dim=-1
    )

    torch.testing.assert_close(
        sums,
        torch.ones_like(sums),
        rtol=1e-6,
        atol=1e-6,
    )


def test_gqa_future_probabilities_zero() -> None:
    torch.manual_seed(42)

    sequence = 8

    q = torch.randn(
        1,
        12,
        sequence,
        32,
    )

    k = torch.randn(
        1,
        2,
        sequence,
        32,
    )

    v = torch.randn(
        1,
        2,
        sequence,
        32,
    )

    _, weights = grouped_query_attention(
        q,
        k,
        v,
        return_weights=True,
    )

    future_mask = torch.triu(
        torch.ones(
            sequence,
            sequence,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    future_values = weights[
        ...,
        future_mask,
    ]

    assert torch.count_nonzero(
        future_values
    ).item() == 0


def test_gqa_supports_single_token_decode() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        2,
        12,
        1,
        64,
    )

    k = torch.randn(
        2,
        2,
        128,
        64,
    )

    v = torch.randn(
        2,
        2,
        128,
        64,
    )

    output = grouped_query_attention(
        q,
        k,
        v,
    )

    assert output.shape == (
        2,
        12,
        1,
        64,
    )


def test_mha_is_special_case_of_gqa() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        1,
        8,
        16,
        32,
    )

    k = torch.randn(
        1,
        8,
        16,
        32,
    )

    v = torch.randn(
        1,
        8,
        16,
        32,
    )

    gqa_output = grouped_query_attention(
        q,
        k,
        v,
    )

    mha_output = manual_causal_attention(
        q,
        k,
        v,
    )

    torch.testing.assert_close(
        gqa_output,
        mha_output,
        rtol=1e-5,
        atol=1e-6,
    )


def test_mqa_is_supported() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        1,
        8,
        16,
        32,
    )

    k = torch.randn(
        1,
        1,
        16,
        32,
    )

    v = torch.randn(
        1,
        1,
        16,
        32,
    )

    output = grouped_query_attention(
        q,
        k,
        v,
    )

    assert output.shape == q.shape


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_gqa_cuda_fp16() -> None:
    torch.manual_seed(42)

    device = torch.device("cuda")

    q = torch.randn(
        2,
        12,
        32,
        128,
        dtype=torch.float16,
        device=device,
    )

    k = torch.randn(
        2,
        2,
        32,
        128,
        dtype=torch.float16,
        device=device,
    )

    v = torch.randn(
        2,
        2,
        32,
        128,
        dtype=torch.float16,
        device=device,
    )

    actual = grouped_query_attention(
        q,
        k,
        v,
    )

    expected = expanded_gqa_reference(
        q,
        k,
        v,
    )

    assert actual.is_cuda
    assert actual.dtype == torch.float16

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-3,
    )


def test_invalid_head_ratio_fails() -> None:
    q = torch.randn(
        1,
        10,
        8,
        32,
    )

    k = torch.randn(
        1,
        3,
        8,
        32,
    )

    v = torch.randn(
        1,
        3,
        8,
        32,
    )

    with pytest.raises(ValueError):
        grouped_query_attention(
            q,
            k,
            v,
        )


def test_kv_head_counts_must_match() -> None:
    q = torch.randn(
        1,
        8,
        8,
        32,
    )

    k = torch.randn(
        1,
        2,
        8,
        32,
    )

    v = torch.randn(
        1,
        4,
        8,
        32,
    )

    with pytest.raises(ValueError):
        grouped_query_attention(
            q,
            k,
            v,
        )
