from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mini_infer.model.attention import (
    build_causal_mask,
    manual_causal_attention,
)


def test_square_causal_mask() -> None:
    actual = build_causal_mask(
        4,
        4,
        device="cpu",
    )

    expected = torch.tensor(
        [
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ]
    )

    torch.testing.assert_close(
        actual,
        expected,
    )


def test_decode_causal_mask() -> None:
    """
    Simulate chunked decoding.

    Five keys exist in the KV cache.

    We are processing the final two query positions:

        query absolute position 3
        query absolute position 4
    """

    actual = build_causal_mask(
        query_length=2,
        key_length=5,
        device="cpu",
    )

    expected = torch.tensor(
        [
            [True, True, True, True, False],
            [True, True, True, True, True],
        ]
    )

    torch.testing.assert_close(
        actual,
        expected,
    )


def test_single_token_decode_can_see_entire_cache() -> None:
    mask = build_causal_mask(
        query_length=1,
        key_length=8,
        device="cpu",
    )

    assert mask.shape == (1, 8)

    assert mask.all()


def test_attention_output_shape() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        2,
        4,
        16,
        64,
    )

    k = torch.randn(
        2,
        4,
        16,
        64,
    )

    v = torch.randn(
        2,
        4,
        16,
        64,
    )

    output = manual_causal_attention(
        q,
        k,
        v,
    )

    assert output.shape == q.shape


def test_future_attention_probabilities_are_zero() -> None:
    torch.manual_seed(42)

    sequence = 8

    q = torch.randn(
        1,
        2,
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

    _, weights = manual_causal_attention(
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


def test_attention_probabilities_sum_to_one() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        2,
        4,
        12,
        32,
    )

    k = torch.randn(
        2,
        4,
        12,
        32,
    )

    v = torch.randn(
        2,
        4,
        12,
        32,
    )

    _, weights = manual_causal_attention(
        q,
        k,
        v,
        return_weights=True,
    )

    probability_sums = weights.sum(
        dim=-1
    )

    expected = torch.ones_like(
        probability_sums
    )

    torch.testing.assert_close(
        probability_sums,
        expected,
        rtol=1e-6,
        atol=1e-6,
    )


def test_attention_matches_pytorch_sdpa_cpu() -> None:
    torch.manual_seed(42)

    q = torch.randn(
        2,
        4,
        16,
        64,
        dtype=torch.float32,
    )

    k = torch.randn(
        2,
        4,
        16,
        64,
        dtype=torch.float32,
    )

    v = torch.randn(
        2,
        4,
        16,
        64,
        dtype=torch.float32,
    )

    actual = manual_causal_attention(
        q,
        k,
        v,
    )

    expected = F.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=0.0,
        is_causal=True,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_attention_cuda_fp16() -> None:
    torch.manual_seed(42)

    device = torch.device("cuda")

    q = torch.randn(
        2,
        8,
        32,
        64,
        dtype=torch.float16,
        device=device,
    )

    k = torch.randn(
        2,
        8,
        32,
        64,
        dtype=torch.float16,
        device=device,
    )

    v = torch.randn(
        2,
        8,
        32,
        64,
        dtype=torch.float16,
        device=device,
    )

    actual = manual_causal_attention(
        q,
        k,
        v,
    )

    expected = F.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=0.0,
        is_causal=True,
    )

    assert actual.is_cuda

    assert actual.dtype == torch.float16

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-2,
        atol=2e-2,
    )


def test_mismatched_head_counts_fail() -> None:
    q = torch.randn(
        1,
        8,
        4,
        32,
    )

    k = torch.randn(
        1,
        2,
        4,
        32,
    )

    v = torch.randn(
        1,
        2,
        4,
        32,
    )

    with pytest.raises(ValueError):
        manual_causal_attention(
            q,
            k,
            v,
        )


def test_query_cannot_be_longer_than_keys() -> None:
    with pytest.raises(ValueError):
        build_causal_mask(
            query_length=5,
            key_length=4,
            device="cpu",
        )
