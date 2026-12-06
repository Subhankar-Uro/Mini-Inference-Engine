from __future__ import annotations

import pytest
import torch

from mini_infer.model.config import (
    TransformerConfig,
)
from mini_infer.model.self_attention import (
    SelfAttention,
)


def small_config() -> TransformerConfig:
    return TransformerConfig(
        hidden_size=256,
        intermediate_size=768,
        num_attention_heads=8,
        num_key_value_heads=2,
    )


def test_attention_projection_shapes() -> None:
    config = small_config()

    module = SelfAttention(config)

    assert module.q_proj.weight.shape == (
        256,
        256,
    )

    assert module.k_proj.weight.shape == (
        64,
        256,
    )

    assert module.v_proj.weight.shape == (
        64,
        256,
    )

    assert module.o_proj.weight.shape == (
        256,
        256,
    )


def test_self_attention_output_shape() -> None:
    torch.manual_seed(42)

    module = SelfAttention(
        small_config()
    )

    x = torch.randn(
        2,
        16,
        256,
    )

    output = module(x)

    assert output.shape == x.shape


def test_self_attention_returns_weights() -> None:
    torch.manual_seed(42)

    module = SelfAttention(
        small_config()
    )

    x = torch.randn(
        2,
        16,
        256,
    )

    output, weights = module(
        x,
        return_attention_weights=True,
    )

    assert output.shape == x.shape

    assert weights.shape == (
        2,
        8,
        16,
        16,
    )


def test_explicit_positions_match_automatic() -> None:
    torch.manual_seed(42)

    module = SelfAttention(
        small_config()
    )

    x = torch.randn(
        2,
        8,
        256,
    )

    automatic = module(x)

    positions = (
        torch.arange(8)
        .unsqueeze(0)
        .expand(2, -1)
    )

    explicit = module(
        x,
        positions,
    )

    torch.testing.assert_close(
        automatic,
        explicit,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_self_attention_cuda_fp16() -> None:
    torch.manual_seed(42)

    config = TransformerConfig(
        hidden_size=768,
        intermediate_size=2048,
        num_attention_heads=12,
        num_key_value_heads=2,
    )

    module = SelfAttention(
        config
    ).to(
        device="cuda",
        dtype=torch.float16,
    )

    x = torch.randn(
        2,
        32,
        768,
        device="cuda",
        dtype=torch.float16,
    )

    output = module(x)

    assert output.shape == x.shape
    assert output.is_cuda
    assert output.dtype == torch.float16
    assert torch.isfinite(output).all()


def test_invalid_hidden_shape() -> None:
    module = SelfAttention(
        small_config()
    )

    x = torch.randn(
        2,
        16,
        128,
    )

    with pytest.raises(ValueError):
        module(x)

