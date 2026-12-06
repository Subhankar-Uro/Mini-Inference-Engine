from __future__ import annotations

import pytest
import torch

from mini_infer.model.block import (
    TransformerDecoderBlock,
)
from mini_infer.model.config import (
    TransformerConfig,
)


def small_config() -> TransformerConfig:
    return TransformerConfig(
        hidden_size=256,
        intermediate_size=768,
        num_attention_heads=8,
        num_key_value_heads=2,
    )


def test_decoder_block_output_shape() -> None:
    torch.manual_seed(42)

    block = TransformerDecoderBlock(
        small_config()
    )

    x = torch.randn(
        2,
        16,
        256,
    )

    output = block(x)

    assert output.shape == x.shape


def test_decoder_block_returns_attention_weights() -> None:
    torch.manual_seed(42)

    block = TransformerDecoderBlock(
        small_config()
    )

    x = torch.randn(
        2,
        8,
        256,
    )

    output, weights = block(
        x,
        return_attention_weights=True,
    )

    assert output.shape == x.shape

    assert weights.shape == (
        2,
        8,
        8,
        8,
    )


def test_zero_transformations_leave_residual_unchanged() -> None:
    """
    If both attention and MLP transformations produce zero,
    the residual connections should make the entire block
    behave like the identity function.
    """

    torch.manual_seed(42)

    block = TransformerDecoderBlock(
        small_config()
    )

    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()

    x = torch.randn(
        2,
        8,
        256,
    )

    output = block(x)

    torch.testing.assert_close(
        output,
        x,
    )


def test_decoder_block_output_is_finite() -> None:
    torch.manual_seed(42)

    block = TransformerDecoderBlock(
        small_config()
    )

    x = torch.randn(
        4,
        32,
        256,
    )

    output = block(x)

    assert torch.isfinite(output).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_decoder_block_cuda_fp16() -> None:
    torch.manual_seed(42)

    config = TransformerConfig(
        hidden_size=768,
        intermediate_size=2048,
        num_attention_heads=12,
        num_key_value_heads=2,
    )

    block = TransformerDecoderBlock(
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

    output = block(x)

    assert output.shape == x.shape
    assert output.is_cuda
    assert output.dtype == torch.float16
    assert torch.isfinite(output).all()
