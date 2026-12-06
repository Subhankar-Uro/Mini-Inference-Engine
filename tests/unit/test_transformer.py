from __future__ import annotations

import pytest
import torch

from mini_infer.model.config import (
    TransformerConfig,
)
from mini_infer.model.transformer import (
    MiniInferForCausalLM,
    MiniInferModel,
)


def tiny_config(
    *,
    tie_word_embeddings: bool = False,
) -> TransformerConfig:
    return TransformerConfig(
        hidden_size=64,
        intermediate_size=192,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        num_hidden_layers=3,
        max_position_embeddings=128,
        tie_word_embeddings=(
            tie_word_embeddings
        ),
    )


def test_model_hidden_state_shape() -> None:
    torch.manual_seed(42)

    config = tiny_config()

    model = MiniInferModel(
        config
    )

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (2, 16),
    )

    hidden_states = model(
        input_ids
    )

    assert hidden_states.shape == (
        2,
        16,
        config.hidden_size,
    )


def test_causal_lm_logits_shape() -> None:
    torch.manual_seed(42)

    config = tiny_config()

    model = MiniInferForCausalLM(
        config
    )

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (2, 16),
    )

    logits = model(
        input_ids
    )

    assert logits.shape == (
        2,
        16,
        config.vocab_size,
    )


def test_correct_number_of_layers() -> None:
    config = tiny_config()

    model = MiniInferModel(
        config
    )

    assert len(model.layers) == (
        config.num_hidden_layers
    )


def test_explicit_positions_match_automatic() -> None:
    torch.manual_seed(42)

    config = tiny_config()

    model = MiniInferForCausalLM(
        config
    )

    model.eval()

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    positions = (
        torch.arange(8)
        .unsqueeze(0)
        .expand(2, -1)
    )

    with torch.inference_mode():
        automatic = model(
            input_ids
        )

        explicit = model(
            input_ids,
            positions,
        )

    torch.testing.assert_close(
        automatic,
        explicit,
        rtol=1e-5,
        atol=1e-6,
    )


def test_future_tokens_do_not_change_prefix_logits() -> None:
    """
    Verify end-to-end causality.

    Two sequences have the same first three tokens,
    but different future tokens.

    Logits for positions 0, 1 and 2 must remain equal.
    """

    torch.manual_seed(42)

    config = tiny_config()

    model = MiniInferForCausalLM(
        config
    )

    model.eval()

    sequence_a = torch.tensor(
        [[1, 2, 3, 4, 5]],
        dtype=torch.long,
    )

    sequence_b = torch.tensor(
        [[1, 2, 3, 100, 101]],
        dtype=torch.long,
    )

    with torch.inference_mode():
        logits_a = model(
            sequence_a
        )

        logits_b = model(
            sequence_b
        )

    torch.testing.assert_close(
        logits_a[:, :3],
        logits_b[:, :3],
        rtol=1e-5,
        atol=1e-6,
    )


def test_tied_embeddings_share_storage() -> None:
    config = tiny_config(
        tie_word_embeddings=True
    )

    model = MiniInferForCausalLM(
        config
    )

    embedding_ptr = (
        model.model
        .embed_tokens
        .weight
        .data_ptr()
    )

    lm_head_ptr = (
        model.lm_head
        .weight
        .data_ptr()
    )

    assert embedding_ptr == lm_head_ptr


def test_invalid_input_rank_fails() -> None:
    model = MiniInferModel(
        tiny_config()
    )

    input_ids = torch.randint(
        0,
        128,
        (8,),
    )

    with pytest.raises(ValueError):
        model(input_ids)


def test_float_token_ids_fail() -> None:
    model = MiniInferModel(
        tiny_config()
    )

    input_ids = torch.randn(
        2,
        8,
    )

    with pytest.raises(TypeError):
        model(input_ids)


def test_sequence_too_long_fails() -> None:
    config = tiny_config()

    model = MiniInferModel(
        config
    )

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (
            1,
            config.max_position_embeddings
            + 1,
        ),
    )

    with pytest.raises(ValueError):
        model(input_ids)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_causal_lm_cuda_fp16() -> None:
    torch.manual_seed(42)

    config = TransformerConfig(
        hidden_size=256,
        intermediate_size=768,
        num_attention_heads=8,
        num_key_value_heads=2,
        vocab_size=512,
        num_hidden_layers=4,
        max_position_embeddings=128,
    )

    model = MiniInferForCausalLM(
        config
    ).to(
        device="cuda",
        dtype=torch.float16,
    )

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (2, 32),
        device="cuda",
    )

    with torch.inference_mode():
        logits = model(
            input_ids
        )

    assert logits.shape == (
        2,
        32,
        config.vocab_size,
    )

    assert logits.is_cuda
    assert logits.dtype == torch.float16
    assert torch.isfinite(logits).all()
