from __future__ import annotations

import pytest
import torch

from mini_infer.model.cache import KVCache
from mini_infer.model.config import (
    TransformerConfig,
)
from mini_infer.model.transformer import (
    MiniInferForCausalLM,
)


def tiny_model() -> MiniInferForCausalLM:
    torch.manual_seed(42)

    config = TransformerConfig(
        hidden_size=64,
        intermediate_size=192,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        num_hidden_layers=3,
        max_position_embeddings=128,
    )

    model = MiniInferForCausalLM(
        config
    )

    model.eval()

    return model


def test_kv_cache_properties() -> None:
    key = torch.randn(
        2,
        4,
        16,
        32,
    )

    value = torch.randn(
        2,
        4,
        16,
        32,
    )

    cache = KVCache(
        key=key,
        value=value,
    )

    assert cache.batch_size == 2
    assert cache.num_key_value_heads == 4
    assert cache.sequence_length == 16
    assert cache.head_dim == 32


def test_prefill_returns_one_cache_per_layer() -> None:
    model = tiny_model()

    input_ids = torch.tensor(
        [[1, 2, 3, 4, 5]],
        dtype=torch.long,
    )

    with torch.inference_mode():
        output = model(
            input_ids,
            use_cache=True,
        )

    assert len(
        output.past_key_values
    ) == model.config.num_hidden_layers

    for cache in output.past_key_values:
        assert cache.sequence_length == 5


def test_cache_length_increases_after_decode() -> None:
    model = tiny_model()

    prompt = torch.tensor(
        [[1, 2, 3, 4]],
        dtype=torch.long,
    )

    with torch.inference_mode():
        prefill = model(
            prompt,
            use_cache=True,
        )

        next_token = torch.tensor(
            [[5]],
            dtype=torch.long,
        )

        decode = model(
            next_token,
            past_key_values=(
                prefill.past_key_values
            ),
            use_cache=True,
        )

    for cache in decode.past_key_values:
        assert cache.sequence_length == 5


def test_cached_decode_matches_full_forward() -> None:
    """
    The logits for the latest token must match whether
    we recompute the full prefix or use the KV cache.
    """

    model = tiny_model()

    prompt = torch.tensor(
        [[10, 20, 30, 40]],
        dtype=torch.long,
    )

    new_token = torch.tensor(
        [[50]],
        dtype=torch.long,
    )

    full_sequence = torch.cat(
        (prompt, new_token),
        dim=1,
    )

    with torch.inference_mode():
        full_logits = model(
            full_sequence
        )

        prefill = model(
            prompt,
            use_cache=True,
        )

        cached = model(
            new_token,
            past_key_values=(
                prefill.past_key_values
            ),
            use_cache=True,
        )

    torch.testing.assert_close(
        cached.logits[:, -1],
        full_logits[:, -1],
        rtol=1e-4,
        atol=1e-5,
    )


def test_multiple_cached_steps_match_full_forward() -> None:
    model = tiny_model()

    prompt = torch.tensor(
        [[1, 2, 3]],
        dtype=torch.long,
    )

    continuation = [
        4,
        5,
        6,
        7,
    ]

    running_sequence = prompt.clone()

    with torch.inference_mode():
        cached = model(
            prompt,
            use_cache=True,
        )

        past = cached.past_key_values

        for token_id in continuation:
            token = torch.tensor(
                [[token_id]],
                dtype=torch.long,
            )

            running_sequence = torch.cat(
                (
                    running_sequence,
                    token,
                ),
                dim=1,
            )

            cached = model(
                token,
                past_key_values=past,
                use_cache=True,
            )

            past = cached.past_key_values

            full_logits = model(
                running_sequence
            )

            torch.testing.assert_close(
                cached.logits[:, -1],
                full_logits[:, -1],
                rtol=1e-4,
                atol=1e-5,
            )


def test_invalid_cache_shape_fails() -> None:
    key = torch.randn(
        1,
        2,
        8,
        32,
    )

    value = torch.randn(
        1,
        2,
        7,
        32,
    )

    with pytest.raises(ValueError):
        KVCache(
            key=key,
            value=value,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_cached_decode_cuda_fp16() -> None:
    torch.manual_seed(42)

    config = TransformerConfig(
        hidden_size=128,
        intermediate_size=384,
        num_attention_heads=8,
        num_key_value_heads=2,
        vocab_size=256,
        num_hidden_layers=3,
        max_position_embeddings=128,
    )

    model = MiniInferForCausalLM(
        config
    ).to(
        device="cuda",
        dtype=torch.float16,
    )

    model.eval()

    prompt = torch.tensor(
        [[1, 2, 3, 4]],
        device="cuda",
        dtype=torch.long,
    )

    token = torch.tensor(
        [[5]],
        device="cuda",
        dtype=torch.long,
    )

    with torch.inference_mode():
        prefill = model(
            prompt,
            use_cache=True,
        )

        cached = model(
            token,
            past_key_values=(
                prefill.past_key_values
            ),
            use_cache=True,
        )

        full = model(
            torch.cat(
                (prompt, token),
                dim=1,
            )
        )

    assert cached.logits.is_cuda
    assert cached.logits.dtype == torch.float16

    torch.testing.assert_close(
        cached.logits[:, -1],
        full[:, -1],
        rtol=2e-2,
        atol=2e-2,
    )
