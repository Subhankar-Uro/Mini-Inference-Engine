from __future__ import annotations

import pytest
import torch

from mini_infer.generation import (
    GenerationResult,
    greedy_generate,
)
from mini_infer.model.config import (
    TransformerConfig,
)
from mini_infer.model.transformer import (
    MiniInferForCausalLM,
)


def tiny_model() -> MiniInferForCausalLM:
    config = TransformerConfig(
        hidden_size=64,
        intermediate_size=192,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        num_hidden_layers=2,
        max_position_embeddings=64,
    )

    torch.manual_seed(42)

    return MiniInferForCausalLM(
        config
    )


def test_generation_result_type() -> None:
    model = tiny_model()

    input_ids = torch.tensor(
        [[1, 2, 3]],
        dtype=torch.long,
    )

    result = greedy_generate(
        model,
        input_ids,
        max_new_tokens=2,
    )

    assert isinstance(
        result,
        GenerationResult,
    )


def test_greedy_generation_shape() -> None:
    model = tiny_model()

    input_ids = torch.tensor(
        [
            [1, 2, 3],
            [4, 5, 6],
        ],
        dtype=torch.long,
    )

    result = greedy_generate(
        model,
        input_ids,
        max_new_tokens=5,
    )

    assert result.token_ids.shape == (
        2,
        8,
    )

    assert (
        result.generated_token_ids.shape
        == (
            2,
            5,
        )
    )


def test_prompt_is_preserved() -> None:
    model = tiny_model()

    input_ids = torch.tensor(
        [[10, 20, 30]],
        dtype=torch.long,
    )

    result = greedy_generate(
        model,
        input_ids,
        max_new_tokens=4,
    )

    torch.testing.assert_close(
        result.token_ids[:, :3],
        input_ids,
    )


def test_generation_is_deterministic() -> None:
    model = tiny_model()

    input_ids = torch.tensor(
        [[1, 2, 3, 4]],
        dtype=torch.long,
    )

    result_a = greedy_generate(
        model,
        input_ids,
        max_new_tokens=6,
    )

    result_b = greedy_generate(
        model,
        input_ids,
        max_new_tokens=6,
    )

    torch.testing.assert_close(
        result_a.token_ids,
        result_b.token_ids,
    )


def test_zero_new_tokens() -> None:
    model = tiny_model()

    input_ids = torch.tensor(
        [[1, 2, 3]],
        dtype=torch.long,
    )

    result = greedy_generate(
        model,
        input_ids,
        max_new_tokens=0,
    )

    torch.testing.assert_close(
        result.token_ids,
        input_ids,
    )

    assert (
        result.num_generated_tokens
        == 0
    )


def test_negative_max_new_tokens_fails() -> None:
    model = tiny_model()

    input_ids = torch.tensor(
        [[1, 2, 3]],
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        greedy_generate(
            model,
            input_ids,
            max_new_tokens=-1,
        )


def test_context_limit_fails() -> None:
    model = tiny_model()

    input_ids = torch.ones(
        (1, 60),
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        greedy_generate(
            model,
            input_ids,
            max_new_tokens=8,
        )


def test_invalid_rank_fails() -> None:
    model = tiny_model()

    input_ids = torch.tensor(
        [1, 2, 3],
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        greedy_generate(
            model,
            input_ids,
            max_new_tokens=2,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_greedy_generation_cuda_fp16() -> None:
    config = TransformerConfig(
        hidden_size=128,
        intermediate_size=384,
        num_attention_heads=8,
        num_key_value_heads=2,
        vocab_size=256,
        num_hidden_layers=3,
        max_position_embeddings=64,
    )

    torch.manual_seed(42)

    model = MiniInferForCausalLM(
        config
    ).to(
        device="cuda",
        dtype=torch.float16,
    )

    input_ids = torch.tensor(
        [[1, 2, 3, 4]],
        dtype=torch.long,
        device="cuda",
    )

    result = greedy_generate(
        model,
        input_ids,
        max_new_tokens=8,
    )

    assert result.token_ids.is_cuda

    assert result.token_ids.shape == (
        1,
        12,
    )

    assert (
        result.num_generated_tokens
        == 8
    )
def test_cached_generation_matches_naive() -> None:
    from mini_infer.generation import (
        greedy_generate_cached,
    )

    model = tiny_model()

    input_ids = torch.tensor(
        [[1, 2, 3, 4]],
        dtype=torch.long,
    )

    naive = greedy_generate(
        model,
        input_ids,
        max_new_tokens=8,
    )

    cached = greedy_generate_cached(
        model,
        input_ids,
        max_new_tokens=8,
    )

    torch.testing.assert_close(
        cached.token_ids,
        naive.token_ids,
    )
