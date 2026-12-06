from __future__ import annotations

from dataclasses import dataclass

import torch

from mini_infer.model.transformer import (
    MiniInferForCausalLM,
)


@dataclass(frozen=True)
class GenerationResult:
    """
    Result returned by autoregressive generation.

    Attributes:
        token_ids:
            Complete sequence containing both the original
            prompt and generated tokens.

        generated_token_ids:
            Only the newly generated tokens.

        num_generated_tokens:
            Number of newly generated tokens.
    """

    token_ids: torch.Tensor
    generated_token_ids: torch.Tensor
    num_generated_tokens: int


def greedy_generate(
    model: MiniInferForCausalLM,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> GenerationResult:
    """
    Naive greedy autoregressive generation.

    IMPORTANT:
        This implementation recomputes the entire transformer
        sequence for every generated token.

    This intentionally serves as the baseline that will be
    compared against KV-cached generation.
    """

    if input_ids.ndim != 2:
        raise ValueError(
            "input_ids must have shape "
            "[batch, sequence]"
        )

    if input_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError(
            "input_ids must contain integer "
            "token IDs"
        )

    if max_new_tokens < 0:
        raise ValueError(
            "max_new_tokens cannot be negative"
        )

    if (
        input_ids.shape[1]
        + max_new_tokens
        > model.config.max_position_embeddings
    ):
        raise ValueError(
            "requested generation would exceed "
            "max_position_embeddings"
        )

    generated = input_ids.clone()

    original_length = input_ids.shape[1]

    model.eval()

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            # ---------------------------------
            # Full sequence is processed again
            # on every generation step.
            # ---------------------------------

            logits = model(
                generated
            )

            # Only logits from the final sequence
            # position predict the next token.
            next_token_logits = logits[
                :,
                -1,
                :,
            ]

            # Greedy decoding.
            next_token = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True,
            )

            generated = torch.cat(
                (
                    generated,
                    next_token,
                ),
                dim=1,
            )

            if (
                eos_token_id is not None
                and torch.all(
                    next_token.squeeze(-1)
                    == eos_token_id
                )
            ):
                break

    generated_token_ids = generated[
        :,
        original_length:,
    ]

    return GenerationResult(
        token_ids=generated,
        generated_token_ids=generated_token_ids,
        num_generated_tokens=(
            generated_token_ids.shape[1]
        ),
    )


def greedy_generate_cached(
    model: MiniInferForCausalLM,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> GenerationResult:
    """
    Greedy autoregressive generation using a KV cache.

    Generation is separated into two phases:

        1. Prefill
            Process the complete prompt once and construct
            the K/V cache for every transformer layer.

        2. Decode
            Process only one newly generated token per
            iteration while reusing previous K/V tensors.

    This avoids recomputing K and V for all previous tokens.

    NOTE:
        The current M02.1 cache implementation grows K/V
        tensors using torch.cat(). This prioritizes
        correctness.

        A later milestone will replace this with a
        preallocated KV cache.
    """

    if input_ids.ndim != 2:
        raise ValueError(
            "input_ids must have shape "
            "[batch, sequence]"
        )

    if input_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError(
            "input_ids must contain integer "
            "token IDs"
        )

    if max_new_tokens < 0:
        raise ValueError(
            "max_new_tokens cannot be negative"
        )

    if (
        input_ids.shape[1]
        + max_new_tokens
        > model.config.max_position_embeddings
    ):
        raise ValueError(
            "requested generation would exceed "
            "max_position_embeddings"
        )

    # -----------------------------------------------------
    # Special case: no generation requested.
    # -----------------------------------------------------

    if max_new_tokens == 0:
        empty_generated_tokens = input_ids[
            :,
            :0,
        ]

        return GenerationResult(
            token_ids=input_ids.clone(),
            generated_token_ids=(
                empty_generated_tokens
            ),
            num_generated_tokens=0,
        )

    generated = input_ids.clone()

    original_length = input_ids.shape[1]

    model.eval()

    with torch.inference_mode():
        # =================================================
        # PHASE 1: PREFILL
        # =================================================
        #
        # Process the entire prompt exactly once.
        #
        # This generates:
        #
        #   logits
        #   +
        #   K/V cache for every transformer layer
        #
        # =================================================

        output = model(
            input_ids,
            use_cache=True,
        )

        past_key_values = (
            output.past_key_values
        )

        # Use the final prompt position to predict
        # the first generated token.
        next_token = torch.argmax(
            output.logits[
                :,
                -1,
                :,
            ],
            dim=-1,
            keepdim=True,
        )

        generated = torch.cat(
            (
                generated,
                next_token,
            ),
            dim=1,
        )

        generated_count = 1

        # EOS may occur immediately after prefill.
        if (
            eos_token_id is not None
            and torch.all(
                next_token.squeeze(-1)
                == eos_token_id
            )
        ):
            generated_token_ids = generated[
                :,
                original_length:,
            ]

            return GenerationResult(
                token_ids=generated,
                generated_token_ids=(
                    generated_token_ids
                ),
                num_generated_tokens=(
                    generated_count
                ),
            )

        # =================================================
        # PHASE 2: TOKEN-BY-TOKEN DECODE
        # =================================================
        #
        # Instead of passing:
        #
        #   prompt + every generated token
        #
        # back through the transformer,
        #
        # we now pass only:
        #
        #   [latest token]
        #
        # while supplying past_key_values.
        #
        # =================================================

        while generated_count < max_new_tokens:
            output = model(
                next_token,
                past_key_values=(
                    past_key_values
                ),
                use_cache=True,
            )

            # The returned cache now includes the
            # newly processed token.
            past_key_values = (
                output.past_key_values
            )

            # Predict the next token from the single
            # decode-position logits.
            next_token = torch.argmax(
                output.logits[
                    :,
                    -1,
                    :,
                ],
                dim=-1,
                keepdim=True,
            )

            generated = torch.cat(
                (
                    generated,
                    next_token,
                ),
                dim=1,
            )

            generated_count += 1

            if (
                eos_token_id is not None
                and torch.all(
                    next_token.squeeze(-1)
                    == eos_token_id
                )
            ):
                break

    generated_token_ids = generated[
        :,
        original_length:,
    ]

    return GenerationResult(
        token_ids=generated,
        generated_token_ids=generated_token_ids,
        num_generated_tokens=(
            generated_token_ids.shape[1]
        ),
    )
