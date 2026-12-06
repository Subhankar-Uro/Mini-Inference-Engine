from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from mini_infer.model.block import (
    TransformerDecoderBlock,
)
from mini_infer.model.cache import KVCache
from mini_infer.model.config import (
    TransformerConfig,
)
from mini_infer.model.rmsnorm import RMSNorm


@dataclass(frozen=True)
class CausalLMOutput:
    logits: torch.Tensor
    past_key_values: tuple[KVCache, ...]


class MiniInferModel(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.config = config

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )

        self.layers = nn.ModuleList(
            [
                TransformerDecoderBlock(
                    config
                )
                for _ in range(
                    config.num_hidden_layers
                )
            ]
        )

        self.norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        *,
        past_key_values: (
            tuple[KVCache, ...] | None
        ) = None,
        use_cache: bool = False,
    ):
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

        batch_size = input_ids.shape[0]
        query_length = input_ids.shape[1]

        if query_length <= 0:
            raise ValueError(
                "sequence_length must be positive"
            )

        if past_key_values is not None:
            if (
                len(past_key_values)
                != self.config.num_hidden_layers
            ):
                raise ValueError(
                    "past_key_values must contain one "
                    "cache per transformer layer"
                )

            past_length = (
                past_key_values[0]
                .sequence_length
            )

            for cache in past_key_values:
                if (
                    cache.sequence_length
                    != past_length
                ):
                    raise ValueError(
                        "all layer caches must have "
                        "the same sequence length"
                    )
        else:
            past_length = 0

        total_length = (
            past_length
            + query_length
        )

        if (
            total_length
            > self.config.max_position_embeddings
        ):
            raise ValueError(
                "sequence length exceeds "
                "max_position_embeddings: "
                f"{total_length} > "
                f"{self.config.max_position_embeddings}"
            )

        if position_ids is None:
            position_ids = (
                torch.arange(
                    past_length,
                    total_length,
                    device=input_ids.device,
                )
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        expected_position_shape = (
            batch_size,
            query_length,
        )

        if (
            tuple(position_ids.shape)
            != expected_position_shape
        ):
            raise ValueError(
                "position_ids must have shape "
                f"{expected_position_shape}, got "
                f"{tuple(position_ids.shape)}"
            )

        hidden_states = self.embed_tokens(
            input_ids
        )

        present_key_values: list[KVCache] = []

        for layer_index, layer in enumerate(
            self.layers
        ):
            past_key_value = (
                past_key_values[layer_index]
                if past_key_values is not None
                else None
            )

            if use_cache:
                (
                    hidden_states,
                    present_key_value,
                ) = layer(
                    hidden_states,
                    position_ids,
                    past_key_value=(
                        past_key_value
                    ),
                    use_cache=True,
                )

                present_key_values.append(
                    present_key_value
                )

            else:
                hidden_states = layer(
                    hidden_states,
                    position_ids,
                )

        hidden_states = self.norm(
            hidden_states
        )

        if use_cache:
            return (
                hidden_states,
                tuple(present_key_values),
            )

        return hidden_states


class MiniInferForCausalLM(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.config = config

        self.model = MiniInferModel(
            config
        )

        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = (
                self.model.embed_tokens.weight
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        *,
        past_key_values: (
            tuple[KVCache, ...] | None
        ) = None,
        use_cache: bool = False,
    ):
        if use_cache:
            (
                hidden_states,
                present_key_values,
            ) = self.model(
                input_ids,
                position_ids,
                past_key_values=(
                    past_key_values
                ),
                use_cache=True,
            )

            logits = self.lm_head(
                hidden_states
            )

            return CausalLMOutput(
                logits=logits,
                past_key_values=(
                    present_key_values
                ),
            )

        hidden_states = self.model(
            input_ids,
            position_ids,
        )

        logits = self.lm_head(
            hidden_states
        )

        return logits
