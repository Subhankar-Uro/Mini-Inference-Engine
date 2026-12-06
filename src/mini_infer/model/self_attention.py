from __future__ import annotations

import torch
from torch import nn

from mini_infer.model.cache import KVCache
from mini_infer.model.config import TransformerConfig
from mini_infer.model.gqa import grouped_query_attention
from mini_infer.model.rope import (
    RotaryEmbedding,
    apply_rotary_pos_emb,
)


class SelfAttention(nn.Module):
    """
    Decoder self-attention with:

        Q/K/V projections
        RoPE
        Grouped-query attention
        KV-cache support
        Output projection
    """

    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.config = config

        self.hidden_size = config.hidden_size
        self.num_attention_heads = (
            config.num_attention_heads
        )
        self.num_key_value_heads = (
            config.num_key_value_heads
        )
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads
            * self.head_dim,
            bias=config.attention_bias,
        )

        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads
            * self.head_dim,
            bias=config.attention_bias,
        )

        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads
            * self.head_dim,
            bias=config.attention_bias,
        )

        self.o_proj = nn.Linear(
            config.num_attention_heads
            * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

        self.rotary_embedding = RotaryEmbedding(
            head_dim=self.head_dim,
            base=config.rope_theta,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        *,
        past_key_value: KVCache | None = None,
        use_cache: bool = False,
        return_attention_weights: bool = False,
    ):
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape "
                "[batch, sequence, hidden_size]"
            )

        batch_size = hidden_states.shape[0]
        query_length = hidden_states.shape[1]

        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                "Input hidden dimension does not match "
                f"hidden_size: "
                f"{hidden_states.shape[-1]} != "
                f"{self.hidden_size}"
            )

        past_length = (
            past_key_value.sequence_length
            if past_key_value is not None
            else 0
        )

        if position_ids is None:
            position_ids = (
                torch.arange(
                    past_length,
                    past_length + query_length,
                    device=hidden_states.device,
                )
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        expected_positions = (
            batch_size,
            query_length,
        )

        if tuple(position_ids.shape) != expected_positions:
            raise ValueError(
                "position_ids must have shape "
                f"{expected_positions}, got "
                f"{tuple(position_ids.shape)}"
            )

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = (
            q.view(
                batch_size,
                query_length,
                self.num_attention_heads,
                self.head_dim,
            )
            .transpose(1, 2)
        )

        k = (
            k.view(
                batch_size,
                query_length,
                self.num_key_value_heads,
                self.head_dim,
            )
            .transpose(1, 2)
        )

        v = (
            v.view(
                batch_size,
                query_length,
                self.num_key_value_heads,
                self.head_dim,
            )
            .transpose(1, 2)
        )

        cos, sin = self.rotary_embedding(
            position_ids,
            dtype=q.dtype,
        )

        # Store rotated keys in the cache.
        q, k = apply_rotary_pos_emb(
            q,
            k,
            cos,
            sin,
        )

        if past_key_value is not None:
            if past_key_value.batch_size != batch_size:
                raise ValueError(
                    "past cache batch size does not "
                    "match hidden states"
                )

            if (
                past_key_value.num_key_value_heads
                != self.num_key_value_heads
            ):
                raise ValueError(
                    "past cache KV head count does not "
                    "match model configuration"
                )

            if (
                past_key_value.head_dim
                != self.head_dim
            ):
                raise ValueError(
                    "past cache head dimension does not "
                    "match model configuration"
                )

            if (
                past_key_value.key.device
                != hidden_states.device
            ):
                raise ValueError(
                    "past cache must be on the same "
                    "device as hidden states"
                )

            if (
                past_key_value.key.dtype
                != k.dtype
            ):
                raise ValueError(
                    "past cache dtype must match "
                    "attention dtype"
                )

            k = torch.cat(
                (
                    past_key_value.key,
                    k,
                ),
                dim=2,
            )

            v = torch.cat(
                (
                    past_key_value.value,
                    v,
                ),
                dim=2,
            )

        present_key_value = KVCache(
            key=k,
            value=v,
        )

        attention_result = grouped_query_attention(
            q,
            k,
            v,
            return_weights=(
                return_attention_weights
            ),
        )

        if return_attention_weights:
            attention_output, weights = (
                attention_result
            )
        else:
            attention_output = (
                attention_result
            )

        attention_output = (
            attention_output
            .transpose(1, 2)
            .contiguous()
            .view(
                batch_size,
                query_length,
                self.hidden_size,
            )
        )

        output = self.o_proj(
            attention_output
        )

        if use_cache and return_attention_weights:
            return (
                output,
                weights,
                present_key_value,
            )

        if use_cache:
            return (
                output,
                present_key_value,
            )

        if return_attention_weights:
            return (
                output,
                weights,
            )

        return output
