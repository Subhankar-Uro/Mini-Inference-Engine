from __future__ import annotations

import torch
from torch import nn

from mini_infer.model.cache import KVCache
from mini_infer.model.config import TransformerConfig
from mini_infer.model.rmsnorm import RMSNorm
from mini_infer.model.self_attention import SelfAttention
from mini_infer.model.swiglu import SwiGLU


class TransformerDecoderBlock(nn.Module):
    """
    Pre-normalization transformer decoder block
    with optional KV-cache support.
    """

    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.config = config

        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        self.self_attn = SelfAttention(
            config
        )

        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        self.mlp = SwiGLU(
            hidden_size=config.hidden_size,
            intermediate_size=(
                config.intermediate_size
            ),
            bias=config.mlp_bias,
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
        residual = hidden_states

        normalized = self.input_layernorm(
            hidden_states
        )

        attention_result = self.self_attn(
            normalized,
            position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            return_attention_weights=(
                return_attention_weights
            ),
        )

        if (
            use_cache
            and return_attention_weights
        ):
            (
                attention_output,
                weights,
                present_key_value,
            ) = attention_result

        elif use_cache:
            (
                attention_output,
                present_key_value,
            ) = attention_result

        elif return_attention_weights:
            (
                attention_output,
                weights,
            ) = attention_result

        else:
            attention_output = (
                attention_result
            )

        hidden_states = (
            residual
            + attention_output
        )

        residual = hidden_states

        normalized = (
            self.post_attention_layernorm(
                hidden_states
            )
        )

        mlp_output = self.mlp(
            normalized
        )

        hidden_states = (
            residual
            + mlp_output
        )

        if (
            use_cache
            and return_attention_weights
        ):
            return (
                hidden_states,
                weights,
                present_key_value,
            )

        if use_cache:
            return (
                hidden_states,
                present_key_value,
            )

        if return_attention_weights:
            return (
                hidden_states,
                weights,
            )

        return hidden_states
