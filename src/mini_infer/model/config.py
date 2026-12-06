from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    """
    MiniInfer transformer architecture configuration.
    """

    hidden_size: int
    intermediate_size: int

    num_attention_heads: int
    num_key_value_heads: int

    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0

    attention_bias: bool = False
    mlp_bias: bool = False

    vocab_size: int = 32_000
    num_hidden_layers: int = 2
    max_position_embeddings: int = 4096

    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError(
                "hidden_size must be positive"
            )

        if self.intermediate_size <= 0:
            raise ValueError(
                "intermediate_size must be positive"
            )

        if self.num_attention_heads <= 0:
            raise ValueError(
                "num_attention_heads must be positive"
            )

        if self.num_key_value_heads <= 0:
            raise ValueError(
                "num_key_value_heads must be positive"
            )

        if (
            self.hidden_size
            % self.num_attention_heads
            != 0
        ):
            raise ValueError(
                "hidden_size must be divisible by "
                "num_attention_heads"
            )

        if (
            self.num_attention_heads
            % self.num_key_value_heads
            != 0
        ):
            raise ValueError(
                "num_attention_heads must be divisible by "
                "num_key_value_heads"
            )

        if self.head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be even for RoPE"
            )

        if self.rms_norm_eps <= 0:
            raise ValueError(
                "rms_norm_eps must be positive"
            )

        if self.rope_theta <= 0:
            raise ValueError(
                "rope_theta must be positive"
            )

        if self.vocab_size <= 0:
            raise ValueError(
                "vocab_size must be positive"
            )

        if self.num_hidden_layers <= 0:
            raise ValueError(
                "num_hidden_layers must be positive"
            )

        if self.max_position_embeddings <= 0:
            raise ValueError(
                "max_position_embeddings must be positive"
            )

    @property
    def head_dim(self) -> int:
        return (
            self.hidden_size
            // self.num_attention_heads
        )

    @property
    def groups_per_kv_head(self) -> int:
        return (
            self.num_attention_heads
            // self.num_key_value_heads
        )
