from __future__ import annotations

import pytest

from mini_infer.model.config import (
    TransformerConfig,
)


def test_config_properties() -> None:
    config = TransformerConfig(
        hidden_size=768,
        intermediate_size=2048,
        num_attention_heads=12,
        num_key_value_heads=2,
    )

    assert config.head_dim == 64
    assert config.groups_per_kv_head == 6


def test_hidden_size_must_divide_heads() -> None:
    with pytest.raises(ValueError):
        TransformerConfig(
            hidden_size=770,
            intermediate_size=2048,
            num_attention_heads=12,
            num_key_value_heads=2,
        )


def test_query_heads_must_divide_kv_heads() -> None:
    with pytest.raises(ValueError):
        TransformerConfig(
            hidden_size=768,
            intermediate_size=2048,
            num_attention_heads=12,
            num_key_value_heads=5,
        )


def test_invalid_sizes_fail() -> None:
    with pytest.raises(ValueError):
        TransformerConfig(
            hidden_size=0,
            intermediate_size=2048,
            num_attention_heads=12,
            num_key_value_heads=2,
        )
