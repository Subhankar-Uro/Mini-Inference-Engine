from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KVCache:
    """
    Key/value cache for one transformer layer.

    Tensor layout:

        key:
            [batch, kv_heads, sequence, head_dim]

        value:
            [batch, kv_heads, sequence, head_dim]
    """

    key: torch.Tensor
    value: torch.Tensor

    def __post_init__(self) -> None:
        if self.key.ndim != 4:
            raise ValueError(
                "key must have shape "
                "[batch, kv_heads, sequence, head_dim]"
            )

        if self.value.ndim != 4:
            raise ValueError(
                "value must have shape "
                "[batch, kv_heads, sequence, head_dim]"
            )

        if self.key.shape != self.value.shape:
            raise ValueError(
                "key and value shapes must match"
            )

        if self.key.device != self.value.device:
            raise ValueError(
                "key and value must be on the same device"
            )

        if self.key.dtype != self.value.dtype:
            raise ValueError(
                "key and value must have the same dtype"
            )

    @property
    def sequence_length(self) -> int:
        return self.key.shape[2]

    @property
    def batch_size(self) -> int:
        return self.key.shape[0]

    @property
    def num_key_value_heads(self) -> int:
        return self.key.shape[1]

    @property
    def head_dim(self) -> int:
        return self.key.shape[3]
