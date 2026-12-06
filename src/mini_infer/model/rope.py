from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate the last dimension by splitting it into two halves.

    Given:

        x = [x1, x2]

    returns:

        [-x2, x1]

    This is the rotation convention used by several modern
    decoder-only transformer architectures.
    """
    half = x.shape[-1] // 2

    x1 = x[..., :half]
    x2 = x[..., half:]

    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE).

    Produces cosine and sine tensors that can be applied
    to query and key tensors.

    Expected attention tensor layout:

        [batch, heads, sequence, head_dim]

    The returned cos/sin tensors have shape:

        [batch, sequence, head_dim]
    """

    def __init__(
        self,
        head_dim: int,
        base: float = 10_000.0,
    ) -> None:
        super().__init__()

        if head_dim <= 0:
            raise ValueError(
                f"head_dim must be positive, got {head_dim}"
            )

        if head_dim % 2 != 0:
            raise ValueError(
                f"head_dim must be even for RoPE, got {head_dim}"
            )

        if base <= 0:
            raise ValueError(
                f"base must be positive, got {base}"
            )

        self.head_dim = head_dim
        self.base = base

        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(
                    0,
                    head_dim,
                    2,
                    dtype=torch.float32,
                )
                / head_dim
            )
        )

        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False,
        )

    def forward(
        self,
        position_ids: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            position_ids:
                Tensor with shape [batch, sequence].

            dtype:
                Output dtype for cos/sin values.

        Returns:
            cos:
                [batch, sequence, head_dim]

            sin:
                [batch, sequence, head_dim]
        """

        if position_ids.ndim != 2:
            raise ValueError(
                "position_ids must have shape "
                "[batch, sequence]"
            )

        positions = position_ids.to(
            device=self.inv_freq.device,
            dtype=torch.float32,
        )

        frequencies = (
            positions.unsqueeze(-1)
            * self.inv_freq.view(1, 1, -1)
        )

        # Duplicate frequencies so they match the full head dimension.
        embeddings = torch.cat(
            (frequencies, frequencies),
            dim=-1,
        )

        cos = embeddings.cos().to(dtype)
        sin = embeddings.sin().to(dtype)

        return cos, sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to query and key tensors.

    q shape:
        [batch, query_heads, sequence, head_dim]

    k shape:
        [batch, kv_heads, sequence, head_dim]

    cos/sin shape:
        [batch, sequence, head_dim]

    Query and key are allowed to have different numbers
    of heads. This is required later for grouped-query
    attention.
    """

    if q.ndim != 4:
        raise ValueError(
            "q must have shape "
            "[batch, heads, sequence, head_dim]"
        )

    if k.ndim != 4:
        raise ValueError(
            "k must have shape "
            "[batch, heads, sequence, head_dim]"
        )

    if q.shape[0] != k.shape[0]:
        raise ValueError(
            "q and k batch sizes must match"
        )

    if q.shape[2] != k.shape[2]:
        raise ValueError(
            "q and k sequence lengths must match"
        )

    if q.shape[-1] != k.shape[-1]:
        raise ValueError(
            "q and k head dimensions must match"
        )

    expected_shape = (
        q.shape[0],
        q.shape[2],
        q.shape[3],
    )

    if cos.shape != expected_shape:
        raise ValueError(
            f"cos shape must be {expected_shape}, "
            f"got {tuple(cos.shape)}"
        )

    if sin.shape != expected_shape:
        raise ValueError(
            f"sin shape must be {expected_shape}, "
            f"got {tuple(sin.shape)}"
        )

    # Insert the head axis:
    #
    # [B, S, D]
    #       ↓
    # [B, 1, S, D]
    #
    # Broadcasting then works with arbitrary Q/K head counts.
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q_rotated = (
        q * cos
        + rotate_half(q) * sin
    )

    k_rotated = (
        k * cos
        + rotate_half(k) * sin
    )

    return q_rotated, k_rotated
