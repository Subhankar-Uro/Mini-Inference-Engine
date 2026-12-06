from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    """
    SwiGLU feed-forward network.

    Given input x:

        gate = x @ W_gate
        up   = x @ W_up

        hidden = SiLU(gate) * up

        output = hidden @ W_down

    Input shape:

        [..., hidden_size]

    Output shape:

        [..., hidden_size]
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError(
                "hidden_size must be positive, "
                f"got {hidden_size}"
            )

        if intermediate_size <= 0:
            raise ValueError(
                "intermediate_size must be positive, "
                f"got {intermediate_size}"
            )

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )

        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )

        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=bias,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                "Input hidden dimension does not match "
                f"hidden_size: {x.shape[-1]} != "
                f"{self.hidden_size}"
            )

        gate = self.gate_proj(x)

        up = self.up_proj(x)

        hidden = (
            F.silu(gate)
            * up
        )

        output = self.down_proj(
            hidden
        )

        return output

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, "
            f"intermediate_size="
            f"{self.intermediate_size}"
        )
