from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Given an input x with hidden dimension H:

        RMS(x) = sqrt(mean(x^2) + eps)

        y = weight * x / RMS(x)

    We calculate the normalization statistics in float32 for
    improved numerical stability and cast back to the original
    input dtype afterward.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError(
                f"hidden_size must be positive, got {hidden_size}"
            )

        if eps <= 0:
            raise ValueError(
                f"eps must be positive, got {eps}"
            )

        self.hidden_size = hidden_size
        self.eps = eps

        self.weight = nn.Parameter(
            torch.ones(hidden_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                "Input hidden dimension does not match RMSNorm "
                f"hidden_size: {x.shape[-1]} != {self.hidden_size}"
            )

        input_dtype = x.dtype

        # Compute normalization statistics in FP32.
        x_fp32 = x.float()

        mean_square = x_fp32.pow(2).mean(
            dim=-1,
            keepdim=True,
        )

        inv_rms = torch.rsqrt(
            mean_square + self.eps
        )

        normalized = x_fp32 * inv_rms

        normalized = normalized.to(input_dtype)

        return normalized * self.weight.to(input_dtype)

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, "
            f"eps={self.eps}"
        )

