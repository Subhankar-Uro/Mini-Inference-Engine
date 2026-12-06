from __future__ import annotations

import pytest
import torch

from mini_infer.model.rmsnorm import RMSNorm


def reference_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """
    Independent reference implementation used only for testing.
    """
    input_dtype = x.dtype

    x_fp32 = x.float()

    variance = x_fp32.pow(2).mean(
        dim=-1,
        keepdim=True,
    )

    output = x_fp32 * torch.rsqrt(
        variance + eps
    )

    return output.to(input_dtype) * weight.to(input_dtype)


def test_rmsnorm_shape() -> None:
    batch = 2
    sequence = 8
    hidden = 64

    norm = RMSNorm(hidden)

    x = torch.randn(
        batch,
        sequence,
        hidden,
    )

    y = norm(x)

    assert y.shape == x.shape


def test_rmsnorm_matches_reference_cpu() -> None:
    torch.manual_seed(42)

    hidden = 128

    norm = RMSNorm(
        hidden_size=hidden,
        eps=1e-6,
    )

    x = torch.randn(
        4,
        16,
        hidden,
        dtype=torch.float32,
    )

    actual = norm(x)

    expected = reference_rmsnorm(
        x,
        norm.weight,
        norm.eps,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_rmsnorm_matches_reference_cuda_fp16() -> None:
    torch.manual_seed(42)

    device = torch.device("cuda")

    hidden = 896

    norm = RMSNorm(
        hidden_size=hidden,
        eps=1e-6,
    ).to(device)

    x = torch.randn(
        2,
        32,
        hidden,
        dtype=torch.float16,
        device=device,
    )

    actual = norm(x)

    expected = reference_rmsnorm(
        x,
        norm.weight,
        norm.eps,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-3,
    )


def test_rmsnorm_preserves_dtype() -> None:
    norm = RMSNorm(64)

    x = torch.randn(
        2,
        4,
        64,
        dtype=torch.float32,
    )

    y = norm(x)

    assert y.dtype == x.dtype


def test_invalid_hidden_size() -> None:
    with pytest.raises(ValueError):
        RMSNorm(0)


def test_invalid_epsilon() -> None:
    with pytest.raises(ValueError):
        RMSNorm(
            hidden_size=64,
            eps=0.0,
        )


def test_wrong_input_dimension() -> None:
    norm = RMSNorm(64)

    x = torch.randn(
        2,
        8,
        32,
    )

    with pytest.raises(ValueError):
        norm(x)

