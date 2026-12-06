from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from mini_infer.model.swiglu import SwiGLU


def reference_swiglu(
    x: torch.Tensor,
    module: SwiGLU,
) -> torch.Tensor:
    gate = F.linear(
        x,
        module.gate_proj.weight,
        module.gate_proj.bias,
    )

    up = F.linear(
        x,
        module.up_proj.weight,
        module.up_proj.bias,
    )

    hidden = (
        F.silu(gate)
        * up
    )

    return F.linear(
        hidden,
        module.down_proj.weight,
        module.down_proj.bias,
    )


def test_swiglu_output_shape() -> None:
    torch.manual_seed(42)

    module = SwiGLU(
        hidden_size=128,
        intermediate_size=384,
    )

    x = torch.randn(
        2,
        16,
        128,
    )

    output = module(x)

    assert output.shape == x.shape


def test_swiglu_matches_reference_cpu() -> None:
    torch.manual_seed(42)

    module = SwiGLU(
        hidden_size=128,
        intermediate_size=384,
    )

    x = torch.randn(
        2,
        8,
        128,
        dtype=torch.float32,
    )

    actual = module(x)

    expected = reference_swiglu(
        x,
        module,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_swiglu_supports_bias() -> None:
    torch.manual_seed(42)

    module = SwiGLU(
        hidden_size=64,
        intermediate_size=128,
        bias=True,
    )

    x = torch.randn(
        1,
        4,
        64,
    )

    output = module(x)

    assert output.shape == x.shape

    assert module.gate_proj.bias is not None
    assert module.up_proj.bias is not None
    assert module.down_proj.bias is not None


def test_swiglu_default_has_no_bias() -> None:
    module = SwiGLU(
        hidden_size=64,
        intermediate_size=128,
    )

    assert module.gate_proj.bias is None
    assert module.up_proj.bias is None
    assert module.down_proj.bias is None


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_swiglu_cuda_fp16() -> None:
    torch.manual_seed(42)

    device = torch.device("cuda")

    module = SwiGLU(
        hidden_size=896,
        intermediate_size=4864,
    ).to(
        device=device,
        dtype=torch.float16,
    )

    x = torch.randn(
        2,
        16,
        896,
        dtype=torch.float16,
        device=device,
    )

    actual = module(x)

    expected = reference_swiglu(
        x,
        module,
    )

    assert actual.is_cuda
    assert actual.dtype == torch.float16

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-3,
    )


def test_wrong_hidden_dimension_fails() -> None:
    module = SwiGLU(
        hidden_size=128,
        intermediate_size=256,
    )

    x = torch.randn(
        2,
        8,
        64,
    )

    with pytest.raises(ValueError):
        module(x)


def test_invalid_hidden_size_fails() -> None:
    with pytest.raises(ValueError):
        SwiGLU(
            hidden_size=0,
            intermediate_size=128,
        )


def test_invalid_intermediate_size_fails() -> None:
    with pytest.raises(ValueError):
        SwiGLU(
            hidden_size=128,
            intermediate_size=0,
        )


def test_swiglu_preserves_last_dimension() -> None:
    module = SwiGLU(
        hidden_size=64,
        intermediate_size=192,
    )

    for shape in [
        (1, 64),
        (4, 64),
        (2, 8, 64),
        (2, 3, 8, 64),
    ]:
        x = torch.randn(*shape)

        output = module(x)

        assert output.shape == x.shape
