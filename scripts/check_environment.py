from __future__ import annotations

import platform
import sys

import torch


def gib(value: int) -> float:
    return value / (1024**3)


def main() -> None:
    print("=" * 70)
    print("MINI-INFER ENVIRONMENT")
    print("=" * 70)

    print(f"Python       : {sys.version.split()[0]}")
    print(f"Platform     : {platform.platform()}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"Torch CUDA   : {torch.version.cuda}")
    print(f"CUDA usable  : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("MiniInfer requires CUDA for GPU development.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)

    print(f"GPU          : {props.name}")
    print(f"VRAM         : {gib(props.total_memory):.2f} GiB")
    print(f"Capability   : {props.major}.{props.minor}")

    # Real GPU operation.
    x = torch.randn(
        2048,
        2048,
        dtype=torch.float16,
        device=device,
    )

    y = x @ x

    torch.cuda.synchronize()

    assert y.is_cuda
    assert torch.isfinite(y).all()

    print(f"Allocated    : {gib(torch.cuda.memory_allocated()):.3f} GiB")
    print(f"Reserved     : {gib(torch.cuda.memory_reserved()):.3f} GiB")

    print()
    print("M00 ENVIRONMENT CHECK: PASSED")


if __name__ == "__main__":
    main()

