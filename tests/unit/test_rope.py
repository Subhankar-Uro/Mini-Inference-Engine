from __future__ import annotations

import pytest
import torch

from mini_infer.model.rope import (
    RotaryEmbedding,
    apply_rotary_pos_emb,
    rotate_half,
)


def reference_rotate_half(
    x: torch.Tensor,
) -> torch.Tensor:
    half = x.shape[-1] // 2

    return torch.cat(
        (
            -x[..., half:],
            x[..., :half],
        ),
        dim=-1,
    )


def reference_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q_out = (
        q * cos
        + reference_rotate_half(q) * sin
    )

    k_out = (
        k * cos
        + reference_rotate_half(k) * sin
    )

    return q_out, k_out


def test_rotate_half() -> None:
    x = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0]]
    )

    actual = rotate_half(x)

    expected = torch.tensor(
        [[-3.0, -4.0, 1.0, 2.0]]
    )

    torch.testing.assert_close(
        actual,
        expected,
    )


def test_rotary_embedding_shapes() -> None:
    batch = 2
    sequence = 16
    head_dim = 64

    rope = RotaryEmbedding(
        head_dim=head_dim
    )

    position_ids = (
        torch.arange(sequence)
        .unsqueeze(0)
        .expand(batch, -1)
    )

    cos, sin = rope(
        position_ids,
        dtype=torch.float32,
    )

    assert cos.shape == (
        batch,
        sequence,
        head_dim,
    )

    assert sin.shape == (
        batch,
        sequence,
        head_dim,
    )


def test_position_zero_is_identity() -> None:
    torch.manual_seed(42)

    head_dim = 64

    rope = RotaryEmbedding(head_dim)

    position_ids = torch.zeros(
        1,
        1,
        dtype=torch.long,
    )

    cos, sin = rope(
        position_ids,
        dtype=torch.float32,
    )

    q = torch.randn(
        1,
        4,
        1,
        head_dim,
    )

    k = torch.randn(
        1,
        2,
        1,
        head_dim,
    )

    q_rot, k_rot = apply_rotary_pos_emb(
        q,
        k,
        cos,
        sin,
    )

    torch.testing.assert_close(
        q_rot,
        q,
    )

    torch.testing.assert_close(
        k_rot,
        k,
    )


def test_rope_matches_reference_cpu() -> None:
    torch.manual_seed(42)

    batch = 2
    sequence = 8
    query_heads = 8
    kv_heads = 2
    head_dim = 64

    rope = RotaryEmbedding(
        head_dim=head_dim
    )

    position_ids = (
        torch.arange(sequence)
        .unsqueeze(0)
        .expand(batch, -1)
    )

    q = torch.randn(
        batch,
        query_heads,
        sequence,
        head_dim,
    )

    k = torch.randn(
        batch,
        kv_heads,
        sequence,
        head_dim,
    )

    cos, sin = rope(
        position_ids,
        dtype=q.dtype,
    )

    actual_q, actual_k = (
        apply_rotary_pos_emb(
            q,
            k,
            cos,
            sin,
        )
    )

    expected_q, expected_k = (
        reference_rope(
            q,
            k,
            cos,
            sin,
        )
    )

    torch.testing.assert_close(
        actual_q,
        expected_q,
        rtol=1e-5,
        atol=1e-6,
    )

    torch.testing.assert_close(
        actual_k,
        expected_k,
        rtol=1e-5,
        atol=1e-6,
    )


def test_rope_preserves_vector_norm() -> None:
    torch.manual_seed(42)

    batch = 2
    sequence = 16
    query_heads = 4
    kv_heads = 2
    head_dim = 64

    rope = RotaryEmbedding(head_dim)

    position_ids = (
        torch.arange(sequence)
        .unsqueeze(0)
        .expand(batch, -1)
    )

    q = torch.randn(
        batch,
        query_heads,
        sequence,
        head_dim,
    )

    k = torch.randn(
        batch,
        kv_heads,
        sequence,
        head_dim,
    )

    cos, sin = rope(
        position_ids,
        dtype=q.dtype,
    )

    q_rot, k_rot = apply_rotary_pos_emb(
        q,
        k,
        cos,
        sin,
    )

    original_q_norm = torch.linalg.vector_norm(
        q,
        dim=-1,
    )

    rotated_q_norm = torch.linalg.vector_norm(
        q_rot,
        dim=-1,
    )

    original_k_norm = torch.linalg.vector_norm(
        k,
        dim=-1,
    )

    rotated_k_norm = torch.linalg.vector_norm(
        k_rot,
        dim=-1,
    )

    torch.testing.assert_close(
        original_q_norm,
        rotated_q_norm,
        rtol=1e-5,
        atol=1e-5,
    )

    torch.testing.assert_close(
        original_k_norm,
        rotated_k_norm,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_rope_cuda_fp16() -> None:
    torch.manual_seed(42)

    device = torch.device("cuda")

    batch = 2
    sequence = 32
    query_heads = 12
    kv_heads = 2
    head_dim = 128

    rope = RotaryEmbedding(
        head_dim=head_dim
    ).to(device)

    position_ids = (
        torch.arange(
            sequence,
            device=device,
        )
        .unsqueeze(0)
        .expand(batch, -1)
    )

    q = torch.randn(
        batch,
        query_heads,
        sequence,
        head_dim,
        dtype=torch.float16,
        device=device,
    )

    k = torch.randn(
        batch,
        kv_heads,
        sequence,
        head_dim,
        dtype=torch.float16,
        device=device,
    )

    cos, sin = rope(
        position_ids,
        dtype=torch.float16,
    )

    actual_q, actual_k = (
        apply_rotary_pos_emb(
            q,
            k,
            cos,
            sin,
        )
    )

    expected_q, expected_k = (
        reference_rope(
            q,
            k,
            cos,
            sin,
        )
    )

    assert actual_q.is_cuda
    assert actual_k.is_cuda

    assert actual_q.dtype == torch.float16
    assert actual_k.dtype == torch.float16

    torch.testing.assert_close(
        actual_q,
        expected_q,
        rtol=1e-3,
        atol=1e-3,
    )

    torch.testing.assert_close(
        actual_k,
        expected_k,
        rtol=1e-3,
        atol=1e-3,
    )


def test_invalid_odd_head_dim() -> None:
    with pytest.raises(ValueError):
        RotaryEmbedding(
            head_dim=63
        )


def test_invalid_position_shape() -> None:
    rope = RotaryEmbedding(
        head_dim=64
    )

    position_ids = torch.arange(8)

    with pytest.raises(ValueError):
        rope(
            position_ids,
            dtype=torch.float32,
        )
