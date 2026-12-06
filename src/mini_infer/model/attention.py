from __future__ import annotations

import math

import torch


def build_causal_mask(
    query_length: int,
    key_length: int,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """
    Build a causal attention mask.

    Returns a boolean tensor with shape:

        [query_length, key_length]

    True means:
        attention is allowed.

    False means:
        attention is blocked.

    This function supports both:

        Prefill:
            query_length == key_length

        KV-cache / decode:
            query_length <= key_length

    For decode, queries are assumed to correspond to the
    most recent query_length positions in the KV sequence.
    """

    if query_length <= 0:
        raise ValueError(
            "query_length must be positive, "
            f"got {query_length}"
        )

    if key_length <= 0:
        raise ValueError(
            "key_length must be positive, "
            f"got {key_length}"
        )

    if query_length > key_length:
        raise ValueError(
            "query_length cannot be greater than "
            f"key_length: {query_length} > {key_length}"
        )

    # Example:
    #
    # query_length = 2
    # key_length   = 5
    #
    # The two queries represent absolute positions:
    #
    # 3 and 4
    #
    # Therefore:
    #
    # query 3 → keys 0,1,2,3
    # query 4 → keys 0,1,2,3,4

    query_offset = key_length - query_length

    query_positions = (
        torch.arange(
            query_length,
            device=device,
        ).unsqueeze(1)
        + query_offset
    )

    key_positions = torch.arange(
        key_length,
        device=device,
    ).unsqueeze(0)

    return key_positions <= query_positions


def manual_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Manual scaled dot-product causal attention.

    Tensor layout:

        q:
            [batch, heads, query_length, head_dim]

        k:
            [batch, heads, key_length, head_dim]

        v:
            [batch, heads, key_length, head_dim]

    This implementation intentionally performs the attention
    score calculation in FP32 when Q/K/V are FP16 or BF16.

    That gives us a numerically stable reference implementation.

    Later we will compare this implementation against:

        - PyTorch SDPA
        - torch.compile
        - Triton
        - custom CUDA kernels
    """

    if q.ndim != 4:
        raise ValueError(
            "q must have shape "
            "[batch, heads, query_length, head_dim]"
        )

    if k.ndim != 4:
        raise ValueError(
            "k must have shape "
            "[batch, heads, key_length, head_dim]"
        )

    if v.ndim != 4:
        raise ValueError(
            "v must have shape "
            "[batch, heads, key_length, head_dim]"
        )

    if not q.is_floating_point():
        raise TypeError("q must be floating point")

    if not k.is_floating_point():
        raise TypeError("k must be floating point")

    if not v.is_floating_point():
        raise TypeError("v must be floating point")

    if q.device != k.device or q.device != v.device:
        raise ValueError(
            "q, k and v must be on the same device"
        )

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            "q, k and v must have the same dtype"
        )

    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError(
            "q, k and v batch sizes must match"
        )

    if q.shape[1] != k.shape[1] or q.shape[1] != v.shape[1]:
        raise ValueError(
            "q, k and v must have the same number "
            "of heads for standard multi-head attention"
        )

    if k.shape[2] != v.shape[2]:
        raise ValueError(
            "k and v sequence lengths must match"
        )

    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError(
            "q, k and v head dimensions must match"
        )

    query_length = q.shape[2]
    key_length = k.shape[2]
    head_dim = q.shape[3]

    if query_length > key_length:
        raise ValueError(
            "query_length cannot exceed key_length"
        )

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if scale <= 0:
        raise ValueError(
            f"scale must be positive, got {scale}"
        )

    input_dtype = q.dtype

    # ---------------------------------------------------------
    # Reference implementation:
    #
    # Do the score computation in FP32.
    #
    # This is deliberately optimized for numerical correctness,
    # not maximum inference performance.
    # ---------------------------------------------------------

    q_fp32 = q.float()
    k_fp32 = k.float()
    v_fp32 = v.float()

    # [B, H, Q, D] @ [B, H, D, K]
    #
    #                ↓
    #
    #        [B, H, Q, K]

    scores = torch.matmul(
        q_fp32,
        k_fp32.transpose(-2, -1),
    )

    scores = scores * scale

    causal_mask = build_causal_mask(
        query_length,
        key_length,
        device=q.device,
    )

    # Expand:
    #
    # [Q, K]
    #
    #     ↓
    #
    # [1, 1, Q, K]
    #
    # Batch and head dimensions broadcast automatically.

    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

    scores = scores.masked_fill(
        ~causal_mask,
        float("-inf"),
    )

    attention_weights = torch.softmax(
        scores,
        dim=-1,
    )

    # [B,H,Q,K] @ [B,H,K,D]
    #
    #             ↓
    #
    #          [B,H,Q,D]

    output = torch.matmul(
        attention_weights,
        v_fp32,
    )

    output = output.to(input_dtype)

    if return_weights:
        return output, attention_weights

    return output
