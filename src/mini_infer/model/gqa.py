from __future__ import annotations

import math

import torch

from mini_infer.model.attention import build_causal_mask


def grouped_query_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Manual grouped-query attention (GQA).

    Tensor layouts:

        q:
            [batch, query_heads, query_length, head_dim]

        k:
            [batch, kv_heads, key_length, head_dim]

        v:
            [batch, kv_heads, key_length, head_dim]

    Requirements:

        query_heads % kv_heads == 0

    Each KV head is shared by:

        query_heads // kv_heads

    query heads.

    This implementation avoids physically repeating K and V.
    """

    if q.ndim != 4:
        raise ValueError(
            "q must have shape "
            "[batch, query_heads, query_length, head_dim]"
        )

    if k.ndim != 4:
        raise ValueError(
            "k must have shape "
            "[batch, kv_heads, key_length, head_dim]"
        )

    if v.ndim != 4:
        raise ValueError(
            "v must have shape "
            "[batch, kv_heads, key_length, head_dim]"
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

    batch = q.shape[0]

    if k.shape[0] != batch or v.shape[0] != batch:
        raise ValueError(
            "q, k and v batch sizes must match"
        )

    query_heads = q.shape[1]
    kv_heads = k.shape[1]

    if v.shape[1] != kv_heads:
        raise ValueError(
            "k and v must have the same number of KV heads"
        )

    if kv_heads <= 0:
        raise ValueError(
            "kv_heads must be positive"
        )

    if query_heads % kv_heads != 0:
        raise ValueError(
            "query_heads must be divisible by kv_heads: "
            f"{query_heads} % {kv_heads} != 0"
        )

    query_length = q.shape[2]
    key_length = k.shape[2]

    if v.shape[2] != key_length:
        raise ValueError(
            "k and v sequence lengths must match"
        )

    if query_length > key_length:
        raise ValueError(
            "query_length cannot exceed key_length"
        )

    head_dim = q.shape[3]

    if k.shape[3] != head_dim or v.shape[3] != head_dim:
        raise ValueError(
            "q, k and v head dimensions must match"
        )

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if scale <= 0:
        raise ValueError(
            f"scale must be positive, got {scale}"
        )

    groups_per_kv_head = query_heads // kv_heads

    input_dtype = q.dtype

    # Reference path uses FP32 for numerical stability.
    q_fp32 = q.float()
    k_fp32 = k.float()
    v_fp32 = v.float()

    # ---------------------------------------------------------
    # Instead of expanding:
    #
    # K: [B, KV, K, D]
    #
    # into:
    #
    # K: [B, QH, K, D]
    #
    # reshape query heads into groups:
    #
    # Q:
    # [B, QH, Q, D]
    #
    # ->
    #
    # [B, KV, GROUPS, Q, D]
    # ---------------------------------------------------------

    q_grouped = q_fp32.reshape(
        batch,
        kv_heads,
        groups_per_kv_head,
        query_length,
        head_dim,
    )

    # Add a broadcastable group dimension.
    #
    # [B, KV, K, D]
    #
    # ->
    #
    # [B, KV, 1, K, D]

    k_grouped = k_fp32.unsqueeze(2)
    v_grouped = v_fp32.unsqueeze(2)

    # [B,KV,G,Q,D] @ [B,KV,1,D,K]
    #
    # ->
    #
    # [B,KV,G,Q,K]

    scores = torch.matmul(
        q_grouped,
        k_grouped.transpose(-2, -1),
    )

    scores = scores * scale

    causal_mask = build_causal_mask(
        query_length,
        key_length,
        device=q.device,
    )

    # [Q,K]
    #
    # ->
    #
    # [1,1,1,Q,K]

    causal_mask = causal_mask[
        None,
        None,
        None,
        :,
        :,
    ]

    scores = scores.masked_fill(
        ~causal_mask,
        float("-inf"),
    )

    attention_weights = torch.softmax(
        scores,
        dim=-1,
    )

    # [B,KV,G,Q,K] @ [B,KV,1,K,D]
    #
    # ->
    #
    # [B,KV,G,Q,D]

    output = torch.matmul(
        attention_weights,
        v_grouped,
    )

    # Merge KV-group and group-within-KV dimensions.
    #
    # [B,KV,G,Q,D]
    #
    # ->
    #
    # [B,QH,Q,D]

    output = output.reshape(
        batch,
        query_heads,
        query_length,
        head_dim,
    )

    output = output.to(input_dtype)

    if return_weights:
        weights = attention_weights.reshape(
            batch,
            query_heads,
            query_length,
            key_length,
        )

        return output, weights

    return output
