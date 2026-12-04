"""Attention entry points for ROCm, with the two flash-attn signatures the engine uses.

ATTENTION_BACKEND selects the implementation explicitly; there is no silent fallback.

  * ``sdpa`` (default): PyTorch scaled_dot_product_attention. On ROCm it runs AOTriton
    flash / memory-efficient kernels and needs no extra package.
  * ``fa2``: the ``flash_attn`` package. On AMD this needs the Triton build of
    flash-attn (``FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE``); use it only if it is
    measured faster on the target GPU.

Both functions take ``[B, T, H, D]`` tensors like flash-attn. Keys and values may
have fewer heads than queries (grouped-query attention). Causal masking is aligned
to the end of the keys (flash-attn semantics): query ``i`` of ``Tq`` sees keys
``0 .. Tk - Tq + i``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from sash import config

ATTENTION_BACKEND = (config.get_str("ATTENTION_BACKEND") or "sdpa").lower()
ATTENTION_BACKENDS = ("sdpa", "fa2")


def _sdpa(q, k, v, attn_mask=None, is_causal=False, scale=None):
    """SDPA on [B, H, T, D] tensors with grouped-query heads."""
    if k.shape[1] != q.shape[1] and attn_mask is None:
        # The flash path handles grouped heads natively, without copying K/V.
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale,
                                              enable_gqa=True)
    if k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal,
                                          scale=scale)


def _lower_right_causal_mask(tq: int, tk: int, device) -> torch.Tensor:
    """Boolean [tq, tk] mask, True where query i may attend key j (j <= tk - tq + i)."""
    qi = torch.arange(tq, device=device).unsqueeze(1)
    kj = torch.arange(tk, device=device).unsqueeze(0)
    return kj <= qi + (tk - tq)


def sdpa_attn_func(q, k, v, causal: bool = False, softmax_scale=None):
    """flash_attn_func(q, k, v, causal) on [B, T, H, D] tensors."""
    tq, tk = q.shape[1], k.shape[1]
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if not causal:
        out = _sdpa(qt, kt, vt, scale=softmax_scale)
    elif tq == tk:
        out = _sdpa(qt, kt, vt, is_causal=True, scale=softmax_scale)
    elif tq == 1:
        # One query at the end of the keys sees every key.
        out = _sdpa(qt, kt, vt, scale=softmax_scale)
    else:
        mask = _lower_right_causal_mask(tq, tk, q.device)
        out = _sdpa(qt, kt, vt, attn_mask=mask, scale=softmax_scale)
    return out.transpose(1, 2)


def sdpa_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                           causal: bool = True, softmax_scale=None):
    """flash_attn_with_kvcache for contiguous [B, L, KVH, D] caches.

    Appends ``k``/``v`` at ``cache_seqlens`` and attends over the cache. Every shape is
    static and the lengths stay on the GPU, so the call can be captured in a HIP graph:
    the whole cache is read and positions past each row's length are masked out.
    """
    B, T = q.shape[0], q.shape[1]
    L = k_cache.shape[1]
    device = q.device
    if cache_seqlens is None:
        lens = torch.zeros(B, dtype=torch.int64, device=device)
    elif isinstance(cache_seqlens, int):
        lens = torch.full((B,), cache_seqlens, dtype=torch.int64, device=device)
    else:
        lens = cache_seqlens.to(torch.int64).reshape(-1).expand(B)
    steps = torch.arange(T, device=device)
    if k is not None:
        for b in range(B):
            pos = lens[b] + steps
            k_cache[b].index_copy_(0, pos, k[b].to(k_cache.dtype))
            v_cache[b].index_copy_(0, pos, v[b].to(v_cache.dtype))
    total = lens + (T if k is not None else 0)                          # [B]
    kj = torch.arange(L, device=device).view(1, 1, L)
    if causal:
        limit = (total.view(B, 1) - T + steps.view(1, T)).unsqueeze(-1)   # [B, T, 1]
        mask = kj <= limit
    else:
        mask = (kj < total.view(B, 1, 1)).expand(B, T, L)
    out = _sdpa(q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2),
                attn_mask=mask.unsqueeze(1), scale=softmax_scale)
    return out.transpose(1, 2)


if ATTENTION_BACKEND == "sdpa":
    flash_attn_func = sdpa_attn_func
    flash_attn_with_kvcache = sdpa_attn_with_kvcache
elif ATTENTION_BACKEND == "fa2":
    try:
        from flash_attn import flash_attn_func, flash_attn_with_kvcache
    except ImportError as exc:
        raise ImportError(
            "ATTENTION_BACKEND=fa2 needs the ROCm Triton build of flash-attn "
            "(FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE). Use ATTENTION_BACKEND=sdpa otherwise."
        ) from exc
else:
    raise ValueError(f"Unsupported ATTENTION_BACKEND={ATTENTION_BACKEND!r}; use sdpa or fa2")
