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


# A boolean mask sends SDPA to its math path, which materializes float32 scores of
# shape [B, H, Tq, Tk]. For an 893-token frame against a 20k-token context that is
# over 1 GB per call, and the allocator keeps the peak. On a 16 GB card shared with
# a game that pushes Windows into evicting GPU memory, which stalls prefill for
# seconds. Above this size the scores are computed in key chunks instead.
_MASKED_SCORE_BYTES = 32 << 20


def _masked_attn(q, k, v, limit, scale=None):
    """Attention on [B, H, T, D] tensors where query i of row b sees keys 0..limit[b, i].

    ``limit`` is an int64 tensor of shape [B or 1, Tq]. Every shape is static and
    nothing is read back to the host, so the call can be captured in a HIP graph.
    """
    B, Hq, Tq, D = q.shape
    Hk, Tk = k.shape[1], k.shape[2]
    kj = torch.arange(Tk, device=q.device)
    if B * Hq * Tq * Tk * 4 <= _MASKED_SCORE_BYTES:
        mask = (kj.view(1, 1, Tk) <= limit.unsqueeze(-1)).unsqueeze(1)    # [B, 1, Tq, Tk]
        return _sdpa(q, k, v, attn_mask=mask, scale=scale)
    return _chunked_masked_attn(q, k, v, limit, kj, scale)


def _chunked_masked_attn(q, k, v, limit, kj, scale=None):
    """Exact masked attention with an online softmax over key chunks (float32 math).

    Peak memory is one [B, Hq, Tq, chunk] score block, and grouped key/value heads
    are broadcast instead of repeated.
    """
    B, Hq, Tq, D = q.shape
    Hk, Tk, Dv = k.shape[1], k.shape[2], v.shape[-1]
    rep = Hq // Hk
    scale = D ** -0.5 if scale is None else scale
    chunk = max(128, (_MASKED_SCORE_BYTES // (B * Hq * Tq * 4)) // 128 * 128)
    # Query head h reads key head h // rep (repeat_interleave order), so the rep query
    # heads of one key head are contiguous and fold into the row dimension.
    qf = (q.float() * scale).reshape(B, Hk, rep * Tq, D)
    lim = limit.expand(B, Tq).repeat(1, rep).view(B, 1, rep * Tq, 1)
    m = torch.full((B, Hk, rep * Tq, 1), float("-inf"), device=q.device)
    l = torch.zeros((B, Hk, rep * Tq, 1), device=q.device)
    acc = torch.zeros((B, Hk, rep * Tq, Dv), device=q.device)
    for s in range(0, Tk, chunk):
        e = min(Tk, s + chunk)
        sc = qf @ k[:, :, s:e].float().transpose(-1, -2)                  # [B, Hk, rep*Tq, c]
        sc.masked_fill_(kj[s:e].view(1, 1, 1, e - s) > lim, float("-inf"))
        m_new = torch.maximum(m, sc.amax(dim=-1, keepdim=True))
        m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
        p = torch.exp(sc - m_safe)
        alpha = torch.exp(m - m_safe)
        l = l * alpha + p.sum(dim=-1, keepdim=True)
        acc = acc * alpha + p @ v[:, :, s:e].float()
        m = m_new
    out = acc / l.clamp_min(1e-30)
    return out.view(B, Hk, rep, Tq, Dv).reshape(B, Hq, Tq, Dv).to(q.dtype)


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
        limit = (torch.arange(tq, device=q.device) + (tk - tq)).unsqueeze(0)
        out = _masked_attn(qt, kt, vt, limit, scale=softmax_scale)
    return out.transpose(1, 2)


def sdpa_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                           causal: bool = True, softmax_scale=None):
    """flash_attn_with_kvcache for contiguous [B, L, KVH, D] caches.

    Appends ``k``/``v`` at ``cache_seqlens`` and attends over the cache. Every shape is
    static and the lengths stay on the GPU, so the call can be captured in a HIP graph:
    the whole cache is read and positions past each row's length are masked out.
    """
    B, T = q.shape[0], q.shape[1]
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
    if causal:
        limit = total.view(B, 1) - T + steps.view(1, T)                  # [B, T]
    else:
        limit = (total.view(B, 1) - 1).expand(B, T)
    out = _masked_attn(q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2),
                       limit, scale=softmax_scale)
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
