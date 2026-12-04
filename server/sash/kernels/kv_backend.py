"""KV cache backends for the attention layers, selected by KV_CACHE_DTYPE.

Encapsulates the KV cache implementations behind one interface:
  * `PagedFP8Backend` (fp8): 128-token paged FP8 KV (gathered BF16 prefill
    attention + fused Triton paged split-KV decode + paged slide).
  * `ContigBF16Backend` (bf16): contiguous BF16 KV through the attention backend.

Standardized methods:
  1. `alloc(max_seq_len, device)` & `reset(ex)`
  2. `prefill_attn(ex, layer_idx, q, k_new, v_new, kv_start)`
  3. `decode_attn(ex, layer_idx, q, k_new, v_new, kv_len_dev)`
  4. `slide_and_rotate(ex, offset, seq, drop_len, rope_count)`
  5. `snapshot_state(ex, seq_len)` & `restore_state(ex, snap)`
"""
from __future__ import annotations

import torch
from sash.kernels.arch_profile import ArchProfile


class KVCacheBackend:
    """Base interface for KV cache implementations."""

    kind: str = "paged_fp8"
    kv_dtype_name: str = "paged_fp8"

    def __init__(
        self,
        arch: ArchProfile,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ):
        self.arch = arch
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.sm_scale = head_dim ** -0.5
        self.dtype = dtype
        self.nsplit = arch.decode_nsplit
        self.max_seq_len = 0

    def init_executor_state(self, ex, max_seq_len: int, device) -> None:
        self.max_seq_len = max_seq_len

    def alloc(self, max_seq_len: int, device) -> list[torch.Tensor]:
        raise NotImplementedError

    def reset(self, ex) -> None:
        for kc, vc in ex.kv.values():
            kc.zero_()
            vc.zero_()

    def prefill_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_start: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def decode_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_len_dev: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def slide_and_rotate(
        self, ex, offset: int, seq: int, drop_len: int, rope_count: int,
    ) -> None:
        raise NotImplementedError

    def snapshot_state(self, ex, seq_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        raise NotImplementedError

    def restore_state(self, ex, snap: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        raise NotImplementedError

    def _sweep_orthogonal_slides(self, ex) -> None:
        """Exercise (%16 == 0 vs != 0) x (rotate vs shift) slide specializations."""
        for offset in (64, 67):
            for drop_len in (1024, 913):
                for keep_len in (4096, 4099):
                    seq = offset + drop_len + keep_len
                    if seq <= self.max_seq_len:
                        for rope_count in (41, 0):
                            self.slide_and_rotate(ex, offset, seq, drop_len, rope_count)
            for keep_len in (4096, 4099):
                seq = offset + keep_len
                if seq <= self.max_seq_len:
                    self.slide_and_rotate(ex, offset, seq, 0, 41)
        small_drops = (512, 515, 256, 259, 128, 131, 64, 67, 32, 35, 16, 19, 8, 4, 2, 1)
        for drop_len in small_drops:
            for offset in (64, 67):
                for keep_base in (512, 515, 1):
                    keep_len = min(keep_base, self.max_seq_len - offset - drop_len)
                    if keep_len > 0:
                        for rope_count in (17, 0):
                            self.slide_and_rotate(
                                ex, offset, offset + drop_len + keep_len, drop_len, rope_count
                            )

    def warmup_slide(self, ex) -> None:
        """Warm KV eviction/slide and inverse M-RoPE spin-back Triton specializations."""
        return None

    def warmup_attn_splits(self, ex) -> None:
        """Warm split-KV prefill / combine Triton specializations."""
        return None


class PagedFP8Backend(KVCacheBackend):
    """128-token paged FP8 KV backend (ROCm / RDNA4)."""

    kind = "paged_fp8"
    kv_dtype_name = "paged_fp8"

    def init_executor_state(self, ex, max_seq_len: int, device) -> None:
        from sash.kernels import paged_kv as _pkv

        self.max_seq_len = max_seq_len
        n_pages = _pkv.num_pages(max_seq_len)
        ex.kv_block_tables = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
        ex._dec_fi = None

    def alloc(self, max_seq_len: int, device) -> list[torch.Tensor]:
        from sash.kernels import paged_kv as _pkv

        self.max_seq_len = max_seq_len
        return [
            _pkv.alloc_paged_pool(max_seq_len, self.kv_heads, self.head_dim,
                                  torch.float8_e4m3fn, device),
            _pkv.alloc_paged_pool(max_seq_len, self.kv_heads, self.head_dim,
                                  torch.float8_e4m3fn, device),
        ]

    def prefill_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_start: int,
    ) -> torch.Tensor:
        from sash.kernels import paged_kv as _pkv
        from sash.kernels.attention_backend import flash_attn_func

        kc, vc = ex.kv[layer_idx]
        T = q.shape[1]
        end = kv_start + T
        if layer_idx == ex.kv_first_attn:
            ex._pf_fi = _pkv._tok_flat(kv_start, T, self.kv_heads, _pkv.PAGE_SIZE, k_new.device)
            ex.kv_seqlens.fill_(end)
        _pkv.paged_append(kc, None, k_new[0].to(torch.float8_e4m3fn), fi=ex._pf_fi)
        _pkv.paged_append(vc, None, v_new[0].to(torch.float8_e4m3fn), fi=ex._pf_fi)
        k_all = _pkv.paged_gather_tokens(kc, 0, end).to(self.dtype)
        v_all = _pkv.paged_gather_tokens(vc, 0, end).to(self.dtype)
        return flash_attn_func(q, k_all, v_all, causal=True)

    def decode_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_len_dev: torch.Tensor,
    ) -> torch.Tensor:
        from sash.kernels import paged_kv as _pkv

        kc, vc = ex.kv[layer_idx]
        T = q.shape[1]
        if layer_idx == ex.kv_first_attn:
            ex._dec_fi = _pkv._append_flat_idx(kv_len_dev, T, self.kv_heads, _pkv.PAGE_SIZE, k_new.device)
        _pkv.paged_append(kc, kv_len_dev, k_new[0].to(torch.float8_e4m3fn), fi=ex._dec_fi)
        _pkv.paged_append(vc, kv_len_dev, v_new[0].to(torch.float8_e4m3fn), fi=ex._dec_fi)
        return _pkv.fused_decode_attn_fp8_paged(
            q, kc, vc, kv_len_dev, self.kv_heads, self.sm_scale, nsplit=self.nsplit,
        )

    def slide_and_rotate(
        self, ex, offset: int, seq: int, drop_len: int, rope_count: int,
    ) -> None:
        from sash.kernels import paged_kv as _pkv

        _pkv.paged_slide_all(ex, offset, seq, drop_len, rope_count)

    def snapshot_state(self, ex, seq_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        from sash.kernels import paged_kv as _pkv

        return [
            (
                _pkv.paged_gather_tokens(kc, 0, seq_len).view(torch.uint8).cpu(),
                _pkv.paged_gather_tokens(vc, 0, seq_len).view(torch.uint8).cpu(),
            )
            for kc, vc in (ex.kv[i] for i in sorted(ex.kv))
        ]

    def restore_state(self, ex, snap: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        from sash.kernels import paged_kv as _pkv

        for (kc, vc), (k_bytes, v_bytes) in zip((ex.kv[i] for i in sorted(ex.kv)), snap):
            n = k_bytes.shape[1]
            fi = _pkv._tok_flat(0, n, self.kv_heads, _pkv.PAGE_SIZE, kc.device)
            _pkv.paged_append(kc, None, k_bytes[0].to(kc.device).view(torch.float8_e4m3fn), fi=fi)
            _pkv.paged_append(vc, None, v_bytes[0].to(vc.device).view(torch.float8_e4m3fn), fi=fi)

    def warmup_slide(self, ex) -> None:
        """Warm paged FP8 KV slide & spin-back specializations (aligned & intra-page unaligned)."""
        self._sweep_orthogonal_slides(ex)

class ContigBF16Backend(KVCacheBackend):
    """Contiguous BF16 K/V [1, max_len, KVH, D] on any GPU (KV_CACHE_DTYPE=bf16).

    Twice the KV memory of FP8, without FP8 rounding of keys and values. The
    layout matches the MTP draft cache, so attention uses the same backend calls:
    flash_attn_func for prefill and flash_attn_with_kvcache, which appends
    k_new/v_new at kv_len_dev inside the HIP graph, for decode.
    """

    kind = "contig_bf16"
    kv_dtype_name = "bf16"

    def alloc(self, max_seq_len: int, device) -> list[torch.Tensor]:
        self.max_seq_len = max_seq_len
        shape = (1, max_seq_len, self.kv_heads, self.head_dim)
        return [torch.zeros(shape, dtype=self.dtype, device=device),
                torch.zeros(shape, dtype=self.dtype, device=device)]

    def prefill_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_start: int,
    ) -> torch.Tensor:
        from sash.kernels.attention_backend import flash_attn_func

        kc, vc = ex.kv[layer_idx]
        end = kv_start + q.shape[1]
        kc[:, kv_start:end].copy_(k_new)
        vc[:, kv_start:end].copy_(v_new)
        if kv_start == 0:
            return flash_attn_func(q, k_new, v_new, causal=True)
        # Causal masking is aligned to the end of the keys, so each new query
        # sees the whole cached prefix plus the new tokens before it.
        return flash_attn_func(q, kc[:, :end], vc[:, :end], causal=True)

    def decode_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_len_dev: torch.Tensor,
    ) -> torch.Tensor:
        from sash.kernels.attention_backend import flash_attn_with_kvcache

        kc, vc = ex.kv[layer_idx]
        return flash_attn_with_kvcache(q, kc, vc, k=k_new, v=v_new,
                                       cache_seqlens=kv_len_dev, causal=True)

    def slide_and_rotate(
        self, ex, offset: int, seq: int, drop_len: int, rope_count: int,
    ) -> None:
        """Drop rows [offset, offset + drop_len) and rotate the moved keys back by rope_count."""
        new_seq = seq - drop_len
        if new_seq <= offset:
            return
        if drop_len:
            # Copy forward in non-overlapping chunks of <= min(drop_len, 4096) rows:
            # dst [pos, pos + n) lies strictly before src [pos + drop_len, pos + drop_len + n)
            # whenever n <= drop_len, avoiding a full-cache temporary .clone() (~256 MiB/layer).
            step = min(drop_len, 4096)
            for kc, vc in ex.kv.values():
                for pos in range(offset, new_seq, step):
                    n = min(step, new_seq - pos)
                    kc[0, pos:pos + n].copy_(kc[0, pos + drop_len:pos + drop_len + n])
                    vc[0, pos:pos + n].copy_(vc[0, pos + drop_len:pos + drop_len + n])
        if rope_count:
            cos_c, sin_c = ex._spinback_factors(rope_count)
            for kc, _ in ex.kv.values():
                for pos in range(offset, new_seq, 4096):
                    ex._spin_back(kc, pos, min(pos + 4096, new_seq), cos_c, sin_c)

    def snapshot_state(self, ex, seq_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        # copy=True: .cpu() on a CPU tensor would alias the live cache.
        return [(kc[:, :seq_len].to("cpu", copy=True), vc[:, :seq_len].to("cpu", copy=True))
                for kc, vc in (ex.kv[i] for i in sorted(ex.kv))]

    def restore_state(self, ex, snap: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        for (kc, vc), (k_saved, v_saved) in zip((ex.kv[i] for i in sorted(ex.kv)), snap):
            n = k_saved.shape[1]
            kc[:, :n].copy_(k_saved)
            vc[:, :n].copy_(v_saved)


KV_CACHE_DTYPES = ("fp8", "bf16")


def make_kv_backend(
    arch: ArchProfile, q_heads: int, kv_heads: int, head_dim: int, dtype: torch.dtype,
    kv_cache_dtype: str = "fp8",
) -> KVCacheBackend:
    """fp8 uses the paged FP8 layout; bf16 uses ContigBF16Backend."""
    if kv_cache_dtype not in KV_CACHE_DTYPES:
        raise ValueError(f"KV_CACHE_DTYPE={kv_cache_dtype!r}; use one of {', '.join(KV_CACHE_DTYPES)}")
    if kv_cache_dtype == "bf16":
        return ContigBF16Backend(arch, q_heads, kv_heads, head_dim, dtype)
    return PagedFP8Backend(arch, q_heads, kv_heads, head_dim, dtype)
