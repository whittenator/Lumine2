"""GPU profile and per-device tuning constants for ROCm (AMD RDNA4, e.g. RX 9070 XT / gfx1201).

Single source of truth for device checks and kernel dispatch knobs.

Note: on ROCm ``torch.cuda.get_device_capability()`` returns the gfx major/minor, so a
gfx1201 card reports ``(12, 0)``, the same as an NVIDIA SM120 GPU. Never use the
capability to pick kernels; use ``gcnArchName`` instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from sash import config
import torch


SUPPORTED_GFX = ("gfx1200", "gfx1201")   # RDNA4: RX 9060 / RX 9070 (XT)

_GFX_CACHE: dict[int, str] = {}
_CU_COUNT_CACHE: dict[int, int] = {}


def is_rocm() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _resolve_device_index(device=None) -> int | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.cuda.current_device()
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    return dev.index if dev.index is not None else torch.cuda.current_device()


def get_gfx_arch_cached(device=None) -> str | None:
    """Base gfx target of the device, e.g. ``gfx1201`` (feature suffixes like ``:xnack-`` dropped)."""
    idx = _resolve_device_index(device)
    if idx is None:
        return None
    gfx = _GFX_CACHE.get(idx)
    if gfx is None:
        name = getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "") or ""
        gfx = name.split(":")[0]
        _GFX_CACHE[idx] = gfx
    return gfx


def get_cu_count_cached(device=None) -> int:
    """Compute units (ROCm reports them as multi_processor_count)."""
    idx = _resolve_device_index(device)
    if idx is None:
        return 0
    cnt = _CU_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _CU_COUNT_CACHE[idx] = cnt
    return cnt


@dataclass(frozen=True)
class ArchProfile:
    """Immutable per-device hardware & tuning profile."""

    arch_name: str               # "rdna4" | "generic"
    gfx: str                     # e.g. "gfx1201"
    cu_count: int
    decode_nsplit: int           # split-KV count of the fused paged FP8 decode attention
    gdn_bv: int                  # value block of the T=4 GDN decode kernel
    draft_block_h: int           # hidden block of the reasoning draft head
    draft_use_fp16: bool         # draft head unpacks FP8 weights to FP16 for tl.dot
    unified_decode_graph: bool   # one HIP graph per speculative step (UNIFIED_DECODE_GRAPH)
    fused_fp8_decode: bool       # FP8xFP8 decode trunk + fused Split-K epilogues (FUSED_FP8_DECODE)
    decode_gemv_f16: bool        # FP8->FP16 Split-K decode GEMV (DECODE_GEMV_F16)
    vit_fp8_opt: bool            # FP8 ViT blocks (VIT_FP8_OPT)
    use_fast_accum: bool = False  # _scaled_mm fast accumulation (an NVIDIA option; off on ROCm)

    @property
    def is_rdna4(self) -> bool:
        return self.gfx in SUPPORTED_GFX


def resolve_arch_profile(
    gfx: str | None,
    cu_count: int = 0,
    env: dict[str, str] | None = None,
) -> ArchProfile:
    """Pure resolver for an explicit (gfx, cu_count, env) tuple (unit-testable on CPU)."""
    gfx = gfx or ""
    is_rdna4 = gfx in SUPPORTED_GFX
    return ArchProfile(
        arch_name="rdna4" if is_rdna4 else "generic",
        gfx=gfx,
        cu_count=cu_count,
        decode_nsplit=config.get_int("FUSED_DECODE_NSPLIT", environ=env),
        gdn_bv=16,
        draft_block_h=128,
        draft_use_fp16=True,
        unified_decode_graph=config.get_bool("UNIFIED_DECODE_GRAPH", False, environ=env),
        fused_fp8_decode=config.get_bool("FUSED_FP8_DECODE", False, environ=env),
        decode_gemv_f16=config.get_bool("DECODE_GEMV_F16", False, environ=env),
        vit_fp8_opt=config.get_bool("VIT_FP8_OPT", False, environ=env),
    )


def get_arch_profile(device=None, kv_heads: int = 4) -> ArchProfile:
    """Resolve the active ArchProfile for `device` honoring live environment overrides."""
    return resolve_arch_profile(get_gfx_arch_cached(device), cu_count=get_cu_count_cached(device))
