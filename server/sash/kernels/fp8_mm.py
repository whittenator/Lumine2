"""FP8 GEMM entry point: ``torch._scaled_mm`` (hipBLASLt) with a checked fallback.

hipBLASLt FP8 support differs between ROCm releases and GPU targets, especially
row-wise scaling on RDNA4 (gfx12). ``scaled_mm`` probes each scaling mode once on
the real device, uses ``torch._scaled_mm`` when it works and matches a reference,
and otherwise falls back to a BF16 matmul of the dequantized operands, which is
correct but slower. ``FP8_MM_FALLBACK=1`` forces the fallback for every mode.
``fp8_mm_report()`` says which path each mode uses.
"""
from __future__ import annotations

import torch

from sash import config

_SUPPORTED: dict[tuple[str, torch.dtype], bool] = {}
_ERRORS: dict[tuple[str, torch.dtype], str] = {}


def _mode(scale_a: torch.Tensor, scale_b: torch.Tensor) -> str:
    return "tensorwise" if scale_a.numel() == 1 and scale_b.numel() == 1 else "rowwise"


def _fallback(a, b, scale_a, scale_b, out_dtype):
    """a [M, K] fp8, b [K, N] fp8 (column-major view of an [N, K] weight)."""
    out = torch.matmul(a.to(torch.bfloat16), b.to(torch.bfloat16)).float()
    sa = scale_a.reshape(-1, 1) if scale_a.numel() > 1 else scale_a.reshape(())
    sb = scale_b.reshape(1, -1) if scale_b.numel() > 1 else scale_b.reshape(())
    return (out * sa * sb).to(out_dtype)


def _probe(mode: str, out_dtype: torch.dtype, device) -> bool:
    key = (mode, out_dtype)
    if key in _SUPPORTED:
        return _SUPPORTED[key]
    ok = False
    if not config.get_bool("FP8_MM_FALLBACK"):
        try:
            g = torch.Generator(device="cpu").manual_seed(0)
            m, k, n = 32, 256, 64
            a = (torch.randn(m, k, generator=g) * 4).to(device).to(torch.float8_e4m3fn)
            w = (torch.randn(n, k, generator=g) * 4).to(device).to(torch.float8_e4m3fn)
            if mode == "tensorwise":
                sa = torch.tensor([0.5], device=device)
                sb = torch.tensor([0.25], device=device)
            else:
                sa = torch.rand(m, 1, generator=g).to(device) + 0.5
                sb = torch.rand(1, n, generator=g).to(device) + 0.5
            got = torch._scaled_mm(a, w.t(), scale_a=sa, scale_b=sb, out_dtype=out_dtype)
            ref = _fallback(a, w.t(), sa, sb, torch.float32)
            err = (got.float() - ref).abs().max().item()
            tol = 0.02 * ref.abs().max().item() + 1e-3
            ok = err <= tol
            if not ok:
                _ERRORS[key] = f"mismatch: max abs err {err:.4g} > {tol:.4g}"
        except Exception as exc:  # unsupported on this ROCm / GPU combination
            _ERRORS[key] = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
    else:
        _ERRORS[key] = "forced by FP8_MM_FALLBACK"
    _SUPPORTED[key] = ok
    return ok


def scaled_mm(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor,
              out_dtype: torch.dtype = torch.bfloat16, use_fast_accum: bool = False) -> torch.Tensor:
    """Drop-in for ``torch._scaled_mm(a, b, scale_a=..., scale_b=..., out_dtype=...)``."""
    if _probe(_mode(scale_a, scale_b), out_dtype, a.device):
        return torch._scaled_mm(a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype,
                                use_fast_accum=use_fast_accum)
    return _fallback(a, b, scale_a, scale_b, out_dtype)


def fp8_mm_report(device="cuda") -> dict[str, str]:
    """Probe every mode the engine uses and report the path each one takes."""
    report = {}
    for mode, dtype in (("tensorwise", torch.bfloat16), ("tensorwise", torch.float32),
                        ("rowwise", torch.bfloat16)):
        ok = _probe(mode, dtype, device)
        name = f"{mode}_{str(dtype).removeprefix('torch.')}"
        report[name] = "torch._scaled_mm" if ok else f"fallback ({_ERRORS.get((mode, dtype), '')})"
    return report
