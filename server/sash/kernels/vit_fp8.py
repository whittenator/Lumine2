"""Fused FP8 ViT Encoder Kernels (1-Pass Epilogues + attention-backend attention).

Engineered for Qwen3.5-9B's 27-layer ViT (`hidden=1152, heads=16, head_dim=72,
intermediate=4304 -> padded 4352`):
  * Kernels:
    - Unit-scale BF16 `fp8_mm.scaled_mm(..., out_dtype=bf16)` (hipBLASLt, checked fallback)
      with per-row activation scale * weight scale folded into downstream epilogues.
    - Fused single-pass `AddScaledBias + LayerNorm + RowFP8`.
    - True 1-pass `ScaledBias + GELU + RowFP8` (`4x1024 + 256` split for 4304/4352).
  * Inner bidirectional attention: `fused_vit_qkv_bias_rope` + `attention_backend.flash_attn_func`.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from sash.kernels.arch_profile import get_arch_profile
from sash.kernels.fp8_mm import scaled_mm as _fp8_scaled_mm



@triton.jit
def _gelu_tanh(v):
    arg = 0.7978845608028654 * (v + 0.044715 * v * v * v)
    return 0.5 * v * (1.0 + (2.0 * tl.sigmoid(2.0 * arg) - 1.0))


@triton.jit
def _vit_add_scaled_bias_ln_rowfp8(
    X_IO, Y_RAW, Y_ROW_SC, Y_W_SC, BIAS, NW, NB, OUT_FP8, SCALE_OUT,
    N, stride_x,
    D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    off = row.to(tl.int64) * stride_x + cols
    x = tl.load(X_IO + off, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        sc = tl.load(Y_ROW_SC + row) * tl.load(Y_W_SC)
        y = (
            tl.load(Y_RAW + off, mask=mask, other=0.0).to(tl.float32) * sc
            + tl.load(BIAS + cols, mask=mask, other=0.0).to(tl.float32)
        )
        x = x + y
        tl.store(X_IO + off, x.to(tl.bfloat16), mask=mask)
    mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / D
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.math.rsqrt(var + EPS)
    nw = tl.load(NW + cols, mask=mask, other=0.0).to(tl.float32)
    nb = tl.load(NB + cols, mask=mask, other=0.0).to(tl.float32)
    y_ln = xc * rstd * nw + nb
    amax = tl.maximum(tl.max(tl.where(mask, tl.abs(y_ln), 0.0), axis=0), 1e-12)
    q = tl.clamp(y_ln * (448.0 / amax), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT_FP8 + row.to(tl.int64) * D + cols, q, mask=mask)
    tl.store(SCALE_OUT + row, amax / 448.0)


@triton.jit
def _vit_add_scaled_bias_inplace(
    X_IO, Y_RAW, Y_ROW_SC, Y_W_SC, BIAS,
    N, D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    off = row.to(tl.int64) * D + cols
    sc = tl.load(Y_ROW_SC + row) * tl.load(Y_W_SC)
    x = tl.load(X_IO + off, mask=mask, other=0.0).to(tl.float32)
    y = (
        tl.load(Y_RAW + off, mask=mask, other=0.0).to(tl.float32) * sc
        + tl.load(BIAS + cols, mask=mask, other=0.0).to(tl.float32)
    )
    tl.store(X_IO + off, (x + y).to(tl.bfloat16), mask=mask)


@triton.jit
def _vit_scaled_bias_gelu_rowfp8_1pass_4304(
    X_RAW, X_ROW_SC, X_W_SC, BIAS, OUT_FP8, SCALE_OUT,
    N, stride_x,
    D_IN: tl.constexpr, D_PAD: tl.constexpr,
):
    """True 1-pass Bias+GELU+RowFP8 for D_IN=4304, D_PAD=4352 (4x1024 + 256, 0 spills)."""
    row = tl.program_id(0)
    base_in = X_RAW + row.to(tl.int64) * stride_x
    base_out = OUT_FP8 + row.to(tl.int64) * D_PAD
    sc = tl.load(X_ROW_SC + row) * tl.load(X_W_SC)

    c0 = tl.arange(0, 1024)
    c1 = 1024 + c0
    c2 = 2048 + c0
    c3 = 3072 + c0
    c4 = 4096 + tl.arange(0, 256)
    m4 = c4 < D_IN

    g0 = _gelu_tanh(tl.load(base_in + c0).to(tl.float32) * sc + tl.load(BIAS + c0).to(tl.float32))
    g1 = _gelu_tanh(tl.load(base_in + c1).to(tl.float32) * sc + tl.load(BIAS + c1).to(tl.float32))
    g2 = _gelu_tanh(tl.load(base_in + c2).to(tl.float32) * sc + tl.load(BIAS + c2).to(tl.float32))
    g3 = _gelu_tanh(tl.load(base_in + c3).to(tl.float32) * sc + tl.load(BIAS + c3).to(tl.float32))
    g4 = tl.where(
        m4,
        _gelu_tanh(
            tl.load(base_in + c4, mask=m4, other=0.0).to(tl.float32) * sc
            + tl.load(BIAS + c4, mask=m4, other=0.0).to(tl.float32)
        ),
        0.0,
    )

    am01 = tl.maximum(tl.max(tl.abs(g0), axis=0), tl.max(tl.abs(g1), axis=0))
    am23 = tl.maximum(tl.max(tl.abs(g2), axis=0), tl.max(tl.abs(g3), axis=0))
    amax = tl.maximum(tl.maximum(tl.maximum(am01, am23), tl.max(tl.abs(g4), axis=0)), 1e-12)
    inv_s = 448.0 / amax
    tl.store(SCALE_OUT + row, amax / 448.0)

    tl.store(base_out + c0, tl.clamp(g0 * inv_s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_out + c1, tl.clamp(g1 * inv_s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_out + c2, tl.clamp(g2 * inv_s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_out + c3, tl.clamp(g3 * inv_s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(base_out + c4, tl.clamp(g4 * inv_s, -448.0, 448.0).to(tl.float8e4nv))


@triton.jit
def _vit_scaled_bias_gelu_rowfp8_tiled(
    X_RAW, X_ROW_SC, X_W_SC, BIAS, OUT_FP8, SCALE_OUT,
    N, stride_x,
    D_IN: tl.constexpr, D_PAD: tl.constexpr, TILE: tl.constexpr,
):
    """General tiled Bias+GELU+RowFP8 fallback for arbitrary D_IN <= D_PAD."""
    row = tl.program_id(0)
    base_in = X_RAW + row.to(tl.int64) * stride_x
    base_out = OUT_FP8 + row.to(tl.int64) * D_PAD
    sc = tl.load(X_ROW_SC + row) * tl.load(X_W_SC)
    amax = 1e-12
    for off in tl.static_range(0, D_IN, TILE):
        cols = off + tl.arange(0, TILE)
        m = cols < D_IN
        v = tl.load(base_in + cols, mask=m, other=0.0).to(tl.float32) * sc + tl.load(BIAS + cols, mask=m, other=0.0).to(tl.float32)
        g = tl.where(m, _gelu_tanh(v), 0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(g), axis=0))
    inv_s = 448.0 / amax
    tl.store(SCALE_OUT + row, amax / 448.0)
    for off in tl.static_range(0, D_PAD, TILE):
        cols = off + tl.arange(0, TILE)
        m_in = cols < D_IN
        m_pad = cols < D_PAD
        v = tl.load(base_in + cols, mask=m_in, other=0.0).to(tl.float32) * sc + tl.load(BIAS + cols, mask=m_in, other=0.0).to(tl.float32)
        g = tl.where(m_in, _gelu_tanh(v), 0.0)
        tl.store(base_out + cols, tl.clamp(g * inv_s, -448.0, 448.0).to(tl.float8e4nv), mask=m_pad)


@triton.jit
def _vit_row_fp8_quant(X, OUT_FP8, SCALE_OUT, N, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X + row.to(tl.int64) * D + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0), 1e-12)
    q = tl.clamp(x * (448.0 / amax), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT_FP8 + row.to(tl.int64) * D + cols, q, mask=mask)
    tl.store(SCALE_OUT + row, amax / 448.0)


@triton.jit
def _vit_scale_raw_bf16_inplace(
    Y_RAW, Y_ROW_SC, Y_W_SC,
    N, D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    off = row.to(tl.int64) * D + cols
    sc = tl.load(Y_ROW_SC + row) * tl.load(Y_W_SC)
    y = tl.load(Y_RAW + off, mask=mask, other=0.0).to(tl.float32) * sc
    tl.store(Y_RAW + off, y.to(tl.bfloat16), mask=mask)


_VIT_FP8_WS: dict = {}


def _get_vit_ws(
    n: int, h: int, d: int, d_attn: int, d_pad_fc2: int, device: torch.device,
):
    key = (n, h, d, d_attn, d_pad_fc2, device)
    ws = _VIT_FP8_WS.get(key)
    if ws is None:
        if len(_VIT_FP8_WS) >= 8:
            _VIT_FP8_WS.clear()
        n_pad = max(128, ((n + 127) // 128) * 128)
        unit = torch.ones(1, dtype=torch.float32, device=device)
        unit_row = torch.ones((n,), dtype=torch.float32, device=device)
        attn_bf16 = torch.empty((n, d_attn), dtype=torch.bfloat16, device=device)
        h_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=device)
        attn_fp8 = h_fp8 if d_attn == d else torch.empty((n, d_attn), dtype=torch.float8_e4m3fn, device=device)
        h_sc = torch.empty((n,), dtype=torch.float32, device=device)
        fc1_fp8 = torch.empty((n, d_pad_fc2), dtype=torch.float8_e4m3fn, device=device)
        fc1_sc = torch.empty((n,), dtype=torch.float32, device=device)
        ws = (n_pad, unit, unit_row, attn_bf16, h_fp8, attn_fp8, h_sc, fc1_fp8, fc1_sc)
        _VIT_FP8_WS[key] = ws
    return ws


def vit_blocks_forward_fp8(
    xi: torch.Tensor,
    vit_w,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Run all ViT transformer blocks on `xi` [N, D] in place using fused FP8 epilogues."""
    N, D = xi.shape
    H_full = vit_w.heads
    HD = D // H_full
    assert HD == 72, f"vit_blocks_forward_fp8 specialized for head_dim=72, got {HD}"
    blocks = vit_w.blocks
    if not blocks:
        return xi
    H = H_full
    D_attn = H * HD
    profile = get_arch_profile(xi.device)
    use_fast_accum = profile.use_fast_accum

    d_in_fc1 = int(blocks[0].fc1_b.shape[0])
    d_pad_fc2 = int(blocks[0].fc2_fp8.shape[1])
    block_d = max(128, triton.next_power_of_2(D))
    block_d_attn = max(128, triton.next_power_of_2(D_attn))
    assert block_d <= 2048, f"hidden dim {D} exceeds single-CTA LN block"

    (
        n_pad, unit, unit_row, attn_bf16, h_fp8, attn_fp8, h_sc, fc1_fp8, fc1_sc,
    ) = _get_vit_ws(N, H, D, D_attn, d_pad_fc2, xi.device)

    xi = xi.contiguous()
    use_1pass_4304 = (d_in_fc1 == 4304 and d_pad_fc2 == 4352)

    from sash.kernels.attention_backend import flash_attn_func
    from sash.kernels.kernels import fused_vit_qkv_bias_rope

    # Initial LayerNorm + RowFP8 for block 0 (no residual add).
    b0 = blocks[0]
    _vit_add_scaled_bias_ln_rowfp8[(N,)](
        xi, xi, h_sc, unit, b0.proj_b, b0.n1w, b0.n1b, h_fp8, h_sc,
        N, xi.stride(0), D=D, BLOCK=block_d, EPS=1e-6, HAS_RESIDUAL=False,
        num_warps=4,
    )

    n_blocks = len(blocks)
    for bi, vb in enumerate(blocks):
        qkv_raw = _fp8_scaled_mm(
            h_fp8, vb.qkv_fp8.t(), scale_a=unit, scale_b=unit,
            out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum,
        )
        qkv_scaled = (qkv_raw.float() * (h_sc[:, None] * vb.qkv_s)).to(torch.bfloat16)
        q, k, v = fused_vit_qkv_bias_rope(qkv_scaled, vb.qkv_b, cos, sin, H)
        attn_out = flash_attn_func(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), causal=False)[0]
        attn_bf16.copy_(attn_out.reshape(N, D_attn))
        _vit_row_fp8_quant[(N,)](
            attn_bf16, attn_fp8, h_sc, N, D=D_attn, BLOCK=block_d_attn, num_warps=4,
        )
        proj_raw = _fp8_scaled_mm(
            attn_fp8, vb.proj_fp8.t(), scale_a=unit, scale_b=unit,
            out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum,
        )
        proj_row_sc, proj_w_sc = h_sc, vb.proj_s
        _vit_add_scaled_bias_ln_rowfp8[(N,)](
            xi, proj_raw, proj_row_sc, proj_w_sc, vb.proj_b, vb.n2w, vb.n2b, h_fp8, h_sc,
            N, xi.stride(0), D=D, BLOCK=block_d, EPS=1e-6, HAS_RESIDUAL=True,
            num_warps=4,
        )
        fc1_raw = _fp8_scaled_mm(
            h_fp8, vb.fc1_fp8.t(), scale_a=unit, scale_b=unit,
            out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum,
        )
        if use_1pass_4304:
            _vit_scaled_bias_gelu_rowfp8_1pass_4304[(N,)](
                fc1_raw, h_sc, vb.fc1_s, vb.fc1_b, fc1_fp8, fc1_sc,
                N, fc1_raw.stride(0), D_IN=4304, D_PAD=4352, num_warps=8,
            )
        else:
            _vit_scaled_bias_gelu_rowfp8_tiled[(N,)](
                fc1_raw, h_sc, vb.fc1_s, vb.fc1_b, fc1_fp8, fc1_sc,
                N, fc1_raw.stride(0), D_IN=d_in_fc1, D_PAD=d_pad_fc2, TILE=1024, num_warps=4,
            )
        fc2_raw = _fp8_scaled_mm(
            fc1_fp8, vb.fc2_fp8.t(), scale_a=unit, scale_b=unit,
            out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum,
        )
        fc2_row_sc, fc2_w_sc = fc1_sc, vb.fc2_s
        if bi + 1 < n_blocks:
            nb = blocks[bi + 1]
            _vit_add_scaled_bias_ln_rowfp8[(N,)](
                xi, fc2_raw, fc2_row_sc, fc2_w_sc, vb.fc2_b, nb.n1w, nb.n1b, h_fp8, h_sc,
                N, xi.stride(0), D=D, BLOCK=block_d, EPS=1e-6, HAS_RESIDUAL=True,
                num_warps=4,
            )
        else:
            _vit_add_scaled_bias_inplace[(N,)](
                xi, fc2_raw, fc2_row_sc, fc2_w_sc, vb.fc2_b, N, D=D, BLOCK=block_d,
                num_warps=4,
            )
    return xi
