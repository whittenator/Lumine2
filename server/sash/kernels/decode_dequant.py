"""Finite e4m3 FP8 to BF16: bit-exact, including signed zero, on any Triton backend.

0x7f/0xff are NaN codes and this unpacker maps them to +/-480. Call
require_finite_weights during weight quantization; finite weights are then
clamped to +/-448 by the existing quantizer and never produce these codes.
"""
import torch
import triton
import triton.language as tl


def require_finite_weights(w):
    if not torch.isfinite(w).all():
        raise ValueError("fp8_quant_w: weight tensor contains inf/NaN")


@triton.jit
def _dq_e4m3_bf16(w):
    """fp8_e4m3 -> bf16 by portable integer bit manipulation (no inline assembly).

        e4m3 byte = [s][eeee][mmm]          exp bias 7
        bf16      = [s][eeeeeeee][mmmmmmm]  exp bias 127

    Shifting the 7 magnitude bits left by 4 gives a bf16 whose exponent field is
    the raw e4m3 exponent; the sign moves to bit 15. One multiply by 2^120 then
    rebiases 7 -> 127. **The rebias must be a multiply, not an exponent add**: the
    multiply renormalises zero and all 14 denormals, so every non-NaN code is exact
    (verified over all 256 codes).

    The two NaN codes 0x7F/0xFF come out as +/-480 rather than NaN. `fp8_quant_w`
    clamps to +/-448 and never emits them.
    """
    b = w.to(tl.uint8, bitcast=True).to(tl.uint16)
    bits = ((b & 0x80) << 8) | ((b & 0x7F) << 4)
    rebias = 1.329227995784916e+36  # 2**120, exact in fp32
    return (bits.to(tl.bfloat16, bitcast=True).to(tl.float32) * rebias).to(tl.bfloat16)
