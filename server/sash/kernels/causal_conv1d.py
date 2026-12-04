"""Depthwise causal 1-D convolution for GatedDeltaNet prefill, in plain PyTorch.

Replaces the CUDA-only ``causal_conv1d`` package with the same call signature as
its ``causal_conv1d_fn`` for the arguments the engine uses. Decode (T=4) uses the
Triton kernel in ``gdn_t4.causal_conv1d_t4``; this path runs once per prefill.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def causal_conv1d_fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
                     initial_states: torch.Tensor | None = None,
                     activation: str | None = None) -> torch.Tensor:
    """x [B, C, T], weight [C, K], initial_states [B, C, K-1] -> [B, C, T].

    Output t is sum_k weight[:, k] * x_padded[:, :, t + k], where x_padded is x with
    the K-1 previous inputs (initial_states, or zeros) prepended.
    """
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported activation {activation!r}")
    channels, width = weight.shape
    if initial_states is None:
        padded = F.pad(x, (width - 1, 0))
    else:
        padded = torch.cat([initial_states.to(x.dtype), x], dim=-1)
    out = F.conv1d(padded, weight.to(x.dtype).unsqueeze(1), bias=bias, groups=channels)
    return F.silu(out) if activation is not None else out
