"""Dependency and ROCm (RDNA4 / gfx1201) GPU smoke checks without loading model weights.

Run with ``python -m sash.check_install [--imports-only | --smoke | --verify-warmup]``.
"""
import argparse
import glob
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys

from sash import config
from sash import special_tokens as st


def _resolve_verify_model_path(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_p = config.get_str("MODEL_PATH") or ""
    if env_p:
        return env_p
    candidates = sorted(
        glob.glob(str(Path.home() / ".cache" / "huggingface" / "hub" / "models--*Qwen3.5-9B*" / "snapshots" / "*"))
    )
    for cand in reversed(candidates):
        if Path(cand, "config.json").exists():
            return cand
    raise RuntimeError(
        "MODEL_PATH (or --model-path) must point to a local Qwen3.5-9B model directory for --verify-warmup"
    )


def _run_verify_warmup(model_path: str) -> dict:
    from sash.kernels import triton_jit_guard
    triton_jit_guard.install_hooks()
    os.environ["MODEL_PATH"] = model_path

    import torch
    from sash import engine

    w = engine.load_weights(model_path)
    ex = engine.GraphExecutor(w)
    try:
        ex.warmup()
        ex.reset()
        torch.cuda.synchronize()
        arm_snap = triton_jit_guard.arm_guard(strict=True)

        with torch.inference_mode():
            req = engine.Req()

            def _pf(kv_pos: int, t_len: int, *, skip_lm: bool = False, mtp_cap: int | None = None):
                if kv_pos + t_len > ex.max_len:
                    return None
                ex.kv_seq.fill_(kv_pos)
                req.pos = kv_pos
                req.rope_pos = kv_pos
                ex._next_prefill_mtp_cap = mtp_cap
                ex._next_prefill_skip_lm_head = skip_lm
                try:
                    ids = torch.randint(100, 2000, (1, t_len), dtype=torch.long, device=engine.DEVICE)
                    logits, _ = ex.prefill(req, ids)
                    return logits
                finally:
                    ex._next_prefill_mtp_cap = None
                    ex._next_prefill_skip_lm_head = False

            # 1. ViT grids: 1280x720 (% 16 == 0), 456x256 (aligned), and odd (% 16 != 0)
            if w.vit is not None and not getattr(w.vit, "tp_sharded", False):
                patch_dim = int(w.vit.patch_w.shape[1])
                for g_t, g_h, g_w in ((1, 44, 80), (1, 16, 28)):
                    pv = torch.zeros((g_h * g_w, patch_dim), dtype=engine.DTYPE, device=engine.DEVICE)
                    thw = torch.tensor([[g_t, g_h, g_w]], dtype=torch.long)
                    thw._cpu_grid = [[g_t, g_h, g_w]]
                    engine.vit_forward(pv, thw, w.vit)
                pv_u = torch.zeros((14 * 26, patch_dim), dtype=engine.DTYPE, device=engine.DEVICE)
                thw_u = torch.tensor([[1, 14, 26]], dtype=torch.long)
                thw_u._cpu_grid = [[1, 14, 26]]
                engine._vit_forward_eager(pv_u, thw_u, w.vit)

            # 2. Prefill matrix: kv_start == 0, kv_start > 0 aligned/unaligned, M-RoPE vis_override, multi-chunk, short T
            _pf(0, 893, skip_lm=False)
            _pf(0, 896, skip_lm=True)
            _pf(0, 65, skip_lm=True, mtp_cap=0)
            _pf(0, 64, skip_lm=True, mtp_cap=0)
            _pf(64, 320, skip_lm=True, mtp_cap=256)
            _pf(64, 319, skip_lm=True, mtp_cap=255)
            if ex.max_len >= 1024 and w.vit is not None:
                n_vis = 880
                vis_ids = torch.full((1, n_vis + 13), 128, dtype=torch.long, device=engine.DEVICE)
                vis_ids[0, 5] = st.VISION_START_ID
                vis_ids[0, 6 : 6 + n_vis] = st.IMAGE_PAD_ID
                vis_thw = torch.tensor([[1, 44, 80]], dtype=torch.long)
                vis_thw._cpu_grid = [[1, 44, 80]]
                ex.kv_seq.fill_(0)
                req.pos = 0
                req.rope_pos = 0
                ex._next_prefill_vision_embeds = torch.zeros((n_vis, engine.HIDDEN), dtype=engine.DTYPE, device=engine.DEVICE)
                ex._next_prefill_skip_lm_head = True
                ex.prefill(req, vis_ids, grid_thw=vis_thw)

            for kv_pos, t_len in (
                (1024, 896),
                (1024, 893),
                (1027, 896),
                (1027, 893),
                (2048, 897),
                (16384, 893),
                (16384, 896),
                (3104, 19),
                (3140, 2),
            ):
                _pf(kv_pos, t_len, skip_lm=(kv_pos != 1027))
            if ex.max_len >= 6144:
                _pf(1024, engine.PREFILL_CHUNK + 317, skip_lm=True)

            # 3. reasoning_slide + orthogonal evict_turn_span (% 16 == 0 and != 0 offsets/drops/keeps)
            if ex.max_len >= 6144:
                ex._apply_rope_shift(41, 64, 4160)
                ex._apply_rope_shift(41, 67, 4166)
                for off in (64, 67):
                    for drop, keep in ((1024, 4096), (1024, 4099), (913, 4096), (913, 4099), (144, 1500), (35, 900)):
                        tot = off + drop + keep
                        ex.kv_seq.fill_(tot)
                        req.pos = tot
                        req.rope_pos = tot
                        mtp_fill = min(128, ex.mtp_max_len)
                        ex.mtp_seq.fill_(mtp_fill)
                        ex._mtp_seq_cpu = mtp_fill
                        ex.evict_turn_span(req, drop, off, rope_count=41, mtp_count=17, mtp_offset=off % 5)

            # 4. Action + <|thought_start|> / <|thought_end|> transitions + forced acc < 3 rollback
            _pf(0, min(128, ex.max_len - 64), skip_lm=False)
            if ex.action_grammar is not None:
                ex.action_grammar.reset()
            ex.run(req, torch.tensor([[st.ACTION_START_ID]], dtype=torch.long, device=engine.DEVICE), None, max_new_tokens=6)
            if ex._step_kv_rows >= 2:
                ex.truncate_step(req, 1)

            _pf(0, min(128, ex.max_len - 64), skip_lm=False)
            ex.temperature_phase.zero_()
            ex._phase_cpu = False
            if ex.action_grammar is not None:
                ex.action_grammar.reset()
            t_start = torch.tensor([[st.THOUGHT_START_ID]], dtype=torch.long, device=engine.DEVICE)
            d = ex._ensure_mtp_prefill(req, t_start, None)
            emitted, _, d = ex.decode_step_spec4(req, t_start, d)
            bad_draft = torch.tensor([[st.IM_END_ID]], dtype=torch.long, device=engine.DEVICE)
            if ex._phase_cpu and emitted:
                conf = int(emitted[-1].item())
                if conf not in (st.THOUGHT_END_ID, st.IM_END_ID, st.ACTION_END_ID):
                    ex.decode_step_spec4(req, torch.tensor([[conf]], dtype=torch.long, device=engine.DEVICE), bad_draft)
            if ex._phase_cpu:
                ex.decode_step_spec4(req, torch.tensor([[st.THOUGHT_END_ID]], dtype=torch.long, device=engine.DEVICE), bad_draft)
            ex._restore_slot(0)
            ex.reset()
            torch.cuda.synchronize()

        final_snap = triton_jit_guard.snapshot()
        assert final_snap["post_warmup_new_specializations"] == 0, (
            f"Expected 0 post-warmup specializations, got {final_snap}"
        )
        assert final_snap["post_warmup_jit_compiles"] == 0, (
            f"Expected 0 post-warmup compiles, got {final_snap}"
        )
        out = {
            "model_path": model_path,
            "armed_at": {
                "warmup_specializations": arm_snap["warmup_specializations"],
                "warmup_jit_compiles": arm_snap["warmup_jit_compiles"],
                "strict": arm_snap["strict"],
            },
            **final_snap,
        }
        return out
    finally:
        torch.cuda.synchronize()


def _installed(dist: str) -> bool:
    try:
        importlib.metadata.version(dist)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def _triton_dist() -> str | None:
    """Distribution that provides the `triton` module for this torch build.

    ROCm wheels have shipped it as `pytorch-triton-rocm` and, since torch 2.14 /
    ROCm 7.2, as `triton-rocm`; ask torch's own requirements before guessing.
    """
    try:
        requirements = importlib.metadata.requires('torch') or []
    except importlib.metadata.PackageNotFoundError:
        requirements = []
    for requirement in requirements:
        name = re.split(r'[\s;<>=~!\[(]', requirement, maxsplit=1)[0]
        if 'triton' in name.lower() and _installed(name):
            return name
    for name in ('triton-rocm', 'pytorch-triton-rocm', 'triton'):
        if _installed(name):
            return name
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imports-only', action='store_true', help='No GPU required; for image builds')
    parser.add_argument('--smoke', action='store_true', help='Run FP8 GEMM, attention, paged FP8 KV, causal-conv and HIP graph smoke checks on the ROCm GPU')
    parser.add_argument('--verify-warmup', action='store_true', help='Run Engine warmup(), arm strict JIT guard, and assert 0 post-warmup Triton specializations/compiles across a multi-regime stress trajectory')
    parser.add_argument('--model-path', default=None, help='Model directory for --verify-warmup (defaults to MODEL_PATH or cached HF snapshot)')
    args = parser.parse_args()
    if args.imports_only and (args.smoke or args.verify_warmup):
        parser.error('--imports-only cannot be combined with --smoke or --verify-warmup')
    if args.verify_warmup:
        from sash.kernels import triton_jit_guard
        triton_jit_guard.install_hooks()
    config.apply_defaults()
    import torch
    from sash.kernels.attention_backend import (
        ATTENTION_BACKEND,
        flash_attn_func,
        flash_attn_with_kvcache,
    )
    from sash.kernels.causal_conv1d import causal_conv1d_fn
    for name in ('torchvision', 'transformers', 'fla', 'triton', 'fastapi', 'uvicorn'):
        importlib.import_module(name)
    # The third-party symbols the server imports; fail here rather than at model load.
    from transformers import AutoProcessor, AutoTokenizer  # noqa: F401
    from transformers.image_processing_utils_fast import SizeDict  # noqa: F401
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    packages = ['torch', 'torchvision', 'transformers', 'flash-linear-attention']
    triton_dist = _triton_dist()
    if triton_dist is None:
        raise RuntimeError('No Triton package found; the ROCm torch wheel should install triton-rocm.')
    packages.append(triton_dist)
    if ATTENTION_BACKEND == 'fa2':
        packages.append('flash_attn')
    versions = {p: importlib.metadata.version(p) for p in packages}
    result = dict(python=sys.version.split()[0], machine=platform.machine(), packages=versions,
                  torch_hip=getattr(torch.version, 'hip', None),
                  attention_backend=ATTENTION_BACKEND,
                  attention_module=flash_attn_func.__module__, defaults=config.snapshot())
    if result['torch_hip'] is None:
        raise RuntimeError('This server needs a ROCm build of PyTorch (torch.version.hip is None). '
                           'Rerun install.sh.')
    if not args.imports_only:
        if not torch.cuda.is_available():
            raise RuntimeError('No ROCm GPU visible. In WSL2, check the AMD Adrenalin driver and '
                               'rocminfo; --imports-only is build-time validation only.')
        for name in ('sash.kernels.arch_profile', 'sash.kernels.kv_backend', 'sash.kernels.decode_dequant',
                     'sash.kernels.gdn_t4', 'sash.kernels.decode_gemm_bk', 'sash.kernels.fp8_mm',
                     'sash.kernels.spec_sampler_exact_parallel', 'sash.kernels.paged_kv',
                     'sash.kernels.vit_fp8'):
            importlib.import_module(name)
        import triton
        target = triton.runtime.driver.active.get_current_target()
        result['triton_target'] = f'{target.backend}:{target.arch}'
        if target.backend != 'hip':
            raise RuntimeError(f'Triton targets {target.backend!r}, not hip: the NVIDIA triton wheel '
                               f'is shadowing {triton_dist}. Rerun install.sh.')
        from sash.kernels.arch_profile import SUPPORTED_GFX, get_arch_profile
        arch = get_arch_profile()
        props = torch.cuda.get_device_properties(0)
        result.update(gpu=torch.cuda.get_device_name(), gfx=arch.gfx,
                      vram_gib=round(props.total_memory / 2**30, 2))
        result['arch_profile'] = {
            'arch_name': arch.arch_name,
            'cu_count': arch.cu_count,
            'decode_nsplit': arch.decode_nsplit,
            'unified_decode_graph': arch.unified_decode_graph,
            'fused_fp8_decode': arch.fused_fp8_decode,
            'decode_gemv_f16': arch.decode_gemv_f16,
            'vit_fp8_opt': arch.vit_fp8_opt,
        }
        if arch.gfx not in SUPPORTED_GFX:
            result['warning'] = (f'{arch.gfx} is not an RDNA4 target this fork was adapted for '
                                 f'({", ".join(SUPPORTED_GFX)}).')
    if args.smoke:
        from sash.kernels.fp8_mm import fp8_mm_report
        result['fp8_mm'] = fp8_mm_report('cuda')
        with torch.inference_mode():
            for dim in (72, 256):
                q, k, v = [torch.randn(1, 16, 4, dim, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
                actual = flash_attn_func(q, k, v, causal=False)
                reference = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()).transpose(1, 2)
                torch.testing.assert_close(actual.float(), reference, atol=0.01, rtol=0.02)
            q, k, v = [torch.randn(1, 2, 2, 256, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
            kc, vc = [torch.zeros(1, 64, 2, 256, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
            length = torch.tensor([8], device='cuda', dtype=torch.int32)
            output = flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=length, causal=True)
            assert torch.isfinite(output).all()
            assert torch.equal(kc[:, 8:10], k) and torch.equal(vc[:, 8:10], v)
            # Triton FP8 (e4m3fn) KV cache: append + fused split-KV decode attention.
            from sash.kernels import paged_kv as pkv
            kp = pkv.alloc_paged_pool(512, 4, 256, torch.float8_e4m3fn, 'cuda')
            vp = pkv.alloc_paged_pool(512, 4, 256, torch.float8_e4m3fn, 'cuda')
            pos0 = torch.tensor(0, device='cuda', dtype=torch.int32)
            kb = torch.randn(512, 4, 256, device='cuda', dtype=torch.bfloat16)
            vb = torch.randn(512, 4, 256, device='cuda', dtype=torch.bfloat16)
            pkv.paged_append(kp, pos0, kb.to(torch.float8_e4m3fn))
            pkv.paged_append(vp, pos0, vb.to(torch.float8_e4m3fn))
            qd = torch.randn(1, 4, 16, 256, device='cuda', dtype=torch.bfloat16)
            seq = 12
            dec = pkv.fused_decode_attn_fp8_paged(
                qd, kp, vp, torch.tensor([seq], dtype=torch.int32, device='cuda'), 4, 256 ** -0.5)
            assert torch.isfinite(dec).all()
            # kv_seq counts the cached tokens before the T=4 queries, which see seq + 4 keys.
            k_ref = pkv.paged_gather_tokens(kp, 0, seq + 4).to(torch.bfloat16)
            v_ref = pkv.paged_gather_tokens(vp, 0, seq + 4).to(torch.bfloat16)
            dec_ref = flash_attn_func(qd, k_ref, v_ref, causal=True)
            cos = torch.nn.functional.cosine_similarity(
                dec.float().flatten(), dec_ref.float().flatten(), dim=0).item()
            assert cos > 0.99, f'paged FP8 decode attention cosine similarity too low: {cos}'
            result['paged_fp8_decode_cos'] = round(cos, 6)
            x = torch.randn(1, 16, 8, device='cuda', dtype=torch.bfloat16)
            weight = torch.randn(16, 4, device='cuda', dtype=torch.bfloat16)
            assert torch.isfinite(causal_conv1d_fn(x, weight, activation='silu')).all()
            torch.cuda.synchronize()
        # HIP graph capture and replay, as the decode loop uses them.
        static = torch.zeros(1024, device='cuda')
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            static.add_(1)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static.mul_(2).add_(1)
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.all(static == 7), 'HIP graph replay produced a wrong result'
        result['gpu_smoke'] = 'passed'
    if args.verify_warmup:
        result['verify_warmup'] = _run_verify_warmup(_resolve_verify_model_path(args.model_path))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
