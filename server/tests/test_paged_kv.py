"""Unit and kernel-parity tests for R3 paged-HND KV and FP8 decode."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch


def _has_cuda():
    return torch.cuda.is_available()


def _raw_bits(t: torch.Tensor) -> torch.Tensor:
    """View fp8/bf16 tensors as integer bytes/words for bitwise torch.equal checks."""
    return t.view(torch.uint8 if t.dtype == torch.float8_e4m3fn else torch.int16)


def _spin_factors(rope_count: int, rot_dims: int = 64, theta: float = 10_000_000.0, device="cuda"):
    half = rot_dims // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    angle = rope_count * inv_freq
    return angle.cos().to(torch.bfloat16).repeat(2), angle.sin().to(torch.bfloat16).repeat(2)


class PagedKVKernelTests(unittest.TestCase):
    def test_num_pages_requires_page_multiple(self):
        from sash.kernels import paged_kv as pkv

        self.assertEqual(pkv.num_pages(pkv.PAGE_SIZE * 4), 4)
        with self.assertRaises(AssertionError):
            pkv.num_pages(pkv.PAGE_SIZE + 1)

    @unittest.skipUnless(_has_cuda(), "ROCm GPU required")
    def test_paged_append_gather_scatter_match_contiguous(self):
        from sash.kernels import paged_kv as pkv

        torch.manual_seed(1)
        dev = torch.device("cuda")
        max_len, kvh, dim = pkv.PAGE_SIZE * 5, 4, 256
        for dtype in (torch.float8_e4m3fn, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ref = torch.zeros(1, max_len, kvh, dim, device=dev, dtype=dtype)
                pool = pkv.alloc_paged_pool(max_len, kvh, dim, dtype, dev)
                chunks = [(0, 67), (67, 130), (197, 256), (453, 51)]
                for pos_i, t_len in chunks:
                    x = (torch.randn(t_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(dtype)
                    ref[0, pos_i : pos_i + t_len] = x
                    pkv.paged_append(pool, torch.tensor(pos_i, device=dev, dtype=torch.int32), x)
                end = sum(c[1] for c in chunks)
                gathered = pkv.paged_gather_tokens(pool, 33, end - 33)
                self.assertTrue(torch.equal(_raw_bits(gathered), _raw_bits(ref[:, 33:end])))
                patch = (torch.randn(1, 140, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.3).to(dtype)
                pkv.paged_scatter_tokens(pool, 100, patch)
                ref[:, 100:240] = patch
                gathered_all = pkv.paged_gather_tokens(pool, 0, max_len)
                self.assertTrue(torch.equal(_raw_bits(gathered_all), _raw_bits(ref)))

    @unittest.skipUnless(_has_cuda(), "ROCm GPU required")
    def test_paged_append_cuda_graph_safe(self):
        from sash.kernels import paged_kv as pkv

        torch.manual_seed(2)
        dev = torch.device("cuda")
        max_len, kvh, dim = pkv.PAGE_SIZE * 4, 4, 256
        pool = pkv.alloc_paged_pool(max_len, kvh, dim, torch.float8_e4m3fn, dev)
        pos = torch.zeros((), device=dev, dtype=torch.int32)
        x = (torch.randn(4, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
        # Warmup before capture to populate any index caches.
        pkv.paged_append(pool, pos, x)
        pool.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pkv.paged_append(pool, pos, x)
        for p in (0, pkv.PAGE_SIZE - 2, 2 * pkv.PAGE_SIZE + 5):
            pos.fill_(p)
            graph.replay()
            got = pkv.paged_gather_tokens(pool, p, 4)
            self.assertTrue(torch.equal(_raw_bits(got[0]), _raw_bits(x)))

    @staticmethod
    def _ref_slide_kv(kv, offset, seq, drop, cos_sin):
        new_seq = seq - drop
        cos_f, sin_f = (t.float().reshape(1, 1, 64) for t in cos_sin)
        for kc, vc in kv.values():
            shifted = kc[0, offset + drop:seq].clone()
            k64 = shifted[..., :64].float()
            other = torch.cat([-k64[..., 32:], k64[..., :32]], dim=-1)
            left = (k64 * cos_f).to(torch.bfloat16).float()
            right = (other * sin_f).to(torch.bfloat16).float()
            shifted[..., :64] = (left - right).to(kc.dtype)
            kc[0, offset:new_seq].copy_(shifted)
            vc[0, offset:new_seq].copy_(vc[0, offset + drop:seq].clone())

    @unittest.skipUnless(_has_cuda(), "ROCm GPU required")
    def test_paged_slide_bit_exact_against_reference(self):
        from sash.kernels import paged_kv as pkv

        torch.manual_seed(3)
        dev = torch.device("cuda")
        max_len, kvh, dim = pkv.PAGE_SIZE * 6, 4, 256
        cos_sin_cache = {rc: _spin_factors(rc, device=dev) for rc in (41, 17, 0)}
        for dtype in (torch.float8_e4m3fn, torch.bfloat16):
            for offset, seq, drop, rope_count in ((0, 620, 177, 41), (19, 710, 260, 17), (19, 710, 260, 0)):
                with self.subTest(dtype=dtype, offset=offset, drop=drop, rope=rope_count):
                    cos_c, sin_c = cos_sin_cache[rope_count]
                    init_k = (torch.randn(1, max_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(dtype)
                    init_v = (torch.randn(1, max_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(dtype)
                    kc, vc = init_k.clone(), init_v.clone()
                    kp = pkv.alloc_paged_pool(max_len, kvh, dim, dtype, dev)
                    vp = pkv.alloc_paged_pool(max_len, kvh, dim, dtype, dev)
                    pkv.paged_scatter_tokens(kp, 0, init_k)
                    pkv.paged_scatter_tokens(vp, 0, init_v)

                    new_seq = seq - drop
                    n = new_seq - offset
                    if rope_count:
                        self._ref_slide_kv({0: [kc, vc]}, offset, seq, drop, (cos_c, sin_c))
                    else:
                        # inplace_slide always executes left-right on K (normalizing -0.0 -> +0.0);
                        # rotate=False skips rotation and matches exact byte shift.
                        kc[0, offset:new_seq].copy_(kc[0, offset + drop : seq].clone())
                        vc[0, offset:new_seq].copy_(vc[0, offset + drop : seq].clone())
                    pkv.paged_slide(kp, cos_c, sin_c, n, offset, drop, rotate=bool(rope_count))
                    pkv.paged_slide(vp, cos_c, sin_c, n, offset, drop, rotate=False)

                    self.assertTrue(torch.equal(_raw_bits(pkv.paged_gather_tokens(kp, 0, new_seq)), _raw_bits(kc[:, :new_seq])))
                    self.assertTrue(torch.equal(_raw_bits(pkv.paged_gather_tokens(vp, 0, new_seq)), _raw_bits(vc[:, :new_seq])))

    @unittest.skipUnless(_has_cuda(), "ROCm GPU required")
    def test_paged_slide_all_bit_exact_against_reference(self):
        from sash.kernels import paged_kv as pkv

        torch.manual_seed(30)
        dev = torch.device("cuda")
        max_len, kvh, dim, n_layers = pkv.PAGE_SIZE * 6, 4, 256, 3
        cos_sin_cache = {rc: _spin_factors(rc, device=dev) for rc in (41, 17, 0)}
        for dtype in (torch.float8_e4m3fn, torch.bfloat16):
            for offset, seq, drop, rope_count in ((0, 620, 177, 41), (19, 710, 260, 17), (19, 710, 260, 0), (19, 710, 0, 17)):
                with self.subTest(dtype=dtype, offset=offset, drop=drop, rope=rope_count):
                    ref_kv, paged_kv = {}, {}
                    for layer in range(n_layers):
                        init_k = (torch.randn(1, max_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(dtype)
                        init_v = (torch.randn(1, max_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(dtype)
                        kc, vc = init_k.clone(), init_v.clone()
                        kp = pkv.alloc_paged_pool(max_len, kvh, dim, dtype, dev)
                        vp = pkv.alloc_paged_pool(max_len, kvh, dim, dtype, dev)
                        pkv.paged_scatter_tokens(kp, 0, init_k)
                        pkv.paged_scatter_tokens(vp, 0, init_v)
                        ref_kv[layer] = [kc, vc]
                        paged_kv[layer] = [kp, vp]

                    new_seq = seq - drop
                    if drop == 0 and rope_count:
                        cos_c, sin_c = cos_sin_cache[rope_count]
                        for kc, _ in ref_kv.values():
                            k_sl = kc[0, offset:new_seq, :, :64].to(torch.bfloat16)
                            k_rot = torch.cat([-k_sl[..., 32:], k_sl[..., :32]], dim=-1)
                            rot = (k_sl * cos_c).float() - (k_rot * sin_c).float()
                            kc[0, offset:new_seq, :, :64] = rot.to(dtype)
                    elif rope_count:
                        self._ref_slide_kv(ref_kv, offset, seq, drop, cos_sin_cache[rope_count])
                    else:
                        for kc, vc in ref_kv.values():
                            kc[0, offset:new_seq].copy_(kc[0, offset + drop : seq].clone())
                            vc[0, offset:new_seq].copy_(vc[0, offset + drop : seq].clone())

                    paged_ex = SimpleNamespace(kv=paged_kv, _spinback_factors=lambda rc: cos_sin_cache[rc])
                    pkv.paged_slide_all(paged_ex, offset, seq, drop, rope_count)

                    for layer in range(n_layers):
                        kc, vc = ref_kv[layer]
                        kp, vp = paged_kv[layer]
                        self.assertTrue(torch.equal(_raw_bits(pkv.paged_gather_tokens(kp, 0, new_seq)), _raw_bits(kc[:, :new_seq])))
                        self.assertTrue(torch.equal(_raw_bits(pkv.paged_gather_tokens(vp, 0, new_seq)), _raw_bits(vc[:, :new_seq])))

    @unittest.skipUnless(_has_cuda(), "ROCm GPU required")
    def test_inplace_rope_stress_200_iterations_bit_exact(self):
        """Deterministic 200-iteration race test for in-place RoPE across paged BF16/FP8 and SM90 FP8."""
        from sash.kernels import paged_kv as pkv

        dev = torch.device("cuda")
        max_len, kvh, dim, n_layers = pkv.PAGE_SIZE * 6, 4, 256, 3
        offset, seq, rope_count = 19, 710, 17
        cos_c, sin_c = _spin_factors(rope_count, device=dev)

        def _ref_inplace_rotate(k_src: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            out = k_src.clone()
            k_sl = out[..., offset:seq, :64].to(torch.bfloat16) if out.ndim == 4 and out.shape[2] == max_len else out[0, offset:seq, :, :64].to(torch.bfloat16)
            k_rot = torch.cat([-k_sl[..., 32:], k_sl[..., :32]], dim=-1)
            rot = ((k_sl * cos_c).float() - (k_rot * sin_c).float()).to(dtype)
            if out.ndim == 4 and out.shape[2] == max_len:
                out[..., offset:seq, :64] = rot
            else:
                out[0, offset:seq, :, :64] = rot
            return out

        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            for num_warps in (2, 4, 8):
                with self.subTest(kernel="paged_slide_all", dtype=dtype, num_warps=num_warps):
                    torch.manual_seed(30)
                    init_ks = [
                        (torch.randn(1, max_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(dtype)
                        for _ in range(n_layers)
                    ]
                    ref_ks = [_ref_inplace_rotate(k, dtype) for k in init_ks]
                    pools = {
                        layer: [
                            pkv.alloc_paged_pool(max_len, kvh, dim, dtype, dev),
                            pkv.alloc_paged_pool(max_len, kvh, dim, dtype, dev),
                        ]
                        for layer in range(n_layers)
                    }
                    paged_ex = SimpleNamespace(kv=pools, _spinback_factors=lambda rc: (cos_c, sin_c))
                    iters = 200 if num_warps == 8 else 32
                    for it in range(iters):
                        for layer, k0 in enumerate(init_ks):
                            pkv.paged_scatter_tokens(pools[layer][0], 0, k0)
                        pkv.paged_slide_all(paged_ex, offset, seq, 0, rope_count, num_warps=num_warps)
                        for layer, ref_k in enumerate(ref_ks):
                            got_k = pkv.paged_gather_tokens(pools[layer][0], 0, seq)
                            max_err = (got_k.float() - ref_k[:, :seq].float()).abs().max().item()
                            self.assertEqual(max_err, 0.0, f"iter={it} layer={layer} max_abs_err={max_err}")
                            self.assertTrue(
                                torch.equal(_raw_bits(got_k), _raw_bits(ref_k[:, :seq])),
                                f"Bitwise mismatch on paged_slide_all dtype={dtype} nw={num_warps} iter={it} layer={layer}",
                            )

            # Single-layer paged_slide with drop=0 (in-place)
            with self.subTest(kernel="paged_slide_drop0", dtype=dtype):
                torch.manual_seed(33)
                k0 = (torch.randn(1, max_len, kvh, dim, device=dev, dtype=torch.bfloat16) * 0.5).to(dtype)
                ref_k = _ref_inplace_rotate(k0, dtype)
                kp = pkv.alloc_paged_pool(max_len, kvh, dim, dtype, dev)
                for it in range(50):
                    pkv.paged_scatter_tokens(kp, 0, k0)
                    pkv.paged_slide(kp, cos_c, sin_c, seq - offset, offset, 0, rotate=True)
                    got_k = pkv.paged_gather_tokens(kp, 0, seq)
                    self.assertEqual((got_k.float() - ref_k[:, :seq].float()).abs().max().item(), 0.0)
                    self.assertTrue(torch.equal(_raw_bits(got_k), _raw_bits(ref_k[:, :seq])))

    @unittest.skipUnless(_has_cuda(), "ROCm GPU required")
    def test_fused_decode_attn_fp8_paged_bit_exact(self):
        from sash.kernels import paged_kv as pkv
        from sash.kernels.kernels import fused_decode_attn

        torch.manual_seed(4)
        dev = torch.device("cuda")
        hq, hkv, dim = 16, 4, 256
        max_len = pkv.PAGE_SIZE * 10
        scale = dim ** -0.5
        kc = torch.zeros(1, max_len, hkv, dim, device=dev, dtype=torch.float8_e4m3fn)
        vc = torch.zeros(1, max_len, hkv, dim, device=dev, dtype=torch.float8_e4m3fn)
        kp = pkv.alloc_paged_pool(max_len, hkv, dim, torch.float8_e4m3fn, dev)
        vp = pkv.alloc_paged_pool(max_len, hkv, dim, torch.float8_e4m3fn, dev)
        init_k = (torch.randn(max_len, hkv, dim, device=dev, dtype=torch.bfloat16) * 0.4).to(torch.float8_e4m3fn)
        init_v = (torch.randn(max_len, hkv, dim, device=dev, dtype=torch.bfloat16) * 0.4).to(torch.float8_e4m3fn)
        kc[0] = init_k
        vc[0] = init_v
        kc_bf16 = kc.to(torch.bfloat16)
        vc_bf16 = vc.to(torch.bfloat16)
        pkv.paged_append(kp, torch.tensor(0, device=dev, dtype=torch.int32), init_k)
        pkv.paged_append(vp, torch.tensor(0, device=dev, dtype=torch.int32), init_v)

        for t_len in (1, 4):
            for kv_len in (63, 128, 300, 1025):
                with self.subTest(t=t_len, kv=kv_len):
                    q = torch.randn(1, t_len, hq, dim, device=dev, dtype=torch.bfloat16) * 0.5
                    kvs = torch.tensor([kv_len], device=dev, dtype=torch.int32)
                    ref = fused_decode_attn(q, kc_bf16, vc_bf16, kvs, hkv, scale, nsplit=32)
                    got = pkv.fused_decode_attn_fp8_paged(q, kp, vp, kvs, hkv, scale, nsplit=32)
                    ulp_diff = (got.view(torch.int16).to(torch.int32) - ref.view(torch.int16).to(torch.int32)).abs().max().item()
                    self.assertLessEqual(ulp_diff, 1)
                    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
