"""CPU/mock unit tests for the ROCm ArchProfile & KVCacheBackend dispatch."""
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sash.kernels import arch_profile as ap
from sash.kernels.kv_backend import ContigBF16Backend, PagedFP8Backend, make_kv_backend


class ArchProfileTests(unittest.TestCase):
    def test_rdna4_defaults(self):
        for gfx in ("gfx1201", "gfx1200"):
            with self.subTest(gfx=gfx):
                prof = ap.resolve_arch_profile(gfx, cu_count=64, env={})
                self.assertEqual(prof.arch_name, "rdna4")
                self.assertTrue(prof.is_rdna4)
                self.assertEqual(prof.gfx, gfx)
                self.assertEqual(prof.cu_count, 64)
                self.assertFalse(prof.use_fast_accum)
                self.assertEqual(prof.decode_nsplit, 32)
                self.assertEqual(prof.gdn_bv, 16)
                self.assertEqual(prof.draft_block_h, 128)
                self.assertTrue(prof.draft_use_fp16)
                self.assertFalse(prof.unified_decode_graph)
                self.assertFalse(prof.fused_fp8_decode)
                self.assertFalse(prof.decode_gemv_f16)
                self.assertFalse(prof.vit_fp8_opt)

    def test_other_gfx_is_generic(self):
        for gfx in ("gfx1100", "gfx942", "", None):
            with self.subTest(gfx=gfx):
                prof = ap.resolve_arch_profile(gfx, env={})
                self.assertEqual(prof.arch_name, "generic")
                self.assertFalse(prof.is_rdna4)

    def test_experimental_switches_follow_environment(self):
        env = {
            "UNIFIED_DECODE_GRAPH": "1",
            "FUSED_FP8_DECODE": "1",
            "DECODE_GEMV_F16": "1",
            "VIT_FP8_OPT": "1",
            "FUSED_DECODE_NSPLIT": "40",
        }
        prof = ap.resolve_arch_profile("gfx1201", cu_count=64, env=env)
        self.assertTrue(prof.unified_decode_graph)
        self.assertTrue(prof.fused_fp8_decode)
        self.assertTrue(prof.decode_gemv_f16)
        self.assertTrue(prof.vit_fp8_opt)
        self.assertEqual(prof.decode_nsplit, 40)
        self.assertFalse(prof.use_fast_accum)

    def test_kv_backends(self):
        prof = ap.resolve_arch_profile("gfx1201", cu_count=64, env={})
        fp8 = make_kv_backend(prof, q_heads=16, kv_heads=4, head_dim=256, dtype=torch.bfloat16)
        self.assertIsInstance(fp8, PagedFP8Backend)
        self.assertEqual(fp8.kind, "paged_fp8")
        self.assertEqual(fp8.nsplit, 32)
        bf16 = make_kv_backend(prof, 16, 4, 256, torch.bfloat16, kv_cache_dtype="bf16")
        self.assertIsInstance(bf16, ContigBF16Backend)
        with self.assertRaises(ValueError):
            make_kv_backend(prof, 16, 4, 256, torch.bfloat16, kv_cache_dtype="fp16")

    def test_frozen_profile_and_mocked_get_arch_profile(self):
        prof = ap.resolve_arch_profile("gfx1201", env={})
        with self.assertRaises(FrozenInstanceError):
            prof.use_fast_accum = True  # type: ignore[misc]

        with (
            patch.object(ap, "get_gfx_arch_cached", return_value="gfx1201"),
            patch.object(ap, "get_cu_count_cached", return_value=64),
            patch.dict("os.environ", {"VIT_FP8_OPT": "1"}, clear=False),
        ):
            live = ap.get_arch_profile("cuda:0")
            self.assertEqual(live.arch_name, "rdna4")
            self.assertEqual(live.cu_count, 64)
            self.assertTrue(live.vit_fp8_opt)

    def test_gcn_arch_name_feature_suffix_is_dropped(self):
        class Props:
            gcnArchName = "gfx1201:sramecc-:xnack-"
            multi_processor_count = 64

        ap._GFX_CACHE.clear()
        with (
            patch.object(ap, "_resolve_device_index", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=Props()),
        ):
            self.assertEqual(ap.get_gfx_arch_cached(), "gfx1201")
        ap._GFX_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
