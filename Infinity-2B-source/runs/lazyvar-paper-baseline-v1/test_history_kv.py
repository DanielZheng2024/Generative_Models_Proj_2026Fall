"""Run with python -m unittest discover -s runs/lazyvar-paper-baseline-v1 -p test_history_kv.py -v."""

from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from history_kv import HistoryKV, history_center_map, make_plan, packed_attention


class HistoryTests(unittest.TestCase):
    def test_center_mapping(self):
        mapping = history_center_map([(1, 1, 1), (1, 2, 2), (1, 4, 4)], 2)
        self.assertEqual(mapping.tolist(), [[15, 10, 12, 18, 20]])
        keep = torch.zeros(21, dtype=torch.bool)
        keep[torch.tensor([10, 15, 20])] = True
        self.assertEqual(keep[mapping].tolist(), [[True, True, False, False, True]])

    def test_plan_causality_and_cfg_boundaries(self):
        plan = make_plan(torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.bool), [2, 1], 2)
        self.assertEqual(plan["indices"].tolist(), [0, 2, 3, 4, 1, 3, 4, 5])
        self.assertEqual(plan["cu_q"].tolist(), [0, 2, 3, 5, 6])
        self.assertEqual(plan["cu_k"].tolist(), [0, 4, 8, 12, 16])
        self.assertFalse(plan["visible"][0, 5])
        self.assertEqual(plan["stats"]["history_kept_per_scale"], [2, 1])

    def test_empty_history_and_invalid_inputs(self):
        plan = make_plan(torch.zeros(2, 3, dtype=torch.bool), [2, 1], 1)
        self.assertEqual(plan["indices"].tolist(), [3, 4, 3, 4, 5])
        for lengths, batch in (([0, 1], 1), ([2], 1), ([2, 1], 0)):
            with self.assertRaises(ValueError):
                make_plan(torch.zeros(2, 3, dtype=torch.bool), lengths, batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA and flash-attn required")
    def test_flash_oracle_future_and_cfg_isolation(self):
        torch.manual_seed(41)
        lengths, past, scale = [3, 2, 1], 7, 0.125
        q = torch.randn(2, 4, 6, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 4, 13, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        keep = torch.tensor([[1, 0, 0, 1, 0, 0, 0], [0] * 7, [0, 1, 0, 0, 1, 1, 0]],
                            device="cuda", dtype=torch.bool)
        for history in (keep, torch.ones_like(keep)):
            plan = make_plan(history, lengths, 2)
            actual = packed_attention(q, k, v, plan, scale)
            mask = plan["visible"].repeat_interleave(torch.tensor(lengths, device="cuda"), dim=0)
            expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float(),
                                                      attn_mask=mask, scale=scale)
            torch.testing.assert_close(actual.float(), expected, atol=0.025, rtol=0.025)
            changed = v.clone()
            changed[:, :, past + lengths[0]:] += 10
            altered = packed_attention(q, k, changed, plan, scale)
            torch.testing.assert_close(actual[:, :, :3], altered[:, :, :3], atol=0, rtol=0)
            changed = v.clone()
            changed[1] += 10
            altered = packed_attention(q, k, changed, plan, scale)
            torch.testing.assert_close(actual[0], altered[0], atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA and Infinity dependencies required")
    def test_native_layer_cache_and_forward_restoration(self):
        import benchmark  # Establish the same archived Infinity import paths as the runner.
        from infinity.models.basic import SelfAttention
        from paper_group import causal_mask

        torch.manual_seed(17)
        layer = SelfAttention(embed_dim=128, num_heads=2, customized_flash_attn=False,
                              cos_attn=True).cuda().eval()
        schedule = [(1, 1, 1)] * 9 + [(1, 2, 2)] * 4
        counts = [2, 1, 1, 1]
        group = SimpleNamespace(adaptive_threshold=None, first_scale=9, strategy="paper",
                                schedule=schedule, counts=counts, prefix=9,
                                mask=causal_mask(9, counts, "cuda"),
                                selected=[torch.arange(n, device="cuda") for n in counts])
        model = SimpleNamespace(unregistered_blocks=[SimpleNamespace(sa=layer)],
                                pos_start=torch.zeros(1, device="cuda"))
        extension = HistoryKV(model, group)
        prefix = torch.randn(2, 9, 128, device="cuda")
        current = torch.randn(2, sum(counts), 128, device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            layer.kv_caching(True)
            early = layer(prefix, None)
            reference = layer(current, group.mask)
            full_k, full_v = layer.cached_k.clone(), layer.cached_v.clone()
            for mode in ("packed_full", "masked_history"):
                layer.kv_caching(True)
                extension.mode = mode
                with extension:
                    torch.testing.assert_close(layer(prefix, None), early, atol=0, rtol=0)
                    actual = layer(current, group.mask)
                    torch.testing.assert_close(layer.cached_k, full_k, atol=0, rtol=0)
                    torch.testing.assert_close(layer.cached_v, full_v, atol=0, rtol=0)
                self.assertNotIn("forward", layer.__dict__)
                self.assertIsNone(layer.cached_k)
                if mode == "packed_full":
                    torch.testing.assert_close(actual, reference, atol=0.025, rtol=0.025)
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with extension:
                    raise RuntimeError("test failure")
            self.assertNotIn("forward", layer.__dict__)
            layer.kv_caching(False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
