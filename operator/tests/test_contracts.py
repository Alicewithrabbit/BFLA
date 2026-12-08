import importlib.util
import unittest


class ImportContract(unittest.TestCase):
    def test_operator_is_an_importable_package(self):
        self.assertIsNotNone(importlib.util.find_spec('bfla'),
                             'operator must be independently importable')


class ConfigContract(unittest.TestCase):
    def setUp(self):
        from bfla import BFLAConfig, HeadLayout, supports
        self.Config, self.Heads, self.supports = BFLAConfig, HeadLayout, supports

    def test_budget_rounding_and_independent_short_threshold(self):
        p = self.Config(k_min=1024)
        self.assertEqual([p.budget(n) for n in (100, 3073, 100000)], [100, 1025, 32768])
        self.assertEqual(p.short_full_threshold, 2048)
        self.assertEqual(p.block_count(3073), 17)

    def test_valid_combined_parameters_are_not_ablation_gated(self):
        p = self.Config(index_dim=64, index_dtype='bf16', k_max=8192,
                        ratio_denominator=5, query_tile_rows=256, pool_block_size=128)
        self.assertEqual(p.budget(100000), 8192)
        h = self.Heads.create(24, 4, 256)
        self.assertTrue(self.supports(h, p, request_lengths=(4096, 5000)).supported)

    def test_new_head_counts_are_judged_by_geometry_not_model_name(self):
        h = self.Heads.create(48, 8, 256)
        self.assertTrue(self.supports(h, request_lengths=(8192,)).supported)

    def test_d256_g8_paged_formats_and_packed_tile_mapping(self):
        from bfla.planning import make_plan
        for tp, rank in ((1, 0), (2, 0), (2, 1)):
            heads = self.Heads.create(16, 2, 256, tp, rank)
            lengths = dict(request_lengths=(35, 16384), kv_lengths=(8193, 32768),
                           prompt_lengths=(16384, 32768))
            for layout in ('ragged', 'paged', 'paged_nvfp4'):
                result = self.supports(heads, kv_layout=layout, **lengths)
                self.assertTrue(result.supported, result.reasons)
            spec = make_plan(heads=heads, native_paged=True, **lengths)
            self.assertEqual([(g.first, g.last) for g in spec.groups if g.request == 0],
                             [(8158, 8173), (8174, 8189), (8190, 8192)])
            self.assertEqual(spec.requests[1].sparse_rows, 16384 - 128)
            self.assertEqual(len(spec.counts), spec.layout['cu_tiles'][-1])
        for heads in (self.Heads.create(8, 2, 512), self.Heads.create(24, 2, 256)):
            self.assertFalse(self.supports(heads, request_lengths=(8192,),
                                           kv_layout='paged_nvfp4').supported)

    def test_unsupported_semantics_return_specific_reasons(self):
        h = self.Heads.create(24, 4, 256)
        r = self.supports(h, request_lengths=(8192,), dtype='float16', causal=False)
        self.assertFalse(r.supported)
        self.assertTrue(any('dtype' in reason for reason in r.reasons))
        self.assertTrue(any('causal' in reason for reason in r.reasons))

    def test_dimension_helper_is_not_a_kernel_support_claim(self):
        h = self.Heads.create(32, 8, 128)
        self.assertFalse(self.supports(h, request_lengths=(4096,)).supported)

    def test_d512_native_guard_and_extend_limits_are_explicit(self):
        h = self.Heads.create(8, 2, 512)
        self.assertTrue(self.supports(h, request_lengths=(8192, 5000)).supported)
        self.assertTrue(self.supports(h, request_lengths=(4096,), kv_lengths=(8192,)).supported)
        self.assertFalse(self.supports(h, request_lengths=(8192,), kv_lengths=(4096,)).supported)
        h2 = self.Heads.create(16, 4, 512)
        self.assertFalse(self.supports(h2, request_lengths=(8192,)).supported)

    def test_tp_replication_mapping(self):
        h = self.Heads.create(8, 2, 512, 4, 3)
        self.assertEqual((h.query_head_ids, h.kv_head_ids), ((6, 7), (1,)))
        self.assertEqual((h.selection_ratio, h.consumer_ratio, h.key_weight), (4, 2, .5))

    def test_million_token_paged_prefill_with_mixed_visible_lengths(self):
        heads = self.Heads.create(24, 2, 256, tp_size=2, tp_rank=0)
        config = self.Config()
        for visible in (524288, 524289, 997952, 1000000):
            with self.subTest(visible=visible):
                result = self.supports(
                    heads, config, request_lengths=(16384, 1024),
                    kv_lengths=(visible, 8192), prompt_lengths=(1000000, 16384),
                    kv_layout='paged')
                self.assertTrue(result.supported, result.reasons)
        self.assertFalse(self.supports(heads, config, request_lengths=(16384,),
                                       kv_lengths=(1000001,), kv_layout='paged').supported)

    def test_unbounded_policy_does_not_bypass_selector_capacity(self):
        h = self.Heads.create(24, 4, 256)
        p = self.Config(k_max=None)
        self.assertTrue(self.supports(h, p, request_lengths=(131072,)).supported)
        self.assertFalse(self.supports(h, p, request_lengths=(524288,)).supported)

    def test_invalid_ratio_or_budget_is_rejected(self):
        for kwargs in (dict(ratio_denominator=0), dict(ratio_numerator=4),
                       dict(k_min=0), dict(k_max=1024), dict(index_dim=32)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.Config(**kwargs)

    def test_mandatory_quota_is_a_joint_capability_constraint(self):
        h = self.Heads.create(24,4,256)
        result = self.supports(h,self.Config(k_min=1,ratio_denominator=1000),request_lengths=(4096,))
        self.assertFalse(result.supported)
        self.assertTrue(any('mandatory' in r for r in result.reasons))


if __name__ == '__main__':
    unittest.main()
