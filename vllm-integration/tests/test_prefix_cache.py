# SPDX-FileCopyrightText: 2026 Chong WU
# SPDX-License-Identifier: Apache-2.0
import unittest
from math import lcm
from types import SimpleNamespace as NS

from bfla import BFLAConfig
from bfla_vllm.prefix_cache import PrefixPolicy, _guard_recomputed_batches, protect_cache


class Request:
    def __init__(self, n, total=None):
        self.num_prompt_tokens = n
        self.num_tokens = total or n
        self.block_hashes = [i.to_bytes(32, 'big') for i in range(self.num_tokens // 16)]
        self.num_preemptions = 0
        self.resumable = False
        self.mm_features = []
        self.prompt_embeds = None
        self.skip_reading_prefix_cache = False


class Cache:
    def __init__(self):
        self.resident = {}
        self.probes = []
        self.coordinator = NS(cache_blocks=self.store, find_longest_cache_hit=self.find)
        self.empty_kv_cache_blocks = ([],)
        self.enable_kv_cache_events = False

    def store(self, req, n):
        for end in range(16, n + 1, 16):
            self.resident[req.block_hashes[end // 16 - 1]] = end

    def find(self, hashes, maximum):
        self.probes.append(maximum)
        for end in range(maximum // 16 * 16, 0, -16):
            key = hashes[end // 16 - 1]
            if key in self.resident:
                return ([self.resident[key]],), end, 0
        return ([],), 0, 0

    def prefix_cache_lookup_enabled(self, req):
        return not req.skip_reading_prefix_cache

    def create_kv_cache_blocks(self, blocks):
        return blocks


class PrefixCacheTest(unittest.TestCase):
    def setUp(self):
        self.policy = PrefixPolicy(BFLAConfig(), 12, True)
        self.cache = Cache()
        protect_cache(self.cache, self.policy, 16)

    def test_writer_tail_and_decode_are_private_even_for_long_reader(self):
        w = Request(9410, 10240)
        orig = w.block_hashes.copy()
        self.cache.coordinator.cache_blocks(w, w.num_tokens)
        r = Request(20000)
        hit = self.cache.get_computed_blocks(r)[1]
        self.assertEqual(hit, self.policy.limit(w))
        self.assertGreater(hit, 8000)
        self.assertLess(hit, w.num_prompt_tokens)
        self.assertEqual(w.block_hashes, orig)
        for key in orig[hit // 16:]:
            self.assertNotIn(key, self.cache.resident)

    def test_reader_tail_clamps_a_longer_donor(self):
        w = Request(20000)
        self.cache.coordinator.cache_blocks(w, w.num_tokens)
        r = Request(9410)
        self.assertEqual(self.cache.get_computed_blocks(r)[1], self.policy.limit(r))

    def test_probe_again_at_aligned_resident_checkpoint(self):
        w = Request(20000)
        self.cache.coordinator.cache_blocks(w, 3104)
        self.cache.resident = {k:v for k,v in self.cache.resident.items() if v in (3088, 2944)}
        self.assertEqual(self.cache.get_computed_blocks(Request(8000)), (([2944],), 2944, 0))
        self.assertEqual(self.cache.probes[-1], 3072)

    def test_private_publication_after_recompute(self):
        w = Request(9410, 10240)
        self.cache.coordinator.cache_blocks(w, 4096)
        self.cache.resident.clear()
        w.num_preemptions += 1
        self.cache.coordinator.cache_blocks(w, 4096)
        self.assertEqual(self.cache.get_computed_blocks(Request(22000))[1], 0)

    def test_short_prompt_and_unaligned_scheduling(self):
        p = PrefixPolicy(BFLAConfig(), 6, False)
        self.assertEqual(p.limit(Request(1024)), 1024)
        self.assertEqual(p.limit(Request(32000)), 1984)
        r = Request(4000)
        r.skip_reading_prefix_cache = True
        self.assertEqual(self.cache.get_computed_blocks(r)[1], 0)
        self.assertFalse(self.cache.probes)

    def test_unexpected_chunk_cut_quarantines_its_descendants(self):
        w = Request(24000)
        self.cache.coordinator.cache_blocks(w, 4107)
        self.cache.coordinator.cache_blocks(w, 19000)
        self.assertEqual(self.cache.get_computed_blocks(Request(20000))[1], 4096)

    def test_resumed_prefix_leaves_prefill_rows(self):
        self.cache.coordinator.cache_blocks(Request(2000), 2000)
        self.assertEqual(self.cache.get_computed_blocks(Request(1569))[1], 1536)

    def test_replaced_requests_and_private_decode_do_not_alias(self):
        w = Request(9410, 10240)
        self.cache.coordinator.cache_blocks(w, 10000)
        w.block_hashes.append(b'decode')
        self.cache.coordinator.cache_blocks(w, 10240)
        for key in w.block_hashes[self.policy.limit(w) // 16:]:
            self.assertNotIn(key, self.cache.resident)
        for attr, value in [('resumable', True), ('mm_features', ['image']),
                            ('prompt_embeds', object())]:
            r = Request(9410)
            setattr(r, attr, value)
            self.assertEqual(self.cache.get_computed_blocks(r)[1], 0)

    def test_unknown_joint_checkpoint_is_a_miss(self):
        self.cache.coordinator.cache_blocks(Request(20000), 3088)
        # Only the endpoint inside a query-selection group is still resident.
        self.cache.resident = {k:v for k,v in self.cache.resident.items() if v == 3088}
        self.assertEqual(self.cache.get_computed_blocks(Request(8000))[1], 0)


class BatchReplayTest(unittest.TestCase):
    def setUp(self):
        self.km = Cache()
        policy = PrefixPolicy(BFLAConfig(), 12, True)
        protect_cache(self.km, policy, 16)
        self.replay = self.request('replay', 3100, 3136)
        self.donor = self.request('donor', 20000, 20000)
        self.sched = NS(kv_cache_manager=self.km, max_num_scheduled_tokens=16384,
                        requests={r.request_id: r for r in (self.replay, self.donor)},
                        _preempt_request=lambda req: setattr(req, 'num_computed_tokens', 0),
                        schedule=self.schedule, _update_after_schedule=self.advance)
        _guard_recomputed_batches(self.sched, policy)

    @staticmethod
    def request(key, n, total):
        r = Request(n, total)
        r.request_id = key
        r.num_computed_tokens = 0
        r.num_stale_output_tokens = 0
        return r

    def schedule(self, counts, after_allocation=None, deferred=()):
        for key, n in counts.items():
            r = self.sched.requests[key]
            if key not in deferred:
                self.km.coordinator.cache_blocks(r, r.num_computed_tokens + n)
        if after_allocation:
            after_allocation()
        self.sched._update_after_schedule(NS(num_scheduled_tokens=counts))

    def advance(self, step):
        for key, n in step.num_scheduled_tokens.items():
            self.sched.requests[key].num_computed_tokens += n

    def hit(self):
        return self.km.get_computed_blocks(Request(22000))[1]

    def test_replay_quarantines_only_the_new_suffix_and_its_descendants(self):
        self.sched.schedule({'donor': 3136})
        self.assertEqual(self.hit(), 3136)
        self.replay.num_preemptions = 1
        self.sched._preempt_request(self.replay)
        self.sched.schedule({'donor': 3136, 'replay': 3136},
                            lambda: self.assertEqual(self.hit(), 0))
        self.assertEqual(self.hit(), 3136)
        self.sched.schedule({'donor': 6272})
        self.assertEqual(self.hit(), 3136)
        other = self.request('other', 22000, 22000)
        self.sched.requests['other'] = other
        self.sched.schedule({'other': 12544})
        self.assertEqual(self.hit(), 12544)

    def test_without_a_replay_row_pending_allocations_remain_shareable(self):
        self.replay.num_preemptions = 1
        self.sched._preempt_request(self.replay)
        self.sched.schedule({'donor': 6272, 'replay': 1568})
        self.assertEqual(self.hit(), 6272)
        self.assertFalse(hasattr(self.donor, '_bfla_first_split'))

    def test_early_chunks_of_long_recovery_keep_ordinary_cache_hits(self):
        self.sched.max_num_scheduled_tokens = 1568
        self.sched._preempt_request(self.replay)
        self.sched.schedule({'donor': 1568}, lambda: self.assertEqual(self.hit(), 1568))

    def test_async_publication_after_the_step_keeps_the_same_boundary(self):
        self.sched._preempt_request(self.replay)
        self.replay.num_preemptions = 1
        self.sched.schedule({'donor': 6272, 'replay': 3136}, deferred={'donor'})
        self.km.coordinator.cache_blocks(self.donor, 6272)
        self.assertEqual(self.hit(), 0)

    def test_schedule_failure_restores_hooks_and_discards_uncommitted_writes(self):
        self.sched._preempt_request(self.replay)
        def abort():
            raise RuntimeError('allocation interrupted')
        with self.assertRaisesRegex(RuntimeError, 'allocation interrupted'):
            self.sched.schedule({'donor': 6272}, abort)
        self.assertEqual(self.hit(), 0)
        self.sched.requests.pop('replay')
        self.sched.schedule({'donor': 6272})
        self.assertEqual(self.hit(), 6272)


class SchedulingPolicyTest(unittest.TestCase):
    def scheduler(self, ratio, page, slots, *, hybrid=True):
        return NS(vllm_config=NS(model_config=NS(hf_text_config=NS(
                      num_attention_heads=ratio*2, num_key_value_heads=2))),
                  scheduler_config=NS(max_num_batched_tokens=16384, max_num_seqs=slots,
                                      long_prefill_token_threshold=0, enable_chunked_prefill=True),
                  parallel_config=NS(use_ubatching=False), max_num_scheduled_tokens=16384,
                  pcp_world_size=1, dcp_world_size=1,
                  block_size=page, need_mamba_block_aligned_split=hybrid,
                  num_spec_tokens=0, num_prefill_lookahead=0, prefix_replay_tokens=0,
                  is_encoder_decoder=False, mamba_partial_cache_hit=False)

    def test_common_serving_geometries(self):
        from bfla_vllm.prefix_cache import _policy_for_scheduler
        for ratio,page,slots,hybrid,aligned in [(12,1568,4,True,True),
                (6,784,1,True,True),(6,784,32,True,True),(6,832,32,True,True),
                (4,16,1,False,True),(4,16,4,False,False)]:
            with self.subTest(ratio=ratio,page=page,slots=slots):
                s = self.scheduler(ratio, page, slots, hybrid=hybrid)
                p = _policy_for_scheduler(s, BFLAConfig())
                self.assertEqual(p.aligned_chunks, aligned)
                self.assertEqual(p.checkpoint_stride, lcm(p.period, page if hybrid else 1))
                self.assertEqual(p.limit(Request(32000)) % p.period, 0)
                self.assertGreater(p.limit(Request(32000)), 0)
                if aligned:
                    self.assertGreater(p.limit(Request(32000)), 30000)
                else:
                    self.assertLess(p.limit(Request(32000)), 2048)

    def test_hybrid_chunk_budget_must_fit_a_common_boundary(self):
        from bfla_vllm.prefix_cache import _policy_for_scheduler
        s = self.scheduler(6, 784, 32)
        for budget, threshold, aligned in [(3135, 0, False), (3136, 0, True),
                                            (16384, 3135, False), (16384, 3136, True)]:
            with self.subTest(budget=budget, threshold=threshold):
                s.max_num_scheduled_tokens = budget
                s.scheduler_config.long_prefill_token_threshold = threshold
                policy = _policy_for_scheduler(s, BFLAConfig())
                self.assertEqual(policy.aligned_chunks, aligned)

    def test_hybrid_checkpoints_use_the_page_and_tile_period(self):
        from bfla_vllm.prefix_cache import _policy_for_scheduler, _align_hybrid_checkpoints
        s = self.scheduler(6, 784, 32)
        s.kv_cache_manager = Cache()
        co = s.kv_cache_manager.coordinator
        co.get_replay_boundaries = lambda req: (req.num_prompt_tokens - 1,)
        s._mamba_block_aligned_split = lambda req, n, local=0, external=0: n
        p = _policy_for_scheduler(s, BFLAConfig())
        _align_hybrid_checkpoints(s, p)
        req = Request(50096)
        req.num_computed_tokens = 0
        step = s._mamba_block_aligned_split
        self.assertEqual(co.get_replay_boundaries(req), (50095, 47040))
        self.assertEqual(step(req, 19 * 784), 16 * 784)
        self.assertEqual(step(req, 7 * 784, 16 * 784), 4 * 784)
        self.assertEqual(step(req, 3 * 784), 0)
        self.assertEqual(step(req, 4 * 784), 4 * 784)
        self.assertEqual(step(req, 0), 0)
        self.assertEqual(step(req, 3 * 784, 47040), 3 * 784)
        req.num_computed_tokens = 50096
        self.assertEqual(step(req, 1), 1)
        req.num_computed_tokens = 0
        req.num_preemptions = 1
        self.assertEqual(step(req, 19 * 784), 19 * 784)
        self.assertEqual(co.get_replay_boundaries(req), (50095,))

    def test_no_cross_request_lookup_for_speculative_or_microbatched_steps(self):
        from bfla_vllm.prefix_cache import _policy_for_scheduler
        s = self.scheduler(12, 1568, 4)
        for owner, name in [(s,'num_spec_tokens'),(s,'mamba_partial_cache_hit'),
                            (s.parallel_config,'use_ubatching')]:
            setattr(owner, name, True)
            self.assertIsNone(_policy_for_scheduler(s, BFLAConfig()))
            setattr(owner, name, False)

    def test_nonlocal_and_disabled_caches_keep_their_native_hooks(self):
        from bfla_vllm.prefix_cache import install_scheduler
        class Scheduler:
            def __init__(self, enabled, connector):
                self.kv_cache_manager = NS(enable_caching=enabled)
                self.connector = connector
        install_scheduler(Scheduler)
        installed = Scheduler.__init__
        install_scheduler(Scheduler)
        self.assertIs(Scheduler.__init__, installed)
        for enabled, connector in [(False, None), (True, object())]:
            manager = Scheduler(enabled, connector).kv_cache_manager
            self.assertFalse(hasattr(manager, 'get_computed_blocks'))
