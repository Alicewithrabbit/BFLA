# SPDX-FileCopyrightText: 2026 Chong WU
# SPDX-License-Identifier: Apache-2.0
"""Exercise the local adapter with vLLM's host-side hybrid cache."""
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from bfla import BFLAConfig
from bfla_vllm.prefix_cache import PrefixPolicy, _align_hybrid_checkpoints, protect_cache


@unittest.skipUnless(find_spec('vllm'), 'vLLM required')
class HybridPrefixCache(unittest.TestCase):
    def cache(self, page, retention):
        import torch
        from vllm import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec)
        from vllm.v1.request import Request

        init_none_hash(sha256)
        hasher = get_request_block_hasher(page, sha256)
        groups = [
            KVCacheGroupSpec(['ssm'], MambaSpec(block_size=page, shapes=((2,),),
                             dtypes=(torch.float32,), mamba_cache_mode='align')),
            KVCacheGroupSpec(['attn'], FullAttentionSpec(block_size=page, num_kv_heads=1,
                             head_size=256, dtype=torch.bfloat16))]

        def request(name, ids):
            return Request(name, ids, SamplingParams(max_tokens=2048), None, block_hasher=hasher)

        cfg = KVCacheConfig(num_blocks=512, kv_cache_tensors=[], kv_cache_groups=groups,
                            prefix_cache_retention_interval=retention)
        return KVCacheManager(cfg, 131072, page, page, max_in_flight_tokens=16384), request

    def test_sparse_retention_keeps_the_last_complete_selection_group(self):
        for page, ratio, prompt, reader, checkpoint in [
                (784, 6, 50096, 50096, 47040),
                (784, 6, 98304, 98304, 97216),
                (832, 6, 98304, 98304, 97344),
                (1568, 12, 23537, 28760, 21952),
                (1568, 12, 24576, 26000, 23520)]:
            with self.subTest(page=page, prompt=prompt):
                self.check_prompt_reuse(page, ratio, prompt, reader, checkpoint)

    def check_prompt_reuse(self, page, ratio, prompt, reader, checkpoint):
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.request import RequestStatus

        km, request = self.cache(page, retention=0)
        policy = PrefixPolicy(BFLAConfig(), ratio, True, page)
        protect_cache(km, policy, page)
        sched = SimpleNamespace(
            kv_cache_manager=km, cache_config=SimpleNamespace(block_size=page),
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
            hash_block_size=page, max_num_scheduled_tokens=16384,
            mamba_has_prefill_checkpoint_blocks=False, mamba_partial_cache_hit=False,
            mamba_shared_prefix_checkpoint=False, use_eagle_block_drop=False)
        sched._mamba_block_aligned_split = Scheduler._mamba_block_aligned_split.__get__(sched)
        _align_hybrid_checkpoints(sched, policy)
        tokens = list(range(prompt))
        donor = request('writer', tokens.copy())
        donor.status = RequestStatus.RUNNING
        ends = []
        while donor.num_computed_tokens < len(tokens):
            budget = min(16384, len(tokens) - donor.num_computed_tokens)
            n = sched._mamba_block_aligned_split(donor, budget)
            self.assertGreater(n, 0)
            km.new_step_starts()
            self.assertIsNotNone(km.allocate_slots(donor, n))
            donor.num_computed_tokens += n
            ends.append(donor.num_computed_tokens)
        stops = sorted({checkpoint, prompt // page * page, prompt})
        self.assertEqual(ends[-len(stops):], stops)
        self.assertTrue(all(end % policy.checkpoint_stride == 0
                            for end in ends if end <= checkpoint))
        km.free(donor)
        km.new_step_starts()
        ids = tokens[:-12] + [7] * 12 if reader == prompt else list(range(reader))
        blocks, hit, _ = km.get_computed_blocks(request('reader', ids))
        self.assertEqual(hit, checkpoint)
        for group in blocks.blocks:
            self.assertFalse(group[hit // page - 1].is_null)
        for ids in (tokens[:checkpoint - 1] + [9] * 1000, tokens[:checkpoint + 1]):
            self.assertEqual(km.get_computed_blocks(request('short', ids))[1], 0)

    def test_decode_pages_are_private_but_prefill_checkpoint_survives(self):
        from vllm.v1.request import RequestStatus

        page = 1568
        tokens = list(range(4 * page + 17))
        generated = list(range(100000, 100000 + page + 100))

        def replay(guarded):
            km, request = self.cache(page, retention=None)
            if guarded:
                protect_cache(km, PrefixPolicy(BFLAConfig(), 12, True), page)
            donor = request('writer', tokens.copy())
            donor.status = RequestStatus.RUNNING

            def advance(count):
                km.new_step_starts()
                self.assertIsNotNone(km.allocate_slots(donor, count))
                donor.num_computed_tokens += count

            for n in (3 * page, page, 17):
                advance(n)
            for token in generated:
                donor.append_output_token_ids(token)
                advance(1)
            km.free(donor)
            blocks, hit, _ = km.get_computed_blocks(request('reader', tokens + generated + [5, 6]))
            self.assertFalse(blocks.blocks[0][hit // page - 1].is_null)
            return hit

        self.assertEqual(replay(False), 5 * page)
        self.assertEqual(replay(True), 3 * page)
