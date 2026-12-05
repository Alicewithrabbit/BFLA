# SPDX-FileCopyrightText: 2026 Chong WU
# SPDX-License-Identifier: Apache-2.0
"""Exercise the local adapter with vLLM's host-side hybrid cache."""
import unittest
from importlib.util import find_spec

from bfla import BFLAConfig
from bfla_vllm.prefix_cache import PrefixPolicy, protect_cache


@unittest.skipUnless(find_spec('vllm'), 'vLLM required')
class HybridPrefixCache(unittest.TestCase):
    def test_decode_pages_are_private_but_prefill_checkpoint_survives(self):
        import torch
        from vllm import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec)
        from vllm.v1.request import Request, RequestStatus

        page = 1568
        init_none_hash(sha256)
        hasher = get_request_block_hasher(page, sha256)
        groups = [
            KVCacheGroupSpec(['ssm'], MambaSpec(block_size=page, shapes=((2,),),
                             dtypes=(torch.float32,), mamba_cache_mode='align')),
            KVCacheGroupSpec(['attn'], FullAttentionSpec(block_size=page, num_kv_heads=1,
                             head_size=256, dtype=torch.bfloat16))]
        tokens = list(range(4 * page + 17))
        generated = list(range(100000, 100000 + page + 100))

        def request(name, ids):
            return Request(name, ids, SamplingParams(max_tokens=2048), None, block_hasher=hasher)

        def replay(guarded):
            cfg = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups,
                                prefix_cache_retention_interval=None)
            km = KVCacheManager(cfg, 32768, page, page, max_in_flight_tokens=16384)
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
