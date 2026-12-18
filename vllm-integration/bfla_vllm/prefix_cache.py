# SPDX-FileCopyrightText: 2026 Chong WU
# SPDX-License-Identifier: Apache-2.0
"""Local APC boundaries for BFLA prefill and native decoding."""
from dataclasses import dataclass
from functools import wraps
from hashlib import blake2b
from math import gcd, lcm

from bfla import BFLAConfig
from bfla.planning import tail_boundary


@dataclass(frozen=True)
class PrefixPolicy:
    config: BFLAConfig
    ratio: int
    aligned_chunks: bool
    hybrid_page: int = 1

    @property
    def period(self):
        rows = self.config.query_tile_rows
        return rows // gcd(rows, self.ratio)

    @property
    def checkpoint_stride(self):
        return lcm(self.period, self.hybrid_page)

    def limit(self, request):
        if (request.num_preemptions or request.resumable or request.mm_features
                or request.prompt_embeds is not None):
            return 0
        prompt = request.num_prompt_tokens
        if not self.aligned_chunks:
            # Even a tile straddling this prefix cannot exhaust its exact quota.
            span = (self.config.query_tile_rows + self.ratio - 2) // self.ratio + 1
            end = min(prompt, max(0, self.config.k_min - span + 1))
        elif prompt <= self.config.short_full_threshold:
            end = min(prompt, self.config.k_min)
        else:
            end = tail_boundary(prompt, self.ratio, self.config)
        end = min(end, getattr(request, '_bfla_first_split', end))
        alignment = self.checkpoint_stride if self.aligned_chunks else self.period
        return end - end % alignment


def _policy_for_scheduler(scheduler, config):
    text = scheduler.vllm_config.model_config.hf_text_config
    heads = getattr(text, 'num_attention_heads', 0)
    kv = getattr(text, 'num_key_value_heads', 0)
    if getattr(text, 'attention_k_eq_v', False):
        kv = getattr(text, 'num_global_key_value_heads', kv)
    ratio = heads // kv if heads and kv and heads % kv == 0 else 0
    period = config.query_tile_rows // gcd(config.query_tile_rows, ratio or 1)
    sched = scheduler.scheduler_config
    budget = min(scheduler.max_num_scheduled_tokens, sched.max_num_batched_tokens)
    page = scheduler.block_size if scheduler.need_mamba_block_aligned_split else 1
    step = budget // page * page
    threshold = sched.long_prefill_token_threshold
    stride = lcm(page, period)
    aligned = (scheduler.need_mamba_block_aligned_split and budget >= stride
               and (not threshold or threshold >= stride))
    if sched.max_num_seqs == 1 and not threshold and step and step % period == 0:
        aligned = True
    if not sched.enable_chunked_prefill and not threshold and page == 1:
        aligned = True
    compatible = (ratio > 0 and not scheduler.num_spec_tokens
                  and not scheduler.parallel_config.use_ubatching
                  and scheduler.pcp_world_size == scheduler.dcp_world_size == 1
                  and not scheduler.prefix_replay_tokens and not scheduler.mamba_partial_cache_hit
                  and not scheduler.num_prefill_lookahead and not scheduler.is_encoder_decoder)
    if not compatible:
        return None
    return PrefixPolicy(config, ratio, aligned and config.short_full_threshold <= config.k_min,
                        page)


def _align_hybrid_checkpoints(scheduler, policy):
    """Retain the last complete page and selection group before the protected tail."""
    split = scheduler._mamba_block_aligned_split
    coordinator = scheduler.kv_cache_manager.coordinator
    boundaries = coordinator.get_replay_boundaries
    stride = policy.checkpoint_stride

    @wraps(split)
    def aligned_split(request, num_new_tokens, num_new_local_computed_tokens=0,
                      num_external_computed_tokens=0):
        count = split(request, num_new_tokens, num_new_local_computed_tokens,
                      num_external_computed_tokens)
        start = (request.num_computed_tokens + num_new_local_computed_tokens
                 + num_external_computed_tokens)
        if not count or start >= request.num_prompt_tokens or start % stride:
            return count
        checkpoint = policy.limit(request)
        if start >= checkpoint:
            return count
        # Native page splits already preserve selection groups in this case.
        # The last native checkpoint can still fall inside the protected tail.
        if stride == policy.hybrid_page:
            return min(count, checkpoint - start)
        # As with a partial native page, defer a short residual grant. A
        # full scheduling step can fit at least one stride by construction.
        if num_new_tokens < stride:
            return 0
        if count < stride:
            return count  # Mandatory earlier stop imposed by vLLM.
        return min(count - count % stride, checkpoint - start)

    @wraps(boundaries)
    def replay_boundaries(request):
        native = boundaries(request)
        checkpoint = policy.limit(request)
        # Sparse state retention otherwise discards the earlier chunk end.
        return (*native, checkpoint) if checkpoint and checkpoint not in native else native

    scheduler._mamba_block_aligned_split = aligned_split
    coordinator.get_replay_boundaries = replay_boundaries


class _Publication:
    """Use a separate hash domain for private pages, including partial checkpoints."""
    def __init__(self, request, hashes):
        self._request = request
        self.block_hashes = hashes

    def __getattr__(self, name):
        return getattr(self._request, name)


def protect_cache(manager, policy, hash_size):
    publish = manager.coordinator.cache_blocks
    find = manager.coordinator.find_longest_cache_hit

    def limit(request):
        if policy is None:
            return 0
        return policy.limit(request)

    def cache_blocks(request, num_computed_tokens):
        end = limit(request)
        if 0 < num_computed_tokens < end and num_computed_tokens % policy.period:
            # A partial selection group changes the next chunk's group origin.
            # Rows in that group and all descendants stay private.
            end = num_computed_tokens - num_computed_tokens % policy.period
            request._bfla_first_split = end
        public = end // hash_size
        raw = request.block_hashes
        if len(raw) <= public:
            return publish(request, num_computed_tokens)
        state = getattr(request, '_bfla_publication_hashes', None)
        if state is None or state[0] != public or len(state[1]) > len(raw):
            keys = raw[:public]
            request._bfla_publication_hashes = (public, keys)
        else:
            keys = state[1]
        keys.extend(blake2b(key, digest_size=32, person=b'BFLA-private').digest()
                    for key in raw[len(keys):])
        return publish(_Publication(request, keys), num_computed_tokens)

    def get_computed_blocks(request):
        if manager.prefix_cache_lookup_enabled(request):
            # A one-token remainder takes the native QSA decode route.
            cap = min(limit(request), request.num_tokens - 2)
            while cap > 0:
                cap -= cap % policy.period
                if not cap:
                    break
                blocks, hit, uncached = find(request.block_hashes, cap)
                if hit % policy.period:
                    # A hybrid checkpoint at the rounded length may be absent.
                    cap = hit
                    continue
                if hit and manager.enable_kv_cache_events and getattr(
                        request, 'kv_cache_report_mode', 'incremental') == 'full':
                    manager.coordinator.emit_cached_block_events(request, blocks)
                junction = min(cap, hit + uncached) if uncached else 0
                junction -= junction % policy.checkpoint_stride
                return manager.create_kv_cache_blocks(blocks), hit, junction if junction > hit else 0
        return manager.empty_kv_cache_blocks, 0, 0

    manager.coordinator.cache_blocks = cache_blocks
    manager.get_computed_blocks = get_computed_blocks


def _guard_recomputed_batches(scheduler, policy):
    manager = scheduler.kv_cache_manager
    schedule = scheduler.schedule
    preempt = scheduler._preempt_request
    recovering = set()

    @wraps(preempt)
    def preempt_request(request, *args, **kwargs):
        result = preempt(request, *args, **kwargs)
        if request.num_tokens > request.num_prompt_tokens or request.num_stale_output_tokens:
            recovering.add(request.request_id)
        return result

    @wraps(schedule)
    def schedule_step(*args, **kwargs):
        if not recovering:
            return schedule(*args, **kwargs)
        can_replay = False
        budget = scheduler.max_num_scheduled_tokens
        for key in tuple(recovering):
            req = scheduler.requests.get(key)
            if req is None or (not req.num_stale_output_tokens and
                               req.num_computed_tokens >= req.num_tokens - 1):
                recovering.discard(key)
            elif req.num_computed_tokens + budget > req.num_prompt_tokens:
                can_replay = True
        if not can_replay:
            return schedule(*args, **kwargs)

        # allocate_slots publishes while the scheduler is still choosing peers.
        # Commit these pages once the complete batch and its row lengths exist.
        coordinator = manager.coordinator
        publish = coordinator.cache_blocks
        lookup = manager.get_computed_blocks
        advance = scheduler._update_after_schedule
        pending = []

        def commit(step):
            counts = step.num_scheduled_tokens
            replay = False
            for key in recovering.intersection(counts):
                req = scheduler.requests[key]
                start = req.num_computed_tokens
                count = counts[key]
                if (start + count > req.num_prompt_tokens and
                        (count > 1 or start + count < req.num_tokens)):
                    replay = True
                    break
            if replay:
                for key in counts:
                    req = scheduler.requests[key]
                    start = req.num_computed_tokens
                    if start < req.num_prompt_tokens:
                        safe = start - start % policy.period
                        req._bfla_first_split = min(safe, getattr(req, '_bfla_first_split', safe))
            for req, end in pending:
                if req.request_id in counts and scheduler.requests.get(req.request_id) is req:
                    publish(req, end)
            return advance(step)

        coordinator.cache_blocks = lambda req, end: pending.append((req, end))
        manager.get_computed_blocks = lambda req: (manager.empty_kv_cache_blocks, 0, 0)
        scheduler._update_after_schedule = commit
        try:
            return schedule(*args, **kwargs)
        finally:
            coordinator.cache_blocks = publish
            manager.get_computed_blocks = lookup
            scheduler._update_after_schedule = advance

    scheduler._preempt_request = preempt_request
    scheduler.schedule = schedule_step


def install_scheduler(scheduler_cls):
    initialize = scheduler_cls.__init__
    if getattr(initialize, '_bfla_prefix_cache', False):
        return

    @wraps(initialize)
    def init(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        manager = self.kv_cache_manager
        # External KV lookup and publication are coupled to the connector's
        # transfer protocol. This guard owns the standalone local cache.
        if not manager.enable_caching or self.connector is not None:
            return
        from .settings import Settings
        policy = _policy_for_scheduler(self, Settings.from_env().config)
        protect_cache(manager, policy, self.hash_block_size)
        if policy is not None and policy.aligned_chunks and self.need_mamba_block_aligned_split:
            _align_hybrid_checkpoints(self, policy)
        if policy is not None and self.scheduler_config.max_num_seqs > 1:
            _guard_recomputed_batches(self, policy)

    init._bfla_prefix_cache = True
    scheduler_cls.__init__ = init
