"""Model runners: they implement folio.interfaces.ModelRunner for B's engine."""

from __future__ import annotations

import torch
from torch.profiler import record_function

from folio.cache.contiguous import ContiguousKVCache
from folio.cache.paged import Int4PagedKVPool, Int8PagedKVPool, PagedKVPool
from folio.cache.paged_store import PagedCacheStore, padded_tables, slot_mapping
from folio.cache.store import SeqCacheStore
from folio.engine.block_allocator import BlockAllocator
from folio.engine.block_table import BlockTable
from folio.engine.blocks import BLOCK_SIZE
from folio.interfaces import SchedulerOutput, Sequence
from folio.model.batch import build_packed_batch
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.sampler import Sampler


class NoCacheRunner:
    """Recomputes each sequence from scratch every step. Correct but slow: Week 4's baseline."""

    def __init__(self, model: Qwen2ForCausalLM) -> None:
        self.model = model
        self.device = model.model.embed_tokens.weight.device

    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        """One greedy token per scheduled sequence, one sequence at a time."""
        tokens = []
        for seq in sched.seqs:
            ids = torch.tensor(seq.all_token_ids, device=self.device)
            logits = self.model(ids, torch.arange(len(ids), device=self.device))
            tokens.append(int(logits[-1].argmax()))
        return tokens


class CachedRunner:
    """One contiguous KV cache per request; one sequence per forward pass (batching: Week 5)."""

    def __init__(self, model: Qwen2ForCausalLM, sampler: Sampler | None = None) -> None:
        self.model = model
        self.sampler = sampler or Sampler()
        self.caches: dict[str, ContiguousKVCache] = {}
        weight = model.model.embed_tokens.weight
        self.device, self.dtype = weight.device, weight.dtype

    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        tokens = []
        for seq in sched.seqs:
            if sched.is_prefill:  # a new request: make its cache and process the whole prompt
                cache = self._new_cache(seq)
                ids = torch.tensor(seq.all_token_ids, device=self.device)
                positions = torch.arange(len(ids), device=self.device)
            else:  # decode: only the newest token; everything before it is in the cache
                cache = self.caches[seq.request_id]
                ids = torch.tensor([seq.all_token_ids[-1]], device=self.device)
                positions = torch.tensor([seq.num_tokens - 1], device=self.device)
            logits = self.model(ids, positions, cache=cache, last_only=True)
            tokens += self.sampler.sample(logits, [seq.sampling_params], [seq.request_id])
        return tokens

    def _new_cache(self, seq: Sequence) -> ContiguousKVCache:
        cfg = self.model.cfg
        max_len = seq.num_tokens + seq.sampling_params.max_tokens  # reserve the worst case
        cache = ContiguousKVCache(
            cfg.num_hidden_layers,
            max_len,
            cfg.num_key_value_heads,
            cfg.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.caches[seq.request_id] = cache
        return cache

    def free(self, seq: Sequence) -> None:
        """Called by the engine when a request ends: give its memory back."""
        self.caches.pop(seq.request_id, None)
        self.sampler.free(seq.request_id)


class BatchedRunner:
    """One forward pass per engine step, for every scheduled sequence at once (packed)."""

    def __init__(self, model: Qwen2ForCausalLM, sampler: Sampler | None = None) -> None:
        self.model = model
        self.sampler = sampler or Sampler()
        weight = model.model.embed_tokens.weight
        self.device = weight.device
        self.store = SeqCacheStore(model.cfg, dtype=weight.dtype, device=weight.device)

    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        request_ids = [s.request_id for s in sched.seqs]
        if sched.is_prefill:  # newcomers get a cache sized for their prompt plus every new token
            for seq in sched.seqs:
                self.store.add(seq.request_id, seq.num_tokens + seq.sampling_params.max_tokens)
        batch = build_packed_batch(sched, self.device)
        logits = self.model.forward_packed(batch, self.store, request_ids)
        return self.sampler.sample(logits, [s.sampling_params for s in sched.seqs], request_ids)

    def free(self, seq: Sequence) -> None:
        self.store.free(seq.request_id)
        self.sampler.free(seq.request_id)


class PagedRunner:
    """BatchedRunner's one forward pass per step, with every sequence's KV in one paged pool.

    allocate=True: the runner hands out blocks itself from a BlockAllocator (tests, scripts).
    allocate=False: Track B's block manager owns the blocks; the runner only reads each
    sequence's block_table, which the scheduler fills in before every step (Week 7).
    seed shuffles the free list so tests use scattered blocks.
    """

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        num_blocks: int = 256,
        block_size: int = BLOCK_SIZE,
        sampler: Sampler | None = None,
        seed: int | None = None,
        allocate: bool = True,
        kv_dtype: str = "auto",
        key_scales: torch.Tensor | None = None,
    ) -> None:
        self.model = model
        self.sampler = sampler or Sampler()
        weight = model.model.embed_tokens.weight
        self.device = weight.device
        c = model.cfg
        pools = {"auto": PagedKVPool, "int8": Int8PagedKVPool, "int4": Int4PagedKVPool}
        if kv_dtype not in pools:
            raise ValueError(
                f"kv_dtype must be 'auto' (the model's dtype), 'int8' or 'int4', got {kv_dtype!r}"
            )
        pool_class = pools[kv_dtype]
        self.pool = pool_class(
            c.num_hidden_layers, num_blocks, block_size, c.num_key_value_heads, c.head_dim,
            weight.dtype, weight.device,
        )  # fmt: skip
        if key_scales is not None:  # calibrated per-channel key scales (quantized pools only)
            self.pool.set_key_scales(key_scales)
        self.store = PagedCacheStore(self.pool)
        self.allocator = BlockAllocator(num_blocks, seed=seed) if allocate else None
        self.tables: dict[str, BlockTable] = {}
        self.block_size = block_size

    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        logits = self.logits(sched)
        with record_function("folio.sample"):
            params = [s.sampling_params for s in sched.seqs]
            return self.sampler.sample(logits, params, [s.request_id for s in sched.seqs])

    @torch.no_grad()
    def logits(self, sched: SchedulerOutput) -> torch.Tensor:
        """One step without sampling -> logits [num_seqs, vocab]. Perplexity needs the scores."""
        for seq in sched.seqs:
            if self.allocator is not None:  # make room for this step: a new block every 16 tokens
                table = self.tables.setdefault(seq.request_id, BlockTable(self.block_size))
                table.ensure_capacity(seq.num_tokens, self.allocator)
                seq.block_table = list(table.blocks)
            elif len(seq.block_table) * self.block_size < seq.num_tokens:
                raise RuntimeError(
                    f"{seq.request_id} has {seq.num_tokens} tokens but its block table covers "
                    f"{len(seq.block_table) * self.block_size}: the block manager must allocate"
                )
        with record_function("folio.prepare_inputs"):
            batch = self._prepare(sched)
        request_ids = [s.request_id for s in sched.seqs]
        with record_function("folio.forward"):
            return self.model.forward_packed(batch, self.store, request_ids)

    def _prepare(self, sched: SchedulerOutput):
        """The packed batch, plus the slot mapping and block tables the paged store needs."""
        batch = build_packed_batch(sched, self.device)
        slots = slot_mapping(
            [s.block_table for s in sched.seqs],
            batch.positions.tolist(),
            batch.meta.query_lens.tolist(),
            self.block_size,
        )
        batch.meta.slot_mapping = torch.tensor(slots, dtype=torch.int64, device=self.device)
        self.store.block_tables = {
            s.request_id: torch.tensor(s.block_table, dtype=torch.int64, device=self.device)
            for s in sched.seqs
        }
        if not sched.is_prefill:  # decode reads every sequence's blocks in one go
            tables = padded_tables([s.block_table for s in sched.seqs])
            self.store.batch_tables = torch.tensor(tables, dtype=torch.int64, device=self.device)
        return batch

    def preempt(self, seq: Sequence) -> None:
        """The scheduler dropped this sequence's KV; it will be prefilled again later.

        Sampler state stays (a seeded request must continue the same random stream).
        With allocate=False the block manager already took the blocks back: nothing to do.
        """
        table = self.tables.pop(seq.request_id, None)
        if table is not None:
            table.release(self.allocator)

    def free(self, seq: Sequence) -> None:
        """A request ended. Its blocks go back by whoever owns them; sampler state goes here."""
        table = self.tables.pop(seq.request_id, None)
        if table is not None:  # only in allocate=True mode
            table.release(self.allocator)
            seq.block_table = []
        self.sampler.free(seq.request_id)
