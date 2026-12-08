"""Paged == contiguous at every block boundary, after block reuse, and on random workloads."""

import random
from functools import lru_cache

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, PagedRunner


@lru_cache(maxsize=1)
def tiny_model() -> Qwen2ForCausalLM:
    """Built once for the whole file: the 55 cases share it."""
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def serve(runner, prompts: list[list[int]], max_tokens: list[int]) -> list[list[int]]:
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=8))
    for i, (prompt, m) in enumerate(zip(prompts, max_tokens, strict=True)):
        engine.add_request(f"r{i}", prompt, SamplingParams(temperature=0, max_tokens=m))
    while engine.has_unfinished():
        engine.step()
    return [engine.seqs[f"r{i}"].output_token_ids for i in range(len(prompts))]


def run_paged(prompts, max_tokens, seed: int | None, runner: PagedRunner | None = None):
    runner = runner or PagedRunner(tiny_model(), num_blocks=64, seed=seed)
    return serve(runner, prompts, max_tokens)


def run_contiguous(prompts, max_tokens):
    return serve(BatchedRunner(tiny_model()), prompts, max_tokens)


@pytest.mark.parametrize("n", range(1, 34))
def test_prompt_lengths(n):
    """Prompts ending just before, on and after the 16 and 32 boundaries; decode crosses more."""
    prompt = list(range(10, 10 + n))
    assert run_paged([prompt], [20], seed=n) == run_contiguous([prompt], [20])


def test_block_reuse_reads_no_stale_data():
    a, b = list(range(1, 31)), list(range(100, 125))
    runner = PagedRunner(tiny_model(), num_blocks=3)  # exactly A's 3 blocks (30 + 18 tokens)
    run_paged([a], [18], seed=None, runner=runner)
    assert runner.allocator.num_free == 3  # A finished and gave its blocks back
    reused = run_paged([b], [20], seed=None, runner=runner)  # B must use A's old blocks
    assert reused == run_paged([b], [20], seed=None)  # same as B on a fresh pool


class TableRecorder(PagedRunner):
    """Remembers the longest block table each request had."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.seen: dict[str, list[int]] = {}

    def execute(self, sched):
        out = super().execute(sched)
        for s in sched.seqs:
            self.seen[s.request_id] = list(s.block_table)
        return out


def test_interleaved_tables():
    """Two one-token prompts growing in step take turns at the free list."""
    runner = TableRecorder(tiny_model(), num_blocks=8)
    prompts, max_tokens = [[5], [6]], [40, 40]
    assert run_paged(prompts, max_tokens, None, runner) == run_contiguous(prompts, max_tokens)
    assert runner.seen == {"r0": [0, 2, 4], "r1": [1, 3, 5]}


def test_one_token_everything():
    assert run_paged([[7]], [1], seed=0) == run_contiguous([[7]], [1])


@pytest.mark.parametrize("seed", range(20))
def test_random_workloads(seed):
    rng = random.Random(seed)
    prompts = [
        [rng.randrange(256) for _ in range(rng.randint(1, 40))] for _ in range(rng.randint(1, 4))
    ]
    max_tokens = [rng.randint(1, 40) for _ in prompts]
    assert run_paged(prompts, max_tokens, seed=seed) == run_contiguous(prompts, max_tokens)
