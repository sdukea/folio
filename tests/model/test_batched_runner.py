from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, CachedRunner

PROMPTS = [[1, 2, 3], [4, 5, 6, 7, 8], [9], [10, 11]]
MAX_TOKENS = [5, 3, 8, 6]


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def serve(runner) -> dict[str, list[int]]:
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    for i, (prompt, m) in enumerate(zip(PROMPTS, MAX_TOKENS, strict=True)):
        engine.add_request(f"r{i}", prompt, SamplingParams(temperature=0, max_tokens=m))
    while engine.has_unfinished():
        engine.step()
    return {rid: seq.output_token_ids for rid, seq in engine.seqs.items()}


def test_batched_equals_cached():
    assert serve(BatchedRunner(tiny_model())) == serve(CachedRunner(tiny_model()))


def test_free_releases_cache():
    runner = BatchedRunner(tiny_model())
    serve(runner)
    assert runner.store.caches == {}
