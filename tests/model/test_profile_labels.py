from torch.profiler import ProfilerActivity, profile

from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def run(model, profiled: bool) -> tuple[dict, set[str]]:
    engine = build_paged_engine(model, kv_budget_bytes=32 * 16 * kv_bytes_per_token(model))
    for i in range(3):
        engine.add_request(f"r{i}", [i + 1] * (5 + i), SamplingParams(0, max_tokens=8))
    names: set[str] = set()
    if profiled:
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            while engine.has_unfinished():
                engine.step()
        names = {e.key for e in prof.key_averages()}
    else:
        while engine.has_unfinished():
            engine.step()
    return {r: s.output_token_ids for r, s in engine.seqs.items()}, names


def test_labels_do_not_change_outputs():
    model = tiny_model()
    plain, _ = run(model, profiled=False)
    traced, names = run(model, profiled=True)
    assert plain == traced
    for label in ("folio.forward", "folio.kv_write", "folio.kv_read", "folio.sample"):
        assert label in names
