from pathlib import Path

import pytest

from folio.engine.detok import REPLACEMENT, IncrementalDetokenizer
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "tokenizer.json").exists(), reason="tokenizer files not downloaded"
)
SENTENCE = [37, 72167, 11162, 248, 222, 17045, 40666, 248, 20002]  # "Folio 🚀 serves 多用户"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_DIR)


def test_emoji_waits_for_complete_bytes(tok):
    detok = IncrementalDetokenizer(tok)
    assert [detok.add(i) for i in [11162, 248, 222]] == ["", "", " 🚀"]


def test_join_equals_full_decode(tok):
    detok = IncrementalDetokenizer(tok)
    deltas = [detok.add(i) for i in SENTENCE]
    assert "".join(deltas) == "Folio 🚀 serves 多用户"
    assert not any(REPLACEMENT in d for d in deltas)


def test_eos_emits_nothing(tok):
    detok = IncrementalDetokenizer(tok, prompt_ids=[9707])
    assert detok.add(151645) == ""


def test_prompt_context(tok):
    detok = IncrementalDetokenizer(tok, prompt_ids=[9707])  # "Hello"
    assert detok.add(1879) == " world"


def test_engine_streams_real_text(tok):
    class ScriptedRunner(FakeModelRunner):
        def execute(self, sched):
            super().execute(sched)
            return [SENTENCE[seq.num_output_tokens] for seq in sched.seqs]

    engine = LLMEngine(ScriptedRunner(), tokenizer=tok)
    engine.add_request("r", [9707], SamplingParams(max_tokens=len(SENTENCE)))
    outputs = []
    while engine.has_unfinished():
        outputs += engine.step()
    assert "".join(o.delta_text for o in outputs) == "Folio 🚀 serves 多用户"
