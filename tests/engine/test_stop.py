from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.stop import StopChecker
from folio.interfaces import SamplingParams
from folio.interfaces import SequenceStatus as S

EOS = 151645


def feed(checker: StopChecker, texts: list[str]):
    """Feed ordinary tokens (id 1) with these texts; return every (emitted, status)."""
    return [checker.update(1, t, n) for n, t in enumerate(texts, start=1)]


def test_worked_example():
    results = feed(StopChecker(SamplingParams(stop=("END",))), ["Hi", " there", " E", "ND"])
    assert [text for text, _ in results] == ["", "Hi the", "re", " "]
    assert results[-1][1] is S.FINISHED_STOPPED


def test_eos_flushes_held_text():
    checker = StopChecker(SamplingParams(stop=("END",)))
    assert checker.update(1, "Hi", 1) == ("", None)
    assert checker.update(EOS, "", 2) == ("Hi", S.FINISHED_STOPPED)


def test_length_flushes_held_text():
    checker = StopChecker(SamplingParams(max_tokens=2, stop=("END",)))
    assert feed(checker, ["a", "bc"]) == [("", None), ("abc", S.FINISHED_LENGTH)]


def test_no_stop_strings_streams_immediately():
    assert feed(StopChecker(SamplingParams()), ["x", "y"]) == [("x", None), ("y", None)]


def test_engine_reports_reasons():
    engine = LLMEngine(FakeModelRunner(eos_after={"eos": 2}))
    engine.add_request("eos", [1], SamplingParams(max_tokens=10))
    engine.add_request("len", [1], SamplingParams(max_tokens=3))
    outputs = []
    while engine.has_unfinished():
        outputs += engine.step()
    finals = {o.request_id: o.finish_reason for o in outputs if o.finished}
    assert finals == {"eos": "stop", "len": "length"}
    assert engine.seqs["eos"].num_output_tokens == 2
