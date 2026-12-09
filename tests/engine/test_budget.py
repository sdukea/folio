import pytest

from folio.engine.budget import MemoryBudget, parse_size, weight_bytes
from folio.model.config import tiny_config
from folio.model.qwen2 import Qwen2ForCausalLM

GIB, MIB = 2**30, 2**20
QWEN_WEIGHTS = 988_065_536  # 494,032,768 parameters x 2 bytes (FP16)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2GiB", 2_147_483_648),
        ("2GB", 2_000_000_000),
        ("1.5GiB", 1_610_612_736),
        ("2048MiB", 2_147_483_648),
        ("256 mib", 268_435_456),
        ("123", 123),
    ],
)
def test_parse_size(text, expected):
    assert parse_size(text) == expected


@pytest.mark.parametrize("text", ["2 tb", "two GiB", ""])
def test_parse_size_rejects(text):
    with pytest.raises(ValueError):
        parse_size(text)


def test_budget_example():
    budget = MemoryBudget(2 * GIB, QWEN_WEIGHTS, 256 * MIB)
    assert budget.kv_bytes == 890_982_656
    assert budget.num_blocks(196_608) == 4_531


def test_report():
    report = MemoryBudget(2 * GIB, QWEN_WEIGHTS, 256 * MIB).report(196_608)
    assert report["kv_bytes"] == 890_982_656 and report["num_blocks"] == 4_531


def test_fail_fast():
    budget = MemoryBudget(1 * GIB, QWEN_WEIGHTS, 256 * MIB)  # weights + reserve > cap
    assert budget.num_blocks(196_608) == 0
    with pytest.raises(ValueError, match="weights.*reserve"):
        budget.check(1, 196_608)


def test_weight_bytes_tied_once():
    model = Qwen2ForCausalLM(tiny_config(), max_positions=64)
    state = model.state_dict()  # every weight once; the output layer reuses embed_tokens
    expected = sum(t.numel() * t.element_size() for t in state.values())
    assert weight_bytes(model) == expected
