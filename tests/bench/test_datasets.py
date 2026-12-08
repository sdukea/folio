from pathlib import Path

import pytest

from folio.bench.datasets import BenchRequest, is_valid, length_stats, load_sharegpt, sample

TINY = Path(__file__).parents[1] / "data" / "sharegpt_tiny.jsonl"


@pytest.mark.parametrize(
    "prompt_len,output_len,valid",
    [
        (3, 10, False),
        (4, 4, True),
        (1024, 4, True),
        (1025, 4, False),
        (1000, 1048, True),
        (1000, 1049, False),
    ],
)
def test_is_valid_boundaries(prompt_len, output_len, valid):
    assert is_valid(prompt_len, output_len) is valid


def make(n: int) -> list[BenchRequest]:
    return [BenchRequest(str(i), f"p{i}", 10, 10) for i in range(n)]


def test_sample_reproducible():
    reqs = make(100)
    assert [r.id for r in sample(reqs, 10, seed=0)] == [r.id for r in sample(reqs, 10, seed=0)]
    assert sample(reqs, 10, seed=0) != sample(reqs, 10, seed=1)


def test_load_tiny():
    reqs = load_sharegpt(TINY)
    assert len(reqs) == 5
    assert reqs[0] == BenchRequest("a1", "What is the capital of France?", 8, 12)


def test_missing_file_explains_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="preprocess_data.py"):
        load_sharegpt(tmp_path / "nope.jsonl")


def test_length_stats():
    reqs = [BenchRequest(str(n), "", n, n) for n in [10, 20, 30, 40, 50]]
    stats = length_stats(reqs)
    assert stats["count"] == 5
    assert stats["prompt"]["mean"] == 30 and stats["prompt"]["p50"] == 30
