from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from folio.bench.traces import burstgpt_workload, load_burstgpt, scale_times, synthetic_prompt

TOKENIZER = Path("models/Qwen2.5-0.5B-Instruct/tokenizer.json")


@pytest.fixture
def trace(tmp_path) -> Path:
    """A three-row trace in the processed BurstGPT format."""
    path = tmp_path / "burstgpt.parquet"
    table = pa.table(
        {
            "t": [100.0, 101.0, 105.0],
            "request_tokens": [20, 5_000, 7],
            "response_tokens": [30, 400, 0],
            "model": ["ChatGPT"] * 3,
        }
    )
    pq.write_table(table, path)
    return path


@pytest.mark.skipif(not TOKENIZER.exists(), reason="tokenizer files not downloaded")
@pytest.mark.parametrize("n", [1, 7, 300])
def test_synthetic_prompt_length(n):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER.parent)
    assert len(tok.encode(synthetic_prompt(n))) == n


def test_scale_times():
    assert scale_times([0, 1, 3, 6], target_rate=0.25) == [0, 2, 6, 12]  # 0.5 req/s -> 0.25


def test_window_shift(trace):
    assert [t for t, _, _ in load_burstgpt(trace)] == [0.0, 1.0, 5.0]


def test_caps(trace):
    payloads, times = burstgpt_workload(
        3, target_rate=1.0, max_tokens_cap=64, prompt_cap=100, path=trace
    )
    assert payloads[1]["prompt"].count("hello") == 100  # 5,000 request tokens capped at 100
    assert payloads[1]["max_tokens"] == 64  # 400 response tokens capped at 64
    assert payloads[2]["max_tokens"] == 1  # a zero-length response still asks for one token
    assert times[-1] == pytest.approx(2.0)  # 2 gaps at 1 req/s
