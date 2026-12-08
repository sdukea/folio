import pytest

from folio.bench.metrics import RequestRecord, aggregate, e2e, itls, tpot, ttft


def test_worked_example():
    # Sent at 0.00; first chunk at 0.35; 120 tokens, the last at 3.00.
    r = RequestRecord("r", send_time=0.0, chunk_times=[0.35, 3.00], output_tokens=120)
    assert ttft(r) == pytest.approx(0.35)
    assert tpot(r) == pytest.approx((3.00 - 0.35) / 119, abs=1e-5)  # about 22.3 ms
    assert e2e(r) == pytest.approx(3.00)


def test_itls():
    r = RequestRecord("r", 0.0, chunk_times=[1.0, 1.1, 1.3], output_tokens=3)
    assert itls(r) == pytest.approx([0.1, 0.2])


def test_single_token_tpot_none():
    assert tpot(RequestRecord("r", 0.0, chunk_times=[0.5], output_tokens=1)) is None


def test_failed_request():
    r = RequestRecord("r", 0.0, chunk_times=[0.5], output_tokens=1, ok=False, error="boom")
    assert ttft(r) is None and e2e(r) is None and tpot(r) is None and itls(r) == []
    assert aggregate([r], 1.0)["failed"] == 1


def test_aggregate_throughput():
    records = [RequestRecord(f"r{i}", 0.0, [1.0, 2.0], output_tokens=100) for i in range(2)]
    totals = aggregate(records, duration_s=4.0)
    assert totals == {
        "completed": 2,
        "failed": 0,
        "output_tokens_per_s": 50.0,
        "requests_per_s": 0.5,
    }
