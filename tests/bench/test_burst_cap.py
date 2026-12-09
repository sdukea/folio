import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from burst_cap_test import check_burst  # noqa: E402

GIB = 2**30
SUMMARY = {"completed": 290, "failed": 10}


def test_under_cap_passes():
    v = check_burst(2 * GIB, {"peak_allocated": int(1.9 * GIB)}, 41, SUMMARY, 300)
    assert v["under_cap"] and v["no_lost_requests"] and v["passed"]
    assert v["preemptions"] == 41


def test_over_cap_fails():
    v = check_burst(2 * GIB, {"peak_allocated": int(2.1 * GIB)}, 0, SUMMARY, 300)
    assert v["under_cap"] is False and not v["passed"]


def test_lost_request_fails():
    v = check_burst(2 * GIB, {"peak_allocated": GIB}, 0, SUMMARY, 301)  # one never answered
    assert not v["no_lost_requests"] and not v["passed"]


def test_cpu_cannot_measure():
    v = check_burst(2 * GIB, {"peak_rss": 3 * GIB}, 0, SUMMARY, 300)  # no CUDA numbers
    assert v["under_cap"] is None and v["passed"]
