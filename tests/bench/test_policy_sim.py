import json

import pytest

from folio.bench.plots import policies_chart
from folio.bench.policy_sim import (
    CostModel,
    SimRequest,
    compare,
    from_sweeps,
    main,
    mixed_workload,
    simulate,
)
from folio.engine.policy import FCFS, SJF
from folio.interfaces import SchedulerOutput


def test_cost_model():
    cost = CostModel()
    assert cost.step_s(
        SchedulerOutput([], is_prefill=True, num_batched_tokens=500)
    ) == pytest.approx(0.12)
    assert cost.step_s(SchedulerOutput([], is_prefill=False, num_batched_tokens=4)) == 0.03


def test_workload_is_seeded():
    a, b = mixed_workload(200, 2.0, seed=1), mixed_workload(200, 2.0, seed=1)
    assert a == b
    assert all(x.arrival_s < y.arrival_s for x, y in zip(a, a[1:], strict=False))
    long = sum(r.prompt_tokens >= 1_000 for r in a) / len(a)
    assert 0.1 < long < 0.3  # about 20%


def test_alone_ttft_is_one_prefill():
    ttfts = simulate(FCFS(), [SimRequest(5.0, 100, 10)])
    assert ttfts == [pytest.approx(0.02 + 0.0002 * 100)]


def test_sjf_helps_under_load():
    rows = compare([0.5, 3.0], ["fcfs", "sjf"], n=300, ttft_slo_s=1.0)["rows"]
    got = {(r["policy"], r["rate"]): r for r in rows}
    assert got["fcfs", 0.5]["attainment"] == got["sjf", 0.5]["attainment"]  # no queue, no effect
    assert got["sjf", 3.0]["attainment"] > got["fcfs", 3.0]["attainment"] + 0.2
    # the price: long prompts wait longer under SJF
    assert got["sjf", 3.0]["long_ttft_p99_s"] > got["fcfs", 3.0]["long_ttft_p99_s"]


def test_same_workload_same_answer():
    w = mixed_workload(100, 2.5, seed=3)
    assert simulate(SJF(), w) == simulate(SJF(), w)


def fake_sweep(folder, attainment):
    folder.mkdir()
    (folder / "index.json").write_text(json.dumps({"rates": [1, 2], "attainment": attainment}))
    return str(folder)


def test_from_sweeps(tmp_path):
    doc = from_sweeps(
        [("fcfs", fake_sweep(tmp_path / "f", [0.9, 0.5])),
         ("sjf", fake_sweep(tmp_path / "s", [0.95, 0.8]))], 1.0
    )  # fmt: skip
    assert [r["attainment"] for r in doc["rows"]] == [0.9, 0.5, 0.95, 0.8]
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "index.json").write_text(json.dumps({"rates": [1], "files": []}))
    with pytest.raises(ValueError, match="ttft-slo"):
        from_sweeps([("fcfs", str(tmp_path / "x"))], 1.0)


def test_cli_and_chart(tmp_path):
    out = tmp_path / "p.json"
    main(["--rates", "1", "3", "--n", "100", "--out", str(out)])
    chart = policies_chart(out, tmp_path / "policies")
    assert chart.with_suffix(".png").stat().st_size > 1000
