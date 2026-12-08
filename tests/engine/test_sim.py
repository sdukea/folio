import pytest

from folio.engine.sim import simulate

WORKLOAD_8 = [20, 50, 200, 30, 40, 10, 60, 25]


def test_workload8_static():
    result = simulate(WORKLOAD_8, 4, "static")
    assert result.total_steps == 260
    assert result.completion_step == [20, 50, 200, 30, 240, 210, 260, 225]
    assert result.mean_completion == 154.375


def test_workload8_continuous():
    result = simulate(WORKLOAD_8, 4, "continuous")
    assert result.total_steps == 204
    assert result.completion_step == [20, 53, 204, 31, 63, 41, 102, 78]
    assert result.mean_completion == 74.0


def test_counterexample():
    static = simulate([10, 1, 1, 1], 2, "static")
    continuous = simulate([10, 1, 1, 1], 2, "continuous")
    assert (static.total_steps, static.mean_completion) == (11, 8.25)
    assert (continuous.total_steps, continuous.mean_completion) == (12, 4.5)


def test_unknown_policy():
    with pytest.raises(ValueError):
        simulate([1], 1, "random")
