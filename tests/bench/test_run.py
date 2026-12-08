import httpx

from folio.bench.results import read_results
from folio.bench.run import parse_args, run
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def test_run_cli_synthetic(tmp_path):
    args = parse_args(
        ["--name", "smoke", "--synthetic", "--n", "5", "--rate", "inf", "--out-dir", str(tmp_path)]
    )
    transport = httpx.ASGITransport(app=create_app(FakeEngine(delay_s=0), fake=True))
    doc = read_results(run(args, transport=transport))
    assert doc["summary"]["completed"] == 5 and doc["summary"]["failed"] == 0
    assert doc["config"]["rate"] == float("inf")
