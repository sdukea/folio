import httpx
from fastapi.testclient import TestClient

from folio.bench.results import read_results
from folio.bench.run import parse_args as bench_args
from folio.bench.run import run as bench_run
from folio.engine.scheduler import ContinuousScheduler, StaticBatchScheduler
from folio.server.__main__ import make_scheduler, parse_args, server_config
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def test_flags_build_the_scheduler():
    static = make_scheduler(parse_args(["--scheduler", "static", "--max-num-seqs", "4"]))
    assert isinstance(static, StaticBatchScheduler) and static.max_batch_size == 4
    assert isinstance(make_scheduler(parse_args([])), ContinuousScheduler)  # the default


def config_app(*flags: str):
    return create_app(
        FakeEngine(delay_s=0), fake=True, server_config=server_config(parse_args(list(flags)))
    )


def test_config_endpoint():
    with TestClient(config_app("--scheduler", "static", "--max-num-seqs", "4")) as client:
        config = client.get("/v1/engine/config").json()
    assert config["scheduler"] == "static" and config["max_num_seqs"] == 4


def test_results_embed_server_config(tmp_path):
    args = bench_args(
        ["--name", "x", "--synthetic", "--n", "2", "--rate", "inf", "--out-dir", str(tmp_path)]
    )
    transport = httpx.ASGITransport(app=config_app("--scheduler", "static"))
    doc = read_results(bench_run(args, transport=transport))
    assert doc["config"]["server"]["scheduler"] == "static"
