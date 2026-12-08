import json

import httpx
from fastapi import FastAPI

from folio.bench.sweep import parse_args, run, wait_idle
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def sweep(tmp_path, *extra: str):
    args = parse_args(
        ["--tag", "t", "--rates", "1,2,4", "--n", "5", "--synthetic", "--idle-fallback", "0"]
        + ["--out-root", str(tmp_path), *extra]
    )
    app = create_app(FakeEngine(delay_s=0), fake=True)
    return run(args, transport=httpx.ASGITransport(app=app))


def test_sweep_writes_index(tmp_path):
    out = sweep(tmp_path)
    index = json.loads((out / "index.json").read_text())
    assert index["files"] == ["rate-1.json", "rate-2.json", "rate-4.json"]
    assert all((out / f).exists() for f in index["files"])
    assert index["stopped"] is None


def test_sweep_stops_early(tmp_path):
    out = sweep(tmp_path, "--ttft-p99-limit", "0")
    index = json.loads((out / "index.json").read_text())
    assert index["rates"] == [1.0] and index["stopped"]["reason"] == "ttft_p99"


async def test_wait_idle():
    calls = {"n": 0}
    app = FastAPI()

    @app.get("/v1/engine/stats")
    async def stats():
        calls["n"] += 1
        return {"running": 2 if calls["n"] == 1 else 0, "waiting": 0}

    await wait_idle("http://test", transport=httpx.ASGITransport(app=app))
    assert calls["n"] == 2


def test_skip_existing(tmp_path):
    out = sweep(tmp_path)
    before = {f: (out / f).stat().st_mtime_ns for f in ("rate-1.json", "rate-2.json")}
    (out / "rate-4.json").unlink()  # as if the run had been cut off before the last rate
    sweep(tmp_path, "--skip-existing")
    assert {f: (out / f).stat().st_mtime_ns for f in before} == before  # not rewritten
    assert (out / "rate-4.json").exists()  # the missing rate was run
    assert json.loads((out / "index.json").read_text())["rates"] == [1.0, 2.0, 4.0]
