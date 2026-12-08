import re

import httpx

from folio.bench.env import git_commit
from folio.bench.results import read_results
from folio.bench.run import parse_args, run
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def bench(tmp_path, *extra: str):
    args = parse_args(
        ["--name", "x", "--synthetic", "--n", "5", "--rate", "inf", "--out-dir", str(tmp_path)]
        + list(extra)
    )
    app = create_app(FakeEngine(delay_s=0), fake=True)
    return run(args, transport=httpx.ASGITransport(app=app))


def test_repeats_write_files(tmp_path):
    bench(tmp_path, "--repeats", "3")
    for r in (1, 2, 3):
        assert read_results(tmp_path / f"x-r{r}.json")["summary"]["completed"] == 5


def test_git_commit_recorded(tmp_path):
    commit = read_results(bench(tmp_path))["config"]["git_commit"]
    assert commit == git_commit()  # the tests run inside the repository
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", commit)
