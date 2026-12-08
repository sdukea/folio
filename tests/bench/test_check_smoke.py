import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from check_smoke import main  # noqa: E402

from folio.bench.metrics import RequestRecord  # noqa: E402
from folio.bench.results import write_results  # noqa: E402


def results(tmp_path, failed: int) -> str:
    records = [RequestRecord(f"r{i}", 0.0, [0.1], output_tokens=1) for i in range(8 - failed)]
    records += [RequestRecord(f"bad{i}", 0.0, ok=False, error="boom") for i in range(failed)]
    return str(write_results("smoke", {}, records, 1.0, out_dir=tmp_path))


def test_all_ok_passes(tmp_path):
    assert main(results(tmp_path, failed=0), 8) == 0


def test_one_failure_fails(tmp_path):
    assert main(results(tmp_path, failed=1), 8) == 1
