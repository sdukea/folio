"""Fail the CI job unless every smoke-test request completed.

Run: python scripts/check_smoke.py results/smoke.json [expected count]
"""

from __future__ import annotations

import sys

from folio.bench.results import read_results


def main(path: str = "results/smoke.json", expected: int = 8) -> int:
    summary = read_results(path)["summary"]
    ok = summary["completed"] == expected and summary["failed"] == 0
    done, failed = summary["completed"], summary["failed"]
    print(f"completed {done}/{expected}, failed {failed}: {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2], *[int(a) for a in sys.argv[2:3]]))
