"""Create or refresh the 78 day entries per track in roadmap/data/track-*.json from PLAN.md.

Days that already have status "ready" are never overwritten; only their title/tier may be
reported if they drift from the plan. Safe to re-run.

    python3 roadmap/scripts/build_stubs.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = (ROOT / "PLAN.md").read_text()
TIER = {"M": "Must", "S": "Should", "X": "Stretch"}

TRACKS = {
    "A": {
        "name": "Model & Quantization",
        "summary": "Build Folio's own Qwen2 forward pass, the KV cache in contiguous and paged form, packed batching and INT8/INT4 KV quantization, and measure output quality.",
        "owns": ["folio/model/", "folio/cache/", "quality evaluation (perplexity, lm-eval)"],
    },
    "B": {
        "name": "Engine: scheduler & memory",
        "summary": "Build the request lifecycle, the engine step loop, static then continuous batching, the block allocator, the memory budget with admission and preemption, and scheduling policies.",
        "owns": ["folio/engine/", "folio/interfaces.py (shared)"],
    },
    "C": {
        "name": "Serving & Evaluation",
        "summary": "Build the repo and CI, the OpenAI-compatible streaming server, the async engine bridge, dataset loaders, the load generator, metrics, memory and energy measurement, and every chart.",
        "owns": ["folio/server/", "folio/bench/", ".github/", "scripts/"],
    },
}


def week_table() -> list[dict]:
    weeks = []
    for m in re.finditer(r"^\| (\d+) \| ([^|]+) \| ([^|]+) \| (v[\d.]+) \|$", PLAN, re.M):
        weeks.append({"week": int(m[1]), "theme": m[2].strip(), "milestone": m[3].strip()})
    return weeks


def week1_rows() -> dict[str, list[tuple[int, str]]]:
    block = PLAN[PLAN.index("### Week 1"): PLAN.index("### Track A")]
    out = {"A": [], "B": [], "C": []}
    for m in re.finditer(r"^\| D(\d) \| ([^|]+) \|([^|]*)\|([^|]*)\|([^|]*)\|$", block, re.M):
        d, shared = int(m[1]), m[2].strip()
        topic = re.split(r" — ", shared)[0].strip()
        for t, build in zip("ABC", (m[3], m[4], m[5])):
            build = build.strip()
            if d == 6:
                title = "Integration: merge interfaces.py, CI green, everyone runs the baseline, tag v0.1"
            else:
                title = f"{topic} · build: {build}"
            out[t].append((d, title))
    return out


def track_rows(t: str) -> list[tuple[int, int, str, str]]:
    rows = []
    for m in re.finditer(rf"^\| {t}-W(\d+)-D(\d) \| ([^|]+) \| ([MSX/]+) \|", PLAN, re.M):
        tier = TIER[m[4].split("/")[0]]
        rows.append((int(m[1]), int(m[2]), m[3].strip(), tier))
    return rows


def main() -> None:
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    weeks = week_table()
    w1 = week1_rows()
    for t, meta in TRACKS.items():
        path = data_dir / f"track-{t.lower()}.json"
        existing = {}
        if path.exists():
            existing = {d["id"]: d for d in json.loads(path.read_text())["days"]}
        days = []
        plan = [(1, d, title, "Must") for d, title in w1[t]] + track_rows(t)
        for week, day, title, tier in plan:
            did = f"{t}-W{week}-D{day}"
            old = existing.get(did)
            if old and old.get("status") == "ready":
                days.append(old)
                continue
            entry = {
                "id": did, "track": t, "week": week, "day": day, "title": title, "tier": tier,
                "kind": "integration" if day == 6 else "build", "status": "planned",
            }
            if week == 1:
                entry["shared"] = True
            days.append(entry)
        assert len(days) == 78, (t, len(days))
        doc = {"track": t, **meta, "weeks": weeks, "days": days}
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        print(f"{path.name}: {len(days)} days, {sum(d['status'] == 'ready' for d in days)} ready")


if __name__ == "__main__":
    main()
