"""Validate every roadmap data file against the JSON schemas, plus content rules the schema can't express.

    .venv/bin/python roadmap/scripts/validate.py

Exits non-zero on any error. Warnings (e.g. explainer length) don't fail the run.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "schema"
DATA = ROOT / "data"

day_schema = json.loads((SCHEMA / "day.schema.json").read_text())
day2_schema = json.loads((SCHEMA / "day2.schema.json").read_text())
files_schema = json.loads((SCHEMA / "files.schema.json").read_text())
registry = Registry().with_resources([
    ("day.schema.json", Resource.from_contents(day_schema)),
    ("day2.schema.json", Resource.from_contents(day2_schema)),
    (day2_schema["$id"], Resource.from_contents(day2_schema)),
    (day_schema["$id"], Resource.from_contents(day_schema)),
    (files_schema["$id"], Resource.from_contents(files_schema)),
])

FILES = {
    "overview.json": "overview", "glossary.json": "glossary", "qa.json": "qa",
    "playbook.json": "playbook", "datasets.json": "datasets",
    "track-a.json": "track", "track-b.json": "track", "track-c.json": "track",
}

errors: list[str] = []
warnings: list[str] = []
docs: dict[str, dict] = {}

for name, kind in FILES.items():
    doc = json.loads((DATA / name).read_text())
    docs[name] = doc
    schema = {"$schema": files_schema["$schema"], "$ref": f"{files_schema['$id']}#/$defs/{kind}"}
    v = Draft202012Validator(schema, registry=registry)
    for e in sorted(v.iter_errors(doc), key=lambda e: list(e.path)):
        errors.append(f"{name} {'/'.join(map(str, e.absolute_path))}: {e.message[:200]}")

terms = {t["slug"] for t in docs["glossary.json"]["terms"]}
days = {}
for t in "abc":
    track = docs[f"track-{t}.json"]
    seen = set()
    for d in track["days"]:
        if d["id"] in seen:
            errors.append(f"duplicate day id {d['id']}")
        seen.add(d["id"])
        days[d["id"]] = d
        if d["id"] != f"{d['track']}-W{d['week']}-D{d['day']}" or d["track"] != t.upper():
            errors.append(f"{d['id']}: id doesn't match track/week/day")
        if (d["day"] == 6) != (d["kind"] == "integration"):
            errors.append(f"{d['id']}: day 6 must be the integration day")
    for w in sorted({d["week"] for d in track["days"]}):
        n = sum(1 for d in track["days"] if d["week"] == w)
        if n != 6:
            errors.append(f"track-{t}.json: week {w} has {n} days, expected 6")

TERM_RE = re.compile(r"\[\[([a-z0-9-]+)(?:\|[^\]]+)?\]\]")
DAY_RE = re.compile(r"\[day:([ABC]-W\d+-D\d)\]")


CODE_KEYS = {"code", "full", "cmd", "expect"}  # shown verbatim, never parsed for links


def walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in CODE_KEYS:
                yield from walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_strings(v)


for name, doc in docs.items():
    for s in walk_strings(doc):
        for slug in TERM_RE.findall(s):
            if slug not in terms:
                errors.append(f"{name}: unknown glossary term [[{slug}]]")
        for did in DAY_RE.findall(s):
            if did not in days:
                errors.append(f"{name}: link to unknown day {did}")

for g in docs["glossary.json"]["terms"]:
    if g.get("first") and g["first"] not in days:
        errors.append(f"glossary {g['slug']}: first-appears day {g['first']} doesn't exist")

ready = [d for d in days.values() if d["status"] == "ready"]
for d in ready:
    if d.get("format") == 2:
        mins = sum(st["minutes"] for st in d["steps"])
        if mins > 60:
            errors.append(f"{d['id']}: steps add up to {mins} min > 60")
        if d["time"]["learn_min"] + d["time"]["build_min"] > 60:
            errors.append(f"{d['id']}: learn + build > 60 min")
        keys = [st["key"] for st in d["steps"]]
        if len(keys) != len(set(keys)):
            errors.append(f"{d['id']}: duplicate step keys")
        if "check" not in keys:
            errors.append(f"{d['id']}: no check step")
        for side in ("needs", "unblocks"):
            for dep in d["deps"].get(side, []):
                if dep["id"] not in days:
                    errors.append(f"{d['id']}: dependency on unknown day {dep['id']}")
        continue
    tm = d["time"]
    if tm["learn_min"] + tm["build_min"] > 60:
        errors.append(f"{d['id']}: learn {tm['learn_min']} + build {tm['build_min']} > 60 min")
    if d["resource"]["minutes"] > tm["learn_min"]:
        warnings.append(f"{d['id']}: resource ({d['resource']['minutes']} min) is longer than the learning slot")
    if d["kind"] == "build":
        if tm["build_min"] > 40:
            errors.append(f"{d['id']}: build_min {tm['build_min']} > 40 on a build day")
        task_min = sum(x["minutes"] for x in d["implementation"]["tasks"])
        if task_min > tm["build_min"]:
            errors.append(f"{d['id']}: build tasks add up to {task_min} min > build_min {tm['build_min']}")
        if task_min > 40:
            errors.append(f"{d['id']}: build tasks add up to {task_min} min > 40")
        words = len(re.findall(r"\w+", d["explainer"]))
        if not 150 <= words <= 450:
            warnings.append(f"{d['id']}: explainer is {words} words (target 150–450)")
        kinds = {c.get("kind") for c in d["check"]}
        if not {"why", "what-breaks"} <= kinds:
            errors.append(f"{d['id']}: check questions need at least one 'why' and one 'what-breaks'")
        ids = [x["id"] for x in d["implementation"]["tasks"]]
        if len(ids) != len(set(ids)):
            errors.append(f"{d['id']}: duplicate task ids")
    for side in ("needs", "unblocks"):
        for dep in d["deps"].get(side, []):
            if dep["id"] not in days:
                errors.append(f"{d['id']}: dependency on unknown day {dep['id']}")
    expected_branch = f"{d['track'].lower()}/w{d['week']}d{d['day']}-"
    if not d["git"]["branch"].startswith(expected_branch):
        errors.append(f"{d['id']}: branch should start with {expected_branch}")

print(f"days: {len(days)} ({len(ready)} ready) · glossary terms: {len(terms)} · Q&A: {len(docs['qa.json']['questions'])}")
for w in warnings:
    print("warn:", w)
for e in errors:
    print("ERROR:", e)
print("OK" if not errors else f"{len(errors)} error(s)")
sys.exit(1 if errors else 0)
