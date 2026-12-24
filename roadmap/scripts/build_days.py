"""Build day pages (format 2) from the `reference` branch and the content files.

Every build day has one commit on the `reference` branch whose message ends with a
`Day: A-W1-D4` trailer. This script reads that commit's files and the matching entry in
roadmap/content/weekNN.py, and writes the day into roadmap/data/track-*.json.

It refuses to build a day if any line the commit adds isn't inside an explained chunk,
so every line of code on the site is explained.

    python3 roadmap/scripts/build_days.py --repo <path to a checkout with the reference branch> [--weeks 1 2]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONTENT = ROOT / "content"
REVIEWER = {"A": "B", "B": "C", "C": "A"}


# Windows developers use Git Bash, so bash commands run as they are. These are the only differences.
WINDOWS_SUBS = [
    ("source .venv/bin/activate", "source .venv/Scripts/activate"),
    ("--device mps", "--device cpu"),
]


def add_windows(day: dict) -> None:
    """Give a command a `cmd_windows` when the Mac version wouldn't work in Git Bash on Windows."""
    cmds = list(day["start"])
    for st in day["steps"]:
        for key in ("prep", "run", "commands"):
            cmds += st.get(key, [])
    for c in cmds:
        win = c.get("cmd", "")
        for mac_text, win_text in WINDOWS_SUBS:
            win = win.replace(mac_text, win_text)
        if win != c.get("cmd", "") and "cmd_windows" not in c:
            c["cmd_windows"] = win


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def day_commits(repo: Path, branch: str) -> dict[str, str]:
    out = git(repo, "log", branch, "--format=%H%x00%B%x01")
    commits = {}
    for rec in out.split("\x01"):
        if "\x00" not in rec:
            continue
        sha, body = rec.strip().split("\x00", 1)
        m = re.search(r"^Day: ([ABC]-W\d+-D\d)$", body, re.M)
        if m:
            if m.group(1) in commits:
                raise SystemExit(f"two commits for {m.group(1)}")
            commits[m.group(1)] = sha
    return commits


def changed_files(repo: Path, sha: str) -> list[tuple[str, str]]:
    out = git(repo, "diff-tree", "--no-commit-id", "--name-status", "-r", "--root", sha)
    return [tuple(line.split("\t", 1)) for line in out.splitlines() if line]


def added_lines(repo: Path, sha: str, path: str) -> set[int]:
    """Line numbers (in the new file) that this commit added or changed."""
    out = git(repo, "show", "--format=", "--unified=0", sha, "--", path)
    lines, cur = set(), None
    for line in out.splitlines():
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
        if m:
            start, count = int(m.group(1)), int(m.group(2) or 1)
            lines |= set(range(start, start + count))
    return lines


def find_line(lines: list[str], text: str, start: int) -> int:
    """First line at or after `start` containing `text` ("=text" means the whole line equals it)."""
    exact = text.startswith("=")
    for i in range(start, len(lines)):
        if (lines[i].strip() == text[1:]) if exact else (text in lines[i]):
            return i
    raise ValueError(f"can't find {text!r} after line {start + 1}")


def build_chunks(path: str, lines: list[str], specs: list, must_cover: set[int]) -> list[dict]:
    """specs: (start_text, end_text_or_None, title, [explanations]). Returns chunks with 1-based lines."""
    spans, pos = [], 0
    for k, (start_text, end_text, title, explain) in enumerate(specs):
        back = 0
        if start_text and re.search(r"\^\d+$", start_text):  # "class X:^1" = start one line above
            start_text, back = start_text.rsplit("^", 1)[0], int(start_text.rsplit("^", 1)[1])
        a = (find_line(lines, start_text, pos + back) - back) if start_text else pos
        if end_text == ".":  # a one-line chunk
            b = a
        elif end_text:
            b = find_line(lines, end_text, a + 1)
        else:
            nxt = specs[k + 1][0] if k + 1 < len(specs) else None
            nback = 0
            if nxt and re.search(r"\^\d+$", nxt):
                nxt, nback = nxt.rsplit("^", 1)[0], int(nxt.rsplit("^", 1)[1])
            b = (find_line(lines, nxt, a + 1 + nback) - 1 - nback) if nxt else len(lines) - 1
            while b > a and not lines[b].strip():
                b -= 1
        spans.append((a, b, title, explain))
        pos = b + 1
    covered = set()
    for a, b, *_ in spans:
        covered |= set(range(a + 1, b + 2))
    missing = sorted(n for n in must_cover if n not in covered and lines[n - 1].strip())
    if missing:
        raise SystemExit(f"{path}: lines {missing[:12]} are added but not in any explained chunk")
    return [{"title": t, "lines": [a + 1, b + 1], "code": "\n".join(lines[a : b + 1]), "explain": e}
            for a, b, t, e in spans]


def status_entries(repo: Path, sha: str, files: list[tuple[str, str]], extra: list[str]) -> tuple[list[str], list[str]]:
    """(modified paths, untracked entries) exactly as `git status` shows them: a new folder is one line."""
    before = set(git(repo, "ls-tree", "-r", "--name-only", f"{sha}^").splitlines()) if has_parent(repo, sha) else set()
    dirs_before = {"."}
    for p in before:
        parts = Path(p).parts
        for i in range(1, len(parts)):
            dirs_before.add(str(Path(*parts[:i])))
    modified, new = [], set()
    paths = [(st, p) for st, p in files] + [("A", e) for e in extra]
    for status, path in paths:
        if status.startswith("M"):
            modified.append(path)
            continue
        parts = Path(path).parts
        shown = path
        for i in range(1, len(parts)):
            if str(Path(*parts[:i])) not in dirs_before:
                shown = str(Path(*parts[:i])) + "/"
                break
        new.add(shown)
    return sorted(modified), sorted(new)


def status_text(modified: list[str], new: list[str]) -> str:
    out = []
    if modified:
        out.append("Changes not staged for commit:")
        out += [f"  modified:   {p}" for p in modified]
    if new:
        out.append("Untracked files:")
        out += [f"  {p}" for p in new]
    return "\n".join(out)


def has_parent(repo: Path, sha: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "-q", "--verify", f"{sha}^"],
                          capture_output=True).returncode == 0


def load_content(week: int) -> dict:
    path = CONTENT / f"week{week:02d}.py"
    spec = importlib.util.spec_from_file_location(f"week{week:02d}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(CONTENT))
    spec.loader.exec_module(mod)
    return {d["id"]: d for d in mod.DAYS}


def reuse_read(old: dict | None) -> dict:
    if old and old.get("format") == 2:
        return next(st["resource"] for st in old["steps"] if st["key"] == "read")
    r = old["resource"]
    return {"title": r["title"], "author": r["author"], "type": r["type"], "url": r["url"],
            "minutes": r["minutes"], "what": r["locator"], "look_for": r["focus"],
            "verified": r["verified"]["date"]}


def reuse_check(old: dict | None) -> list[dict]:
    if old and old.get("format") == 2:
        return next(st["questions"] for st in old["steps"] if st["key"] == "check")
    qs = [{"q": c["q"], "a": c["a"]} for c in old["check"]]
    qs += [{"label": "Interview", "q": c["q"], "a": c["a"]} for c in old.get("interview", [])[:1]]
    return qs


def build_day(repo: Path, sha: str | None, c: dict, old: dict | None) -> dict:
    did = c["id"]
    track, week, dnum = did[0], int(did.split("-")[1][1:]), int(did[-1])
    branch = c.get("branch") or (old or {}).get("git", {}).get("branch") or f"{track.lower()}/w{week}d{dnum}-work"
    notes = f"notes/{track.lower()}/W{week}D{dnum}.md"
    day = {
        "format": 2, "id": did, "track": track, "week": week, "day": dnum,
        "title": c["title"], "tier": c.get("tier", (old or {}).get("tier", "Must")),
        "kind": c.get("kind", "build"), "status": "ready",
        "time": c["time"], "goal": c["goal"], "before": c["before"],
        "start": [
            {"title": "Get the latest code", "cmd": "git switch main\ngit pull",
             "explain": "Moves you to `main` and downloads everything your teammates merged since yesterday.",
             "expect": "Already up to date. (or a list of the files that changed)"},
            {"title": "Create today's branch", "cmd": f"git switch -c {branch}",
             "explain": "Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.",
             "expect": f"Switched to a new branch '{branch}'"},
        ],
        "steps": [],
        "deps": c.get("deps", (old or {}).get("deps", {"needs": [], "unblocks": []})),
    }
    if "start" in c:
        day["start"] = c["start"]
    steps = day["steps"]
    if c.get("understand"):
        md = c["understand"]
        if md == "reuse":
            md = old["explainer"] if old.get("format") != 2 else next(
                st["md"] for st in old["steps"] if st["key"] == "understand")
        for old_text, new_text in c.get("understand_fix", []):  # small corrections to reused text
            if new_text in md:  # already applied on an earlier build (new_text may contain old_text)
                continue
            if old_text in md:
                md = md.replace(old_text, new_text)
            else:
                raise SystemExit(f"{did}: understand_fix text not found: {old_text[:60]!r}")
        steps.append({"key": "understand", "title": "Understand the idea", "minutes": c["understand_min"], "md": md})
    if c.get("read"):
        read = reuse_read(old) if c["read"] == "reuse" else c["read"]
        if c.get("read_minutes"):
            read = {**read, "minutes": c["read_minutes"]}
        steps.append({"key": "read", "title": "Read", "minutes": read["minutes"], "resource": read})
    files_by_step: dict[str, list] = {}
    if sha:
        files = changed_files(repo, sha)
        spec_paths = set(c["files"])
        commit_paths = {p for _, p in files}
        if spec_paths != commit_paths:
            raise SystemExit(f"{did}: content files {sorted(spec_paths)} != commit files {sorted(commit_paths)}")
        for status, path in files:
            fs = c["files"][path]
            if fs.get("generated"):  # binary or machine-written (charts, calibration): show the command
                entry = {"path": path, "action": "generate", "purpose": fs["purpose"], "chunks": [], "full": "",
                         "generated_by": fs["generated"]}
                files_by_step.setdefault(fs.get("step", "code"), []).append(entry)
                continue
            text = git(repo, "show", f"{sha}:{path}")
            if fs.get("hidden"):  # created by a command on the page (e.g. empty __init__.py files)
                if text.strip():
                    raise SystemExit(f"{did}: hidden file {path} isn't empty")
                continue
            lines = text.splitlines()
            cover = set(range(1, len(lines) + 1)) if status.startswith("A") else added_lines(repo, sha, path)
            chunks = build_chunks(f"{did} {path}", lines, fs["chunks"], cover)
            entry = {"path": path, "action": "create" if status.startswith("A") else "edit",
                     "purpose": fs["purpose"], "chunks": chunks, "full": text}
            files_by_step.setdefault(fs.get("step", "code"), []).append(entry)
        order = [p for _, p in files]
    for key, title in (("code", "Write the code"), ("test", "Test it")):
        if key in files_by_step or c.get(f"{key}_prep") or c.get(f"{key}_run"):
            st = {"key": key, "title": c.get(f"{key}_title", title), "minutes": c[f"{key}_min"]}
            if c.get(f"{key}_intro"):
                st["md"] = c[f"{key}_intro"]
            if c.get(f"{key}_prep"):
                st["prep"] = c[f"{key}_prep"]
            if key in files_by_step:
                st["files"] = files_by_step[key]
            if c.get(f"{key}_run"):
                st["run"] = c[f"{key}_run"]
            steps.append(st)
    for extra in c.get("extra_steps", []):
        steps.append(extra)
    if sha:
        extra = list(c.get("extra_paths", []))
        modified, new = status_entries(repo, sha, files, extra)
        if c.get("notes"):  # notes/ isn't on the reference branch; it exists on main after Day 1
            new = sorted(set(new) | {notes if dnum > 1 or week > 1 else "notes/"})
        status = status_text(modified, new)
        add_targets = c.get("add_targets") or modified + [n.rstrip("/") for n in new]
        subject = git(repo, "log", "-1", "--format=%s", sha).strip()
        ship = []
        if c.get("notes"):
            ship.append({"title": "Write your notes", "cmd": "", "explain": f"In `{notes}`: {c['notes']}"})
        ship += [
            {"title": "Check what changed", "cmd": "git status",
             "explain": "Lists what you changed. New folders show as one line ending in `/`.", "expect": status},
            {"title": "Stage the files", "cmd": "git add " + " ".join(add_targets),
             "explain": "Tells Git which files go into the next commit."},
            {"title": "Commit", "cmd": f'git commit -m "{subject}"',
             "explain": "Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does."},
            {"title": "Push", "cmd": f"git push -u origin {branch}",
             "explain": "Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`."},
            {"title": "Open the pull request",
             "cmd": f'gh pr create --title "{c.get("pr_title", subject + f" ({did})")}" --body "{c["pr_body"]}"',
             "explain": f"Opens a PR into `main`. GitHub asks your reviewer (Developer {REVIEWER[track]}) automatically from CODEOWNERS, and CI starts.",
             "expect": "https://github.com/sdukea/folio/pull/<number>"},
        ]
        steps.append({"key": "ship", "title": "Save and share your work", "minutes": c["ship_min"], "commands": ship,
                      "after": c.get("after", "When CI is green and your reviewer approves, click **Squash and merge** on the PR page.")})
    if c.get("check"):
        qs = reuse_check(old) if c["check"] == "reuse" else c["check"]
        steps.append({"key": "check", "title": "Check yourself", "minutes": 0, "questions": qs})
    total_learn = sum(s["minutes"] for s in steps if s["key"] in ("understand", "read"))
    total_build = sum(s["minutes"] for s in steps) - total_learn
    if total_learn + total_build > 60:
        raise SystemExit(f"{did}: steps add up to {total_learn + total_build} min")
    add_windows(day)
    return day


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--branch", default="reference")
    ap.add_argument("--weeks", type=int, nargs="*")
    args = ap.parse_args()
    commits = day_commits(args.repo, args.branch)
    weeks = args.weeks or sorted(int(p.stem[4:]) for p in CONTENT.glob("week*.py"))
    tracks = {t: json.loads((DATA / f"track-{t}.json").read_text()) for t in "abc"}
    built = 0
    for w in weeks:
        for did, c in load_content(w).items():
            t = did[0].lower()
            days = tracks[t]["days"]
            idx = next((i for i, d in enumerate(days) if d["id"] == did), None)
            old = days[idx] if idx is not None else None
            sha = commits.get(did)
            if c.get("kind", "build") == "build" and not sha:
                raise SystemExit(f"{did}: no commit with 'Day: {did}' on {args.branch}")
            new = build_day(args.repo, sha, c, old)
            if idx is None:
                days.append(new)
            else:
                days[idx] = new
            built += 1
    for t, doc in tracks.items():
        doc["days"].sort(key=lambda d: (d["week"], d["day"]))
        (DATA / f"track-{t}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(f"built {built} days")


if __name__ == "__main__":
    main()
