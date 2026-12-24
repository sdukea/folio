#!/usr/bin/env python3
"""Export the roadmap to plain Markdown in roadmap/export/.

The roadmap site renders its pages with JavaScript, so AI tools and other
fetchers that only read a page's HTML see nothing. This writes the same
content as static Markdown that any tool can read from GitHub:

    export/README.md            index (start here)
    export/overview.md          the Project Bible
    export/playbook.md          the Git & GitHub playbook
    export/glossary.md, qa.md, datasets.md
    export/track-x.md           one track: weeks, milestones, every day's goal
    export/track-x/week-NN.md   every day of that week in full

Run from roadmap/:  python3 scripts/export_md.py
"""
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "export"
RAW = "https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export"
BLOB = "https://github.com/sdukea/folio/blob/main/roadmap/export"

GLOSS_RE = re.compile(r"\[\[([a-z0-9-]+)\|?([^\]]*)\]\]")


def text(s):
    """Turn [[slug|label]] glossary links into plain words."""
    return GLOSS_RE.sub(lambda m: m.group(2) or m.group(1).replace("-", " "), str(s or ""))


def fence(code, lang=""):
    code = str(code).rstrip("\n")
    ticks = "```"
    while ticks in code:
        ticks += "`"
    return f"{ticks}{lang}\n{code}\n{ticks}"


LANGS = {".py": "python", ".toml": "toml", ".yml": "yaml", ".yaml": "yaml", ".json": "json",
         ".sh": "bash", ".md": "markdown", ".ipynb": "json", ".js": "javascript", ".cfg": "ini"}


def lang_of(path):
    return LANGS.get(Path(path).suffix, "")


def cmd_block(n, c):
    out = [f"**{n}. {text(c['title'])}**", "", text(c.get("explain", ""))]
    if c.get("cmd"):
        if c.get("cmd_windows"):
            out += ["", "Mac:", "", fence(c["cmd"], "bash"), "",
                    f"Windows ({c.get('shell_windows', 'Git Bash')}):", "", fence(c["cmd_windows"], "bash")]
        else:
            out += ["", fence(c["cmd"], "bash")]
    if c.get("expect"):
        out += ["", "You should see:", "", fence(c["expect"])]
    return "\n".join(out) + "\n"


def file_block(f, i, n):
    if f["action"] == "generate":
        return (f"#### File {i} of {n} (generated): `{f['path']}`\n\n{text(f['purpose'])}\n\n"
                f"{fence(f['generated_by'], 'bash')}\n")
    action = "new file" if f["action"] == "create" else "edit this file"
    out = [f"#### File {i} of {n} ({action}): `{f['path']}`", "", text(f["purpose"]), ""]
    for j, c in enumerate(f["chunks"], 1):
        a, b = c["lines"]
        out += [f"**{j}. {text(c['title'])}** (lines {a}–{b})", "", fence(c["code"], lang_of(f["path"])), ""]
        out += [f"- {text(e)}" for e in c["explain"]] + [""]
    return "\n".join(out)


def day_md(d):
    t = d["time"]
    out = [f"## {d['id']}: {text(d['title'])}", "",
           f"Week {d['week']}, day {d['day']} · {d['tier']} · learn {t['learn_min']} min, build {t['build_min']} min", "",
           f"**Today's goal:** {text(d['goal'])}", "", "### Before you start", ""]
    out += [f"- {text(b)}" for b in d["before"]] + [""]
    out += [cmd_block(i, c) for i, c in enumerate(d["start"], 1)]
    for n, st in enumerate(d["steps"], 1):
        mins = f" ({st['minutes']} min)" if st.get("minutes") else ""
        out += [f"### Step {n}: {text(st['title'])}{mins}", ""]
        if st.get("md"):
            out += [text(st["md"]), ""]
        if st.get("resource"):
            r = st["resource"]
            out += [f"Read: [{r['title']}]({r['url']}) by {r['author']} ({r['type']}, checked {r['verified']})", "",
                    text(r["what"]), "", "Look for:", ""]
            out += [f"- {text(x)}" for x in r["look_for"]] + [""]
        for key in ("prep",):
            if st.get(key):
                out += [cmd_block(i, c) for i, c in enumerate(st[key], 1)]
        if st.get("files"):
            nf = len(st["files"])
            out += [file_block(f, i, nf) for i, f in enumerate(st["files"], 1)]
        for key in ("run", "commands"):
            if st.get(key):
                out += [cmd_block(i, c) for i, c in enumerate(st[key], 1)]
        if st.get("after"):
            out += [text(st["after"]), ""]
        if st.get("questions"):
            for q in st["questions"]:
                label = f"[{q['label']}] " if q.get("label") else ""
                out += [f"**Q: {label}{text(q['q'])}**", "", text(q["a"]), ""]
    needs = [f"{x['id']} ({text(x.get('note', ''))})" if x.get("note") else x["id"] for x in d["deps"].get("needs", [])]
    unb = [f"{x['id']} ({text(x.get('note', ''))})" if x.get("note") else x["id"] for x in d["deps"].get("unblocks", [])]
    if needs:
        out += [f"Needs: {', '.join(needs)}", ""]
    if unb:
        out += [f"Unblocks: {', '.join(unb)}", ""]
    return "\n".join(out)


def write(rel, body):
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body.rstrip() + "\n")


def sections_md(title, sections):
    out = [f"# {title}", ""]
    for s in sections:
        out += [f"## {s['title']}", ""]
        if s.get("status", "ready") == "ready":
            out += [text(s.get("md", "")), ""]
            for f in s.get("files", []) or []:
                out += [f"`{f.get('path', '')}`", "", fence(f["code"], lang_of(f.get("path", ""))), ""]
        else:
            out += [text(s.get("summary", "")), ""]
    return "\n".join(out)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    tracks = {t: json.load(open(DATA / f"track-{t}.json")) for t in "abc"}
    ov = json.load(open(DATA / "overview.json"))
    pb = json.load(open(DATA / "playbook.json"))
    gl = json.load(open(DATA / "glossary.json"))
    qa = json.load(open(DATA / "qa.json"))
    ds = json.load(open(DATA / "datasets.json"))

    # SVG diagrams in the overview are drawings, not text: drop them.
    for s in ov["sections"]:
        s["files"] = [f for f in s.get("files", []) or [] if not str(f.get("path", "")).endswith(".svg")]
    write("overview.md", sections_md(f"{ov['title']}: {text(ov.get('tagline', ''))}", ov["sections"]))
    write("playbook.md", sections_md("Git & GitHub playbook", pb["sections"]))

    g = ["# Glossary", ""]
    for t in sorted(gl["terms"], key=lambda x: x["term"].lower()):
        g += [f"## {t['term']}", "", text(t["def"]), ""]
        if t.get("first"):
            g += [f"First appears in {t['first']}.", ""]
    write("glossary.md", "\n".join(g))

    q = ["# Q&A bank", "", "Questions every team member should be able to answer, including about parts they didn't build.", ""]
    for topic in qa["topics"]:
        items = [x for x in qa["questions"] if x["topic"] == topic]
        if not items:
            continue
        q += [f"## {topic}", ""]
        for x in items:
            tr = ", ".join(x["tracks"])
            q += [f"### {text(x['q'])}", "", f"Tracks: {tr}" + (f" · covered in {', '.join(x['days'])}" if x.get("days") else ""), "", text(x["a"]), ""]
    write("qa.md", "\n".join(q))

    dd = ["# Datasets", "", text(ds["intro"]), ""]
    for d in ds["datasets"]:
        dd += [f"## {d['name']}", "", text(d["purpose"]), "", f"- Source: {d['url']}"]
        if d.get("size"):
            dd.append(f"- Size: {d['size']}")
        dd += [f"- Tier: {d.get('tier', '')}" + (" (gated)" if d.get("gated") else ""),
               f"- Fetch: {text(d['fetch'])}", f"- Fields: {', '.join(d['fields'])}",
               f"- Processed: {text(d['processed'])}",
               f"- Used on: {', '.join(d['days']) if d['days'] else 'not used in the 8-week plan'}", ""]
    write("datasets.md", "\n".join(dd))

    index = ["# Folio roadmap (plain-text export)", "",
             "Folio is a 3-person, 8-week project: an LLM inference server built from scratch around Qwen2.5-0.5B. "
             "Three tracks of 48 days each (6 days a week, day 6 is integration day). "
             "This folder is a plain Markdown copy of the interactive roadmap, generated from `roadmap/data/` by "
             "`roadmap/scripts/export_md.py`, so any person or AI tool can read it without running JavaScript.", "",
             "Terminal commands work on a Mac and in Git Bash on Windows; where they differ, both versions are shown.", "",
             "Each link below has a rendered GitHub page and a raw text version (best for AI tools).", "",
             "## Project-wide", ""]

    def link(rel, label):
        return f"- {label}: [GitHub]({BLOB}/{rel}) · [raw]({RAW}/{rel})"

    index += [link("overview.md", "Overview (Project Bible)"), link("playbook.md", "Git & GitHub playbook"),
              link("glossary.md", "Glossary"), link("qa.md", "Q&A bank"), link("datasets.md", "Datasets"), ""]

    for t, tr in tracks.items():
        T = t.upper()
        s = [f"# Track {T}: {tr['name']}", "", text(tr["summary"]), "",
             "Owns: " + ", ".join(f"`{o}`" for o in tr["owns"]), "", "## Weeks", ""]
        index += [f"## Track {T}: {tr['name']}", "", text(tr["summary"]), "", link(f"track-{t}.md", f"Track {T} summary (all 48 days)")]
        for w in tr["weeks"]:
            n = w["week"]
            days = [d for d in tr["days"] if d["week"] == n]
            s += [f"### Week {n}: {text(w['theme'])}", "", f"Milestone: {text(w['milestone'])}", "",
                  f"Full text: [week-{n:02d}.md]({RAW}/track-{t}/week-{n:02d}.md)", ""]
            s += [f"- **{d['id']}: {text(d['title'])}**. {text(d['goal'])}" for d in days] + [""]
            wk = [f"# Track {T}, week {n}: {text(w['theme'])}", "", f"Milestone: {text(w['milestone'])}", "",
                  "Days: " + ", ".join(f"{d['id']} {text(d['title'])}" for d in days), ""]
            wk += [day_md(d) for d in days]
            write(f"track-{t}/week-{n:02d}.md", "\n".join(wk))
            index.append(link(f"track-{t}/week-{n:02d}.md", f"Week {n}: {text(w['theme'])}"))
        write(f"track-{t}.md", "\n".join(s))
        index.append("")

    write("README.md", "\n".join(index))
    (OUT / "llms.txt").write_text((OUT / "README.md").read_text())
    files = sorted(OUT.rglob("*.*"))
    print(f"wrote {len(files)} files, {sum(f.stat().st_size for f in files) // 1024} KiB")


if __name__ == "__main__":
    main()
