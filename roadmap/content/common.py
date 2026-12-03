"""Helpers shared by the weekly content files."""

LATEST = {"title": "Get the latest code", "cmd": "git switch main\ngit pull",
          "explain": "Moves you to `main` and downloads everything merged this week.",
          "expect": "Already up to date. (or a list of the files that changed)"}


def integration_day(did: str, title: str, goal: str, *, merge_note: str, teach: str, review: str,
                    milestone: str, tag: str | None = None, read: str | dict = "reuse",
                    model_tests: bool = True, extra_before: list[str] | None = None) -> dict:
    """A Saturday: merge the week, run everything, teach back, review, and (Track C) tag."""
    week = int(did.split("-")[1][1:])
    merge_cmds = [
        {"title": "See which pull requests are still open", "cmd": "gh pr list",
         "explain": "Lists this week's open PRs. Each one needs green CI and an approval before it can merge."},
        {"title": "Merge each approved pull request", "cmd": "gh pr merge <number> --squash --delete-branch",
         "explain": f"Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; "
                    f"`--delete-branch` cleans up. Merge in the order the PRs depend on each other. {merge_note}"},
        {**LATEST, "explain": "Downloads `main` with everyone's merged work."},
        {"title": "Reinstall", "cmd": 'uv pip install -e ".[dev]"',
         "explain": "Picks up any new dependencies added this week."},
        {"title": "Run every test", "cmd": "pytest -q" + ("\npytest -q -m model" if model_tests else ""),
         "explain": "All the fast tests" + (", then the tests that load the real model weights" if model_tests else "")
                    + ". Everything must pass on `main` before the teach-back.",
         "expect": "... passed"},
    ]
    steps = [{"key": "merge", "title": "Merge the week and test it together", "minutes": 20, "commands": merge_cmds,
              "md": milestone}]
    steps.append({"key": "teach", "title": "Teach-back call", "minutes": 20, "md": teach})
    steps.append({"key": "review", "title": "Review a teammate's work", "minutes": 10, "md": review})
    if tag:
        steps.append({"key": "tag", "title": "Tag the week", "minutes": 0, "commands": [
            {"title": "Tag the milestone", "cmd": f'git tag -a {tag} -m "Week {week} milestone"\ngit push origin {tag}',
             "explain": f"A tag is a permanent name for this exact commit. `{tag}` marks the end of Week {week}, so "
                        f"anyone can come back to it with `git switch --detach {tag}`."},
            {"title": "Create the GitHub release", "cmd": f'gh release create {tag} --title "Week {week}" --generate-notes',
             "explain": "Turns the tag into a release page that lists every PR merged this week."},
        ]})
    return {"id": did, "kind": "integration", "title": title, "goal": goal,
            "time": {"learn_min": 10, "build_min": 50},
            "before": (extra_before or []) + ["Every PR from this week is approved, or nearly. Bring your notes for the teach-back."],
            "start": [LATEST], "read": read, "extra_steps": steps, "check": "reuse"}
