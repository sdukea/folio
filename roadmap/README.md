# Folio roadmap site

The team's learning roadmap: the Project Bible plus three 78-day tracks (13 weeks × 6 days, 1 hour a day).

- `index.html`: page shell and styles. It's authored without `<!doctype>`/`<head>` because the claude.ai artifact host adds them; `scripts/serve.py` (and the Pages workflow) wrap it.
- `app.js`: the renderer (routing, day cards, checkboxes, progress, search, export/import). It holds no content.
- `data/*.json`: all content. Day entries follow `schema/day.schema.json`; the other files follow `schema/files.schema.json`.
- `PLAN.md`: the approved plan with all 234 day titles.

```bash
python3 roadmap/scripts/serve.py              # preview at http://localhost:8765
.venv/bin/python roadmap/scripts/validate.py  # schema + content rules (needs jsonschema)
python3 roadmap/scripts/build_stubs.py        # re-sync outline days from PLAN.md; never touches "ready" days
```

Progress (checkboxes, completed days, the team start date) is saved in each browser's localStorage under `folio-roadmap-v1`. Use the Progress page to copy it between browsers.
