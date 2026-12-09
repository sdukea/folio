# Folio roadmap site

The team's learning roadmap: the Project Bible plus three 48-day tracks (8 weeks × 6 days, 1 hour a day).

- `index.html`: page shell and styles. It's authored without `<!doctype>`/`<head>` because the claude.ai artifact host adds them; `scripts/serve.py` (and the Pages workflow) wrap it.
- `app.js`: the renderer (routing, day cards, checkboxes, progress, search, export/import). It holds no content.
- `data/*.json`: all content. Day entries follow `schema/day2.schema.json`; the other files follow `schema/files.schema.json`.
- `content/weekNN.py`: what each day page says (titles, explanations, which chunks of code to show). `scripts/build_days.py` combines it with the real code on the `reference` branch (one commit per day, marked with a `Day: A-W1-D1` trailer) and writes `data/track-*.json`.
- `PLAN.md`: the plan, with all 144 day titles.

```bash
python3 roadmap/scripts/serve.py              # preview at http://localhost:8765
.venv/bin/python roadmap/scripts/validate.py  # schema + content rules (needs jsonschema)
python3 roadmap/scripts/build_days.py --repo <checkout with the reference branch> --weeks 8   # rebuild one week's pages
```

Progress (checkboxes, completed days, the team start date) is saved in each browser's localStorage under `folio-roadmap-v1`. Use the Progress page to copy it between browsers.
