# Charts

Every chart is drawn from results files only: `python -m folio.bench.plots results/charts/spec.json`
rebuilds all of them. To add a chart, add an entry to `spec.json` and rerun.

- **progression**: throughput and TTFT p99 for each stage of the project, one bar each.
- **latency_vs_rate**: TTFT p99 against request rate, one line per sweep folder.

Each chart is saved as PNG (for the README) and SVG (sharp at any size).
