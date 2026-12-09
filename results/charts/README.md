# Charts

Every chart is drawn from results files only: `python -m folio.bench.plots results/charts/spec.json`
rebuilds all of them. To add a chart, add an entry to `spec.json` and rerun.

- **progression**: throughput and TTFT p99 for each stage of the project, one bar each.
- **latency_vs_rate**: TTFT p99 against request rate, one line per sweep folder.
- **memory**: max simultaneous users under each memory cap, paged next to reserved.
- **policies**: TTFT-SLO attainment against request rate, FCFS next to SJF (simulated or measured).
- **energy**: output tokens per joule at each load, FP16 next to INT8 KV.

Each chart is saved as PNG (for the README) and SVG (sharp at any size).
