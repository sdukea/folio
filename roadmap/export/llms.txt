# Folio roadmap (plain-text export)

Folio is a 3-person, 8-week project: an LLM inference server built from scratch around Qwen2.5-0.5B. Three tracks of 48 days each (6 days a week, day 6 is integration day). This folder is a plain Markdown copy of the interactive roadmap, generated from `roadmap/data/` by `roadmap/scripts/export_md.py`, so any person or AI tool can read it without running JavaScript.

Terminal commands work on a Mac and in Git Bash on Windows; where they differ, both versions are shown.

Each link below has a rendered GitHub page and a raw text version (best for AI tools).

## Project-wide

- Overview (Project Bible): [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/overview.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/overview.md)
- Git & GitHub playbook: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/playbook.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/playbook.md)
- Glossary: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/glossary.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/glossary.md)
- Q&A bank: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/qa.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/qa.md)
- Datasets: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/datasets.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/datasets.md)

## Track A: Model & Quantization

Build Folio's own Qwen2 forward pass, the KV cache in contiguous and paged form, packed batching and INT8/INT4 KV quantization, and measure output quality.

- Track A summary (all 48 days): [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a.md)
- Week 1: Shared foundations: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a/week-01.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-01.md)
- Week 2: Parallel start on fakes: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a/week-02.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-02.md)
- Week 3: Full model · static batching · real streaming: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a/week-03.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-03.md)
- Week 4: KV cache · continuous batching · metrics: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a/week-04.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-04.md)
- Week 5: Packed batching + first integration: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a/week-05.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-05.md)
- Week 6: Paged memory: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a/week-06.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-06.md)
- Week 7: Memory budget: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a/week-07.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-07.md)
- Week 8: Quality, policies, energy, v1.0: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-a/week-08.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-08.md)

## Track B: Engine: scheduler & memory

Build the request lifecycle, the engine step loop, static then continuous batching, the block allocator, the memory budget with admission and preemption, and scheduling policies.

- Track B summary (all 48 days): [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b.md)
- Week 1: Shared foundations: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b/week-01.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-01.md)
- Week 2: Parallel start on fakes: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b/week-02.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-02.md)
- Week 3: Full model · static batching · real streaming: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b/week-03.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-03.md)
- Week 4: KV cache · continuous batching · metrics: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b/week-04.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-04.md)
- Week 5: Packed batching + first integration: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b/week-05.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-05.md)
- Week 6: Paged memory: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b/week-06.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-06.md)
- Week 7: Memory budget: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b/week-07.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-07.md)
- Week 8: Quality, policies, energy, v1.0: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-b/week-08.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-08.md)

## Track C: Serving & Evaluation

Build the repo and CI, the OpenAI-compatible streaming server, the async engine bridge, dataset loaders, the load generator, metrics, memory and energy measurement, and every chart.

- Track C summary (all 48 days): [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c.md)
- Week 1: Shared foundations: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c/week-01.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-01.md)
- Week 2: Parallel start on fakes: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c/week-02.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-02.md)
- Week 3: Full model · static batching · real streaming: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c/week-03.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-03.md)
- Week 4: KV cache · continuous batching · metrics: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c/week-04.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-04.md)
- Week 5: Packed batching + first integration: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c/week-05.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-05.md)
- Week 6: Paged memory: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c/week-06.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-06.md)
- Week 7: Memory budget: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c/week-07.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-07.md)
- Week 8: Quality, policies, energy, v1.0: [GitHub](https://github.com/sdukea/folio/blob/main/roadmap/export/track-c/week-08.md) · [raw](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-08.md)
