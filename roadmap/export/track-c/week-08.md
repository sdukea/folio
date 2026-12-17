# Track C, week 8: Quality, policies, energy, v1.0

Milestone: **v1.0**: perplexity through the cache, INT4 and calibrated key scales, the quality table; FCFS vs SJF with SLO attainment; GPU energy; the v1.0 README, design notes, demo and Q&A

Days: C-W8-D1 GPU energy per run: idle baseline, net energy, tokens per joule, C-W8-D2 Energy runs: FP16 vs INT8 at four loads, and the chart, C-W8-D3 The v1.0 README: every result, labelled, and how to run it, C-W8-D4 A five-minute demo script, and resume bullets, C-W8-D5 Track C's questions and answers, and the full rehearsal, C-W8-D6 Final integration: v1.0

## C-W8-D1: GPU energy per run: idle baseline, net energy, tokens per joule

Week 8, day 1 · Must · learn 25 min, build 34 min

**Today's goal:** Measure what a benchmark run costs in energy from the GPU's own counter, separate idle power from the work, and record tokens per joule in every results file.

### Before you start

- Week 7 is merged and tagged v0.7.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w8d1-work
```

You should see:

```
Switched to a new branch 'c/w8d1-work'
```

### Step 1: Understand the idea (10 min)

**Power and energy.** Power is a rate (watts = joules per second); energy is the total (joules). What matters for "how many tokens does this electricity buy?" is energy: **tokens per joule**.

**The GPU keeps a meter.** NVML, the library behind `nvidia-smi`, has a counter of the energy the GPU has used since the driver loaded, in millijoules (Volta GPUs and newer; the T4 has it). Read it before and after a run: the difference is the run's energy, exactly, with no sampling.

```
energy_j     = counter_after − counter_before
avg_power_w  = energy_j / duration_s
tokens_per_j = output_tokens / energy_j
```

**Idle power.** A GPU draws power while doing nothing (tens of watts on a T4). So a run's energy has two parts:

```
total = idle_w × duration + what the work added
net   = total − idle_w × duration
```

Total tokens/J is what the electricity bill sees; **net tokens/J** compares configurations more fairly when runs take different times. Idle power is measured once per run command, with the server up and no requests: read the counter, sleep 5 s, read again. Net energy can come out slightly negative with noise; it's clamped at 0 and net tokens/J becomes `None` rather than a nonsense number.

**Granularity** (today's reading). Energy per *run*, at steady load, is what represents a deployment. Per request is hard (requests overlap in a batch), so Folio reports per run and divides by tokens.

**Where it plugs in.**
- `folio/bench/energy.py`: the meter (`NvmlEnergyMeter`, and `nvml_meter()` which returns `None` anywhere without NVML), `idle_power` and `energy_summary`.
- `run.py --energy`: refuses to start without NVML (silently measuring nothing would be worse); measures idle once; reads the counter around each repeat.
- Results files get `summary.energy`; aggregates include the energy metrics only when every repeat measured them.
- `pip install -e ".[energy]"` adds `nvidia-ml-py`, so laptops don't need it.

**Testable without a GPU.** The meter is a one-method protocol (`joules()`), and `idle_power` takes `sleep` and `clock` arguments, so tests use a fake meter and a fake clock.

### Step 2: Read (15 min)

Read: [The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization](https://arxiv.org/abs/2505.06371) by Jae-Won Chung et al. (paper, checked 2026-11-29)

Sections 2.2 "Representing Real-World Deployments" and 2.3 "Energy Measurement at the Right Granularity", and 3.1 "Benchmark Flow".

Look for:

- Why a steady-state window represents deployment.
- Run vs request vs token granularity.
- The benchmark's measurement flow.

### Step 3: Write the code (18 min)

#### File 1 of 5 (new file): `folio/bench/energy.py`

The meter and the arithmetic.

**1. The idea** (lines 1–21)

```python
"""GPU energy per run: joules, average power and tokens per joule.

NVML, the library behind nvidia-smi, keeps a counter of the energy the GPU has used since the
driver loaded, in millijoules. Reading it before and after a run gives the run's energy
exactly, with no sampling. It exists on Volta GPUs and newer (the T4 is Turing: it has it).
Anywhere else nvml_meter() returns None and results have no energy section.

A GPU draws power even when it does nothing, so a run's energy has two parts:

    total energy = idle power x duration + what the work added
    net energy   = total energy - idle power x duration

tokens/J uses the total (what the electricity bill sees); net tokens/J uses only what the
work added, which compares configurations more fairly when runs take different times.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol
```

- The NVML counter, idle power, and total vs net, in the module's docstring.

**2. `EnergyMeter`** (lines 24–27)

```python
class EnergyMeter(Protocol):
    def joules(self) -> float:
        """Energy used since some fixed moment. Only differences between readings matter."""
        ...
```

- Anything with `joules()`: the real meter, or a fake in tests.

**3. `NvmlEnergyMeter`** (lines 30–40)

```python
class NvmlEnergyMeter:
    def __init__(self, index: int = 0) -> None:
        import pynvml  # from the nvidia-ml-py package: pip install -e ".[energy]"

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.joules()  # fails here, not mid-run, if this GPU has no energy counter

    def joules(self) -> float:
        return self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle) / 1000  # mJ -> J
```

- `pynvml` is imported inside, so machines without it can still import this module.
- Reads the counter once at construction: a GPU without one fails here, not halfway through a run.
- Millijoules → joules.

**4. `nvml_meter`** (lines 43–48)

```python
def nvml_meter(index: int = 0) -> NvmlEnergyMeter | None:
    """The GPU's energy counter, or None (no NVIDIA GPU, no driver, or no nvidia-ml-py)."""
    try:
        return NvmlEnergyMeter(index)
    except Exception:
        return None
```

- `None` on any failure: no GPU, no driver, no package.

**5. `idle_power`** (lines 51–60)

```python
def idle_power(
    meter: EnergyMeter,
    seconds: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> float:
    """Watts drawn while nothing runs: measure it with the server up and no requests."""
    j0, t0 = meter.joules(), clock()
    sleep(seconds)
    return (meter.joules() - j0) / (clock() - t0)
```

- Counter, sleep, counter: watts. `sleep` and `clock` are arguments so tests can fake time.

**6. `energy_summary`** (lines 63–72)

```python
def energy_summary(joules: float, duration_s: float, idle_w: float, output_tokens: int) -> dict:
    net = max(0.0, joules - idle_w * duration_s)  # can't go below zero, even with noisy idle
    return {
        "energy_j": joules,
        "avg_power_w": joules / duration_s if duration_s > 0 else 0.0,
        "idle_w": idle_w,
        "net_energy_j": net,
        "tokens_per_j": output_tokens / joules if joules > 0 else 0.0,
        "net_tokens_per_j": output_tokens / net if net > 0 else None,
    }
```

- Net energy is clamped at 0; net tokens/J is `None` rather than infinite or negative.
- Guards against division by zero for empty runs.

#### File 2 of 5 (edit this file): `folio/bench/results.py`

Energy in the results file.

**1. Parameter** (lines 26–26)

```python
    energy: dict | None = None,
```

- Optional: most runs don't measure energy.

**2. Stored** (lines 37–38)

```python
    if energy:  # from folio/bench/energy.py, when the GPU has an energy counter
        summary["energy"] = energy
```

- Under `summary.energy`, next to the latency numbers.

#### File 3 of 5 (edit this file): `folio/bench/run.py`

`--energy`.

**1. Import** (lines 17–17)

```python
from folio.bench.energy import energy_summary, idle_power, nvml_meter
```

- The three functions.

**2. The flag** (lines 42–42)

```python
    ap.add_argument("--energy", action="store_true", help="GPU energy via NVML (T4)")
```

- Off by default.

**3. Before the repeats** (lines 73–76)

```python
    meter = nvml_meter() if args.energy else None
    if args.energy and meter is None:
        raise SystemExit("--energy needs an NVIDIA GPU with NVML: pip install -e '.[energy]'")
    idle_w = idle_power(meter) if meter else None  # once, before any request
```

- No NVML with `--energy`: stop with a clear message.
- Idle power once, before any request.

**4. Around each repeat** (lines 80–80)

```python
        j0 = meter.joules() if meter else 0.0
```

- The counter before the run…

**5. ** (lines 84–87)

```python
        energy = None
        if meter:
            tokens = sum(r.output_tokens for r in records if r.ok)
            energy = energy_summary(meter.joules() - j0, duration, idle_w, tokens)
```

- …and after: energy, with tokens from the requests that succeeded.

**6. Saved** (lines 91–93)

```python
            write_results(
                name, config, records, duration, workload, args.out_dir, memory, slo, energy
            )
```

- Energy is passed with everything else.

#### File 4 of 5 (edit this file): `folio/bench/stats.py`

Energy across repeats.

**1. The metrics** (lines 16–16)

```python
ENERGY = ["energy.tokens_per_j", "energy.net_tokens_per_j", "energy.avg_power_w"]
```

- Tokens per joule, net tokens per joule, average power.

**2. Aggregated** (lines 51–52)

```python
    measured_energy = all("energy" in d["summary"] for d in docs)
    for m in HEADLINE + (ENERGY if measured_energy else []):
```

- Only if every repeat measured energy: a mean over some repeats would mislead.

#### File 5 of 5 (edit this file): `pyproject.toml`

An optional extra.

**1. `[energy]`** (lines 27–27)

```toml
energy = ["nvidia-ml-py"]  # GPU energy counters (C-W8-D1); NVIDIA GPUs only
```

- `pip install -e ".[energy]"` on the T4; laptops and CI don't need it.

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/bench/test_energy.py`

Energy without a GPU.

**1. Imports** (lines 1–14)

```python
import json
import sys

import httpx
import pytest

from folio.bench import run as run_module
from folio.bench.energy import energy_summary, idle_power, nvml_meter
from folio.bench.metrics import RequestRecord
from folio.bench.results import read_results, write_results
from folio.bench.run import parse_args, run
from folio.bench.stats import aggregate_repeats
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine
```

- The run command, results and aggregates, and the fake server.

**2. A fake meter** (lines 17–24)

```python
class FakeMeter:
    """A counter that gains `watts` joules per second of a fake clock."""

    def __init__(self, watts: float) -> None:
        self.watts, self.t = watts, 0.0

    def joules(self) -> float:
        return 1_000.0 + self.watts * self.t  # the starting value doesn't matter
```

- Joules grow with a fake clock at a chosen wattage.

**3. Idle power** (lines 27–33)

```python
def test_idle_power():
    meter = FakeMeter(watts=10.0)

    def sleep(seconds: float) -> None:
        meter.t += seconds

    assert idle_power(meter, 5.0, sleep=sleep, clock=lambda: meter.t) == pytest.approx(10.0)
```

- 10 W for 5 fake seconds measures 10 W.

**4. The worked example** (lines 36–42)

```python
def test_energy_summary_example():
    # 600 J in 20 s with a 10 W idle draw, 3,000 tokens
    e = energy_summary(600.0, 20.0, 10.0, 3_000)
    assert e["avg_power_w"] == 30.0
    assert e["net_energy_j"] == 400.0  # 600 - 10 W x 20 s
    assert e["tokens_per_j"] == 5.0
    assert e["net_tokens_per_j"] == 7.5
```

- 600 J, 20 s, 10 W idle, 3,000 tokens: 30 W, 400 J net, 5 and 7.5 tokens/J.

**5. Noise** (lines 45–47)

```python
def test_net_never_negative():
    e = energy_summary(150.0, 20.0, 10.0, 100)  # less than idle x duration: noise
    assert e["net_energy_j"] == 0.0 and e["net_tokens_per_j"] is None
```

- Below idle × duration: 0 J net and `None`.

**6. No NVML** (lines 50–52)

```python
def test_no_nvml_means_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)  # makes `import pynvml` fail
    assert nvml_meter() is None
```

- Making `import pynvml` fail gives `None`.

**7. ** (lines 55–68)

```python
def run_with_meter(tmp_path, monkeypatch, repeats: int):
    meter = FakeMeter(watts=0.0)  # joules stay flat: these runs take no fake time
    monkeypatch.setattr(run_module, "nvml_meter", lambda: meter)
    monkeypatch.setattr(run_module, "idle_power", lambda m: 0.0)
    real_summary = run_module.energy_summary
    monkeypatch.setattr(  # pretend each run used 50 J
        run_module, "energy_summary", lambda j, d, idle, tokens: real_summary(50.0, d, idle, tokens)
    )
    args = parse_args([
        "--name", "e", "--synthetic", "--n", "4", "--rate", "inf", "--warmup", "0",
        "--energy", "--repeats", str(repeats), "--out-dir", str(tmp_path),
    ])  # fmt: skip
    transport = httpx.ASGITransport(app=create_app(FakeEngine(delay_s=0), fake=True))
    return run(args, transport=transport)
```

- A real run against the fake server with a fake meter that reports 50 J.

**8. In the results** (lines 71–76)

```python
def test_run_records_energy(tmp_path, monkeypatch):
    doc = read_results(run_with_meter(tmp_path, monkeypatch, repeats=1))
    energy = doc["summary"]["energy"]
    assert energy["energy_j"] == 50.0
    tokens = doc["summary"]["output_tokens_per_s"] * doc["summary"]["duration_s"]
    assert energy["tokens_per_j"] == pytest.approx(tokens / 50.0)
```

- 50 J, and tokens/J from the run's own tokens.

**9. In aggregates** (lines 79–83)

```python
def test_repeats_aggregate_energy(tmp_path, monkeypatch):
    agg = run_with_meter(tmp_path, monkeypatch, repeats=2)
    metrics = json.loads(agg.read_text())["metrics"]
    assert metrics["energy.tokens_per_j"]["n"] == 2
    assert agg.name == "e-agg.json"
```

- Two repeats, two values.

**10. No GPU** (lines 86–90)

```python
def test_no_energy_flag_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module, "nvml_meter", lambda: None)
    args = parse_args(["--name", "x", "--synthetic", "--n", "1", "--energy"])
    with pytest.raises(SystemExit, match="NVML"):
        run(args, transport=httpx.ASGITransport(app=create_app(FakeEngine(), fake=True)))
```

- `--energy` stops with a message that names NVML.

**11. Unchanged** (lines 93–97)

```python
def test_aggregate_without_energy_unchanged(tmp_path):
    recs = [RequestRecord("r", 0.0, [0.1, 0.2], output_tokens=2)]
    paths = [write_results(f"p{i}", {}, recs, 1.0, out_dir=tmp_path) for i in range(2)]
    metrics = json.loads(aggregate_repeats(paths, "p", tmp_path).read_text())["metrics"]
    assert "energy.tokens_per_j" not in metrics
```

- Runs without energy aggregate exactly as before.

**1. Run today's tests**

Runs only today's tests. `-m 'not model'` skips the ones that load the real weights.

```bash
pytest tests/bench/test_energy.py -q -m 'not model'
```

You should see:

```
8 passed
```

**2. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W8D1.md`: the total vs net distinction, and the worked example.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/results.py
  modified:   folio/bench/run.py
  modified:   folio/bench/stats.py
  modified:   pyproject.toml
Untracked files:
  folio/bench/energy.py
  notes/c/W8D1.md
  tests/bench/test_energy.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/results.py folio/bench/run.py folio/bench/stats.py pyproject.toml folio/bench/energy.py notes/c/W8D1.md tests/bench/test_energy.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): GPU energy per run from NVML: idle baseline, net energy and tokens per joule"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w8d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): GPU energy per run from NVML: idle baseline, net energy and tokens per joule (C-W8-D1)" --body "Adds folio/bench/energy.py (NVML energy counter, idle power, net energy, tokens per joule), run.py --energy, energy in results files and aggregates, and the [energy] extra."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Power vs energy: units and which one tokens/J uses.**

Power in watts (J/s) is a rate; energy in joules is a total. Tokens per joule uses energy.

**Q: 600 J in 20 s with a 10 W idle draw and 3,000 tokens: tokens/J and net tokens/J?**

Total: 3,000 / 600 = 5. Net energy 600 − 200 = 400 J, so 7.5 net tokens/J.

**Q: Why does --energy refuse to run without NVML instead of skipping?**

A run that silently measured nothing would look complete; failing loudly means every energy number really was measured.

**Q: Why is net energy clamped at zero?**

Idle power is measured separately and is noisy; a short light run can come out below idle × duration. A negative energy is meaningless, so it's 0 and net tokens/J is None.

**Q: How do the tests check idle_power without a GPU?**

A fake meter whose counter grows with a fake clock, and a fake sleep that advances that clock: 10 W for 5 s must give 10 W.

**Q: [Interview] How would you measure the energy efficiency of an inference server?**

Read the GPU's cumulative energy counter (NVML) around a steady-state run, subtract idle power × duration for net energy, and report tokens per joule with repeats and confidence intervals. Measure idle once with the server up and no load, and label it GPU-only energy.

Needs: C-W6-D3 (repeats and aggregates)

Unblocks: C-W8-D2 (energy in results)

## C-W8-D2: Energy runs: FP16 vs INT8 at four loads, and the chart

Week 8, day 2 · Must · learn 18 min, build 36 min

**Today's goal:** Set up the T4 energy runs (FP16 and INT8 KV at four loads, three repeats) and the grouped-bar chart that will show them.

### Before you start

- Energy measurement is merged (C-W8-D1).

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w8d2-work
```

You should see:

```
Switched to a new branch 'c/w8d2-work'
```

### Step 1: Understand the idea (8 min)

**Two questions for the energy runs.**
1. **Does more load buy more tokens per joule?** Idle power is paid whatever happens; serving more users at once spreads it over more tokens, and batched decode costs little more per step. The prediction: tokens/J rises with load until the server saturates.
2. **Does an INT8 KV cache change energy?** It reads half the KV bytes per step but does extra work to dequantize. Nobody should guess the answer: measure it.

**The runs (notebook cell 12, about an hour on a T4).** For each KV precision (`auto`, `int8`): start a fresh server (paged, 2 GiB), then `run.py --energy --repeats 3` at 0.5, 1, 2 and 4 requests/s. Results land in `results/energy-t4/<variant>-rate<r>-agg.json`, with mean ± 95% CI over the repeats. `nvidia-ml-py` is installed inside the cell, since it's the `[energy]` extra.

**The chart: grouped bars.** One group per load, FP16 next to INT8, tokens per joule with error bars. The rules from earlier charts apply:

- Bars start at zero, or their heights mislead (`set_ylim(bottom=0)`).
- The footnote states what the numbers depend on: model, GPU, runner, cache size, that idle is included, and the number of repeats.
- The title states what is plotted, not a conclusion. ("More users share each joule" is a hypothesis until the T4 numbers exist.)

**A chart that can't be drawn from the wrong data.** `energy_chart` reads `energy.tokens_per_j` from aggregates; a results file measured without `--energy` has no such metric and raises `KeyError` instead of drawing an empty bar. The test checks it.

**In the spec.** The energy chart's eight entries point at the T4 aggregates. Until those runs exist the spec can't build it, like the other T4 charts; `build_from_spec` fails with the missing file's name.

### Step 2: Read (10 min)

Read: [From Words to Watts: Benchmarking the Energy Costs of Large Language Model Inference](https://arxiv.org/abs/2310.03003) by Siddharth Samsi et al. (paper, checked 2026-11-29)

Sections IV-A2 "Inference Energy", IV-C "Energy per Decoded Token: LLaMA 65B" and IV-D "Energy per Response: LLaMA 65B".

Look for:

- The energy metrics used: per second, per decoded token, per response.
- How configuration (shards, max generation length) changes energy per token.
- How their measurement setup compares to Folio's.

### Step 3: Write the code (20 min)

#### File 1 of 3 (edit this file): `folio/bench/plots.py`

The energy chart.

**1. Colours** (lines 144–144)

```python
ENERGY_STYLE = {"fp16": ("#6b6b6b", "FP16 KV cache"), "int8": ("#2f8f5b", "INT8 KV cache")}
```

- One per KV precision.

**2. `energy_chart`** (lines 147–171)

```python
def energy_chart(entries: list[tuple[str, str, str]], out: str | Path, note: str = "") -> Path:
    """Grouped bars: output tokens per joule at each load, FP16 next to INT8.

    entries: (load label, KV variant, aggregate file from run.py --energy --repeats N).
    """
    loads = list(dict.fromkeys(load for load, _, _ in entries))  # in the order given
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.38
    for j, variant in enumerate(ENERGY_STYLE):
        color, label = ENERGY_STYLE[variant]
        rows = [(loads.index(ld), load(f)) for ld, v, f in entries if v == variant]
        if not rows:
            continue
        xs = [i + (j - 0.5) * width for i, _ in rows]
        means, errs = zip(*(value(d, "energy.tokens_per_j") for _, d in rows), strict=True)
        bars = ax.bar(xs, means, width, yerr=errs, capsize=4, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", label_type="center", color="white")
    ax.set_xticks(range(len(loads)), loads)
    ax.set_ylim(bottom=0)  # bars start at zero, or their heights mislead
    ax.set(xlabel="load", ylabel="output tokens per joule (GPU)")
    ax.set_title("Energy efficiency by load and KV precision (higher is better)")
    ax.legend()
    if note:  # GPU, idle power and workload: what the numbers depend on
        fig.text(0.01, 0.01, note, fontsize=8, color="gray")
    return save(fig, out)
```

- Loads in the order given; two bars per load, offset by half a bar width either side.
- Means and error bars from the aggregates (`value` from Week 6).
- Bars from zero, labels inside the bars, a neutral title, and the note at the bottom.

**3. In the spec** (lines 184–186)

```python
        elif chart["kind"] == "energy":
            entries = [tuple(e) for e in chart["entries"]]
            made.append(energy_chart(entries, chart["out"], chart.get("note", "")))
```

- A new chart kind.

#### File 2 of 3 (edit this file): `notebooks/colab_benchmark.py`

The runs, as a notebook cell.

**1. Parameter** (lines 18–18)

```python
ENERGY = False  # True: GPU energy, FP16 vs INT8 KV at four loads (cell 12), about 1 hour
```

- Off by default: about an hour.

**2. Cell 12** (lines 191–214)

```python
# %% 12. Energy: tokens per joule with an FP16 and an INT8 KV cache, at four loads
if ENERGY:
    print(sh(f"{sys.executable} -m pip install -q nvidia-ml-py"))  # the [energy] extra
    for variant, kv in (("fp16", "auto"), ("int8", "int8")):
        flags = f"--device cuda --runner paged --memory 2GiB --kv-dtype {kv}"
        with open(f"results/server-energy-{variant}.log", "w") as elog:
            srv = subprocess.Popen(
                [sys.executable, "-m", "folio.server", *flags.split()], stdout=elog, stderr=elog
            )
            for _ in range(180):
                try:
                    urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            for rate in ("0.5", "1", "2", "4"):
                print(sh(
                    f"{sys.executable} -m folio.bench.run --name {variant}-rate{rate} --n {N}"
                    f" --rate {rate} --repeats 3 --energy --out-dir results/energy-t4"
                ))  # fmt: skip
            srv.terminate()
            srv.wait()
        if DRIVE_DIR:
            shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)
```

- Installs the `[energy]` package, then for each precision: a fresh server, and four loads with three repeats each and `--energy`.
- Results copied to Drive after each precision.

**3. ** (lines 216–216)

```python
# %% 13. Copy everything one last time
```

- The final copy is now cell 13.

#### File 3 of 3 (edit this file): `results/charts/spec.json`

The chart in the spec.

**1. The energy chart** (lines 84–89)

```json
    },
    {
      "kind": "energy",
      "out": "results/charts/energy",
      "note": "Qwen2.5-0.5B-Instruct, T4, paged runner, 2 GiB cache. Joules from NVML, idle included; 3 repeats.",
      "entries": [
```

- The note says what the numbers depend on.

**2. Low loads** (lines 90–109)

```json
        [
          "0.5 req/s",
          "fp16",
          "results/energy-t4/fp16-rate0.5-agg.json"
        ],
        [
          "0.5 req/s",
          "int8",
          "results/energy-t4/int8-rate0.5-agg.json"
        ],
        [
          "1 req/s",
          "fp16",
          "results/energy-t4/fp16-rate1-agg.json"
        ],
        [
          "1 req/s",
          "int8",
          "results/energy-t4/int8-rate1-agg.json"
        ],
```

- 0.5 and 1 request/s, FP16 then INT8.

**3. High loads** (lines 110–133)

```json
        [
          "2 req/s",
          "fp16",
          "results/energy-t4/fp16-rate2-agg.json"
        ],
        [
          "2 req/s",
          "int8",
          "results/energy-t4/int8-rate2-agg.json"
        ],
        [
          "4 req/s",
          "fp16",
          "results/energy-t4/fp16-rate4-agg.json"
        ],
        [
          "4 req/s",
          "int8",
          "results/energy-t4/int8-rate4-agg.json"
        ]
      ]
    }
  ]
}
```

- 2 and 4 requests/s.

### Step 4: Test it (10 min)

#### File 1 of 1 (edit this file): `tests/bench/test_plots.py`

The chart draws, and refuses the wrong data.

**1. Import** (lines 10–10)

```python
    energy_chart,
```

- The new chart.

**2. ** (lines 16–16)

```python
from folio.bench.stats import aggregate_repeats
```

- To build aggregates in tests.

**3. Fake aggregates** (lines 103–113)

```python
def fake_energy_agg(folder, name: str, joules: float) -> str:
    """An aggregate of two repeats that measured energy, as run.py --energy --repeats 2 writes."""
    paths = []
    for r in (1, 2):
        records = [RequestRecord(f"r{i}", 0.0, [0.1, 0.5], output_tokens=20) for i in range(4)]
        energy = {"energy_j": joules, "avg_power_w": joules / 2, "idle_w": 10.0,
                  "net_energy_j": joules - 20, "tokens_per_j": 80 / joules,
                  "net_tokens_per_j": 80 / (joules - 20)}  # fmt: skip
        paths.append(write_results(f"{name}-r{r}", {"rate": 1.0}, records, 2.0,
                                   out_dir=folder, energy=energy))  # fmt: skip
    return str(aggregate_repeats(paths, name, folder))
```

- Two repeats with an energy section each, aggregated as `run.py` would.

**4. It draws** (lines 116–123)

```python
def test_energy_chart_files(tmp_path):
    entries = [
        ("1 req/s", "fp16", fake_energy_agg(tmp_path, "fp16-rate1", 100.0)),
        ("1 req/s", "int8", fake_energy_agg(tmp_path, "int8-rate1", 80.0)),
        ("2 req/s", "fp16", fake_energy_agg(tmp_path, "fp16-rate2", 60.0)),
    ]
    out = energy_chart(entries, tmp_path / "energy", note="T4")
    assert out.with_suffix(".png").exists() and out.with_suffix(".svg").exists()
```

- Three entries (one load has only FP16): PNG and SVG written.

**5. Wrong data** (lines 126–129)

```python
def test_energy_chart_needs_energy(tmp_path):
    plain = fake_results(tmp_path, "plain", 1.0)  # measured without --energy
    with pytest.raises(KeyError):
        energy_chart([("1 req/s", "fp16", plain)], tmp_path / "e")
```

- A run without `--energy` raises instead of drawing.

**1. Run today's tests**

Runs only today's tests. `-m 'not model'` skips the ones that load the real weights.

```bash
pytest tests/bench/test_plots.py -q -m 'not model'
```

You should see:

```
8 passed
```

**2. Run the energy cell on the T4**

About an hour. Download `results/energy-t4/` and commit it in the integration PR; then `python -m folio.bench.plots` draws the chart.

```bash
# In the Colab notebook: set ENERGY = True, then Runtime → Run all
```

**3. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W8D2.md`: your prediction for both questions, to compare with the T4 numbers.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/plots.py
  modified:   notebooks/colab_benchmark.py
  modified:   results/charts/spec.json
  modified:   tests/bench/test_plots.py
Untracked files:
  notes/c/W8D2.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/plots.py notebooks/colab_benchmark.py results/charts/spec.json tests/bench/test_plots.py notes/c/W8D2.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): energy runs, FP16 vs INT8 KV at four loads (notebook cell 12) and a tokens-per-joule chart"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w8d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): energy runs, FP16 vs INT8 KV at four loads (notebook cell 12) and a tokens-per-joule chart (C-W8-D2)" --body "Adds the energy chart (tokens per joule, FP16 vs INT8 at four loads, grouped bars from zero), its spec entry, and notebook cell 12 for the T4 runs."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Why might tokens per joule rise with load?**

Idle power is paid regardless, and batched decode costs little more per step, so more simultaneous users spread the fixed energy over more tokens, until saturation.

**Q: Why not predict INT8's effect on energy?**

It reads fewer KV bytes but adds dequantization work; the net effect depends on the hardware, so it's measured, not guessed.

**Q: Name two rules the energy chart follows.**

Bars start at zero; the footnote states model, GPU, runner, cache, idle included and repeats; the title doesn't claim a result.

**Q: What happens if an entry points at a run measured without --energy?**

The aggregate/results file has no energy.tokens_per_j, so the chart raises KeyError instead of drawing a misleading bar.

**Q: [Interview] How would you present energy results honestly?**

Tokens per joule with confidence intervals over repeats, bars from zero, the GPU and idle treatment in the footnote, GPU-only energy labelled as such, and a neutral title; state predictions as hypotheses until measured.

Needs: C-W8-D1 (energy measurement), A-W8-D2 (--kv-dtype)

Unblocks: C-W8-D3 (the energy section)

## C-W8-D3: The v1.0 README: every result, labelled, and how to run it

Week 8, day 3 · Must · learn 16 min, build 34 min

**Today's goal:** Make the README the v1.0 front page: correct numbers, the quality, scheduling and energy sections with their sources, the 8-week status, and commands that were actually run.

### Before you start

- The quality table (A-W8-D3) and the policy simulation (B-W8-D2) are merged.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w8d3-work
```

You should see:

```
Switched to a new branch 'c/w8d3-work'
```

### Step 1: Understand the idea (8 min)

**The README is the front page.** Most people who see Folio read only the README. Today it becomes the v1.0 version: every result so far, labelled by where it came from, and how to run it yourself.

**What changes, and why each one.**
- **The INT4 numbers.** The README's design table still said 3,264 bytes per token (one scale per head) and 17,060 blocks. INT4 now uses a scale per 32 values: **3,456 B, 16,112 blocks** in the 2 GiB budget's 890,982,656 B of KV. A front page with a stale number is worse than one without it.
- **Quality**, two sentences under the generated table: calibrated INT8 is free, INT4 fits 3.6× the users for +11.7%, and uncalibrated INT4 is unusable.
- **Scheduling**, with the policies chart (generated today from `results/policies-sim.json`) and a small table, clearly labelled **simulated**, naming the notebook cell that measures it on the T4.
- **Energy**: a placeholder that says exactly which cell fills it. Nothing is reported before it is measured.
- **The charts table** says where each chart's data comes from instead of which week it landed.
- **Status**: one row per week of the 8-week plan, and chunked prefill and prefix caching linked to their design.
- **Getting started** finally shows how to serve and measure. The command was run before writing it down: on a laptop CPU the weights are float32 (1.9 GB), so a 2 GiB cap fails at startup. The README says to use `--device cuda` on the T4, or `--memory 3GiB` on a laptop.

**Proportional ink** (today's reading). The amount of ink must be proportional to the value: bars start at zero; a line chart of a share uses the full 0–1 axis (the policies chart does). The reading also explains when points are better than bars.

**Generated files are committed.** `results/charts/policies.png` and `.svg` come from `python -m folio.bench.plots` (or `policies_chart` directly); the PNG is what GitHub shows in the README.

### Step 2: Read (8 min)

Read: [Fundamentals of Data Visualization, Chapter 17 "The principle of proportional ink"](https://clauswilke.com/dataviz/proportional-ink.html) by Claus O. Wilke (article, checked 2026-11-29)

Sections 17.1 "Visualizations along linear axes" and 17.2 "Visualizations along logarithmic axes".

Look for:

- Why bars must start at zero.
- When to use points instead of bars.
- The problem with bars on log scales.

### Step 3: Write the README (26 min)

**1. Draw the policies chart**

Draws only the chart whose data exists today (the others wait for the T4 runs). Writes `results/charts/policies.png` and `.svg`.

```bash
python -c "from folio.bench.plots import policies_chart; policies_chart('results/policies-sim.json', 'results/charts/policies')"
```

#### File 1 of 4 (edit this file): `README.md`

The v1.0 front page.

**1. Quantization** (lines 43–43)

```markdown
| **KV-cache quantization**: FP16 → INT8 → INT4 (a scale per head, or per 32 values), keys smoothed by calibrated per-channel scales | Halving bytes per token nearly doubles the users that fit |
```

- What the scales really are now.

**2. INT4 capacity** (lines 72–72)

```markdown
| INT4 (+ scales) | 3,456 | 16,112 | 257,792 |
```

- 3,456 B per token: 16,112 blocks, 257,792 tokens in the 2 GiB budget.

**3. What the quality table says** (lines 116–117)

```markdown
INT8 with calibrated keys is free in quality and fits twice the users. INT4 fits 3.6× the users
for an 11.7% rise in perplexity; without calibration INT4 is unusable (+189%).
```

- Two sentences under the generated table.

**4. Scheduling** (lines 119–135)

```markdown
### Scheduling: who waits when not everyone can run

TTFT-SLO attainment (share of requests with TTFT ≤ 1 s) under FCFS and shortest-prompt-first
with aging. 80% short prompts (50–200 tokens), 20% long ones (1,000–3,000). **Simulated:** the
real scheduler and block manager in virtual time, with step costs from a cost model
(`folio/bench/policy_sim.py`); notebook cell 11 measures the same thing on a T4.

![TTFT-SLO attainment by queue policy](results/charts/policies.png)

| Request rate | FCFS | SJF + aging | Long prompts' TTFT p99, FCFS → SJF |
|---|---:|---:|---|
| 2 req/s | 0.93 | 0.96 | 1.8 s → 3.6 s |
| 2.5 req/s | 0.81 | 0.89 | 3.1 s → 9.2 s |
| 3 req/s | 0.27 | 0.71 | 9.3 s → 19.9 s |

SJF keeps short requests within the SLO for longer; the long prompts pay for it, and aging
stops them waiting forever. FCFS stays the default: it is fair, and SJF helps only near capacity.
```

- Labelled simulated, with the chart, three rows and what SJF costs.

**5. Energy** (lines 137–140)

```markdown
### Energy

Tokens per joule with an FP16 and an INT8 KV cache at four loads, from NVML on a T4
(`folio/bench/energy.py`, notebook cell 12). *Filled in from the T4 runs.*
```

- A placeholder naming the notebook cell.

**6. The charts** (lines 144–150)

```markdown
| Chart | Question it answers | Data |
|---|---|---|
| Progression | No cache → KV cache → static → continuous batching → paged: what does each step buy? | T4 run (cell 10) |
| Memory | Max simultaneous users under a memory cap: reserved vs paged | T4 run (cell 8) |
| Quality | WikiText-2 perplexity per KV precision (FP16, INT8, INT4) | Table above (laptop, informal) |
| Scheduling | TTFT-SLO attainment: FCFS vs shortest-prompt-first | Simulated; T4 run (cell 11) |
| Energy | Tokens per joule: FP16 vs INT8 KV, at four loads | T4 run (cell 12) |
```

- Where each chart's data comes from.

**7. Status** (lines 164–175)

```markdown
| Milestone | Week | Status |
|---|---|---|
| Plan, architecture, interfaces, learning roadmap; data pipeline | 0 | ✅ |
| Hugging Face baseline, `folio/interfaces.py`, CI | 1 | ✅ |
| Attention matches Hugging Face; FIFO engine; OpenAI-compatible streaming | 2 | ✅ |
| Full model token-identical to Hugging Face; static batching; real model streams | 3 | ✅ |
| KV cache; continuous batching; first benchmark numbers | 4 | ✅ |
| One forward pass per step; static vs continuous sweep; progression chart | 5 | ✅ |
| Paged attention; block allocator and manager; benchmark protocol | 6 | ✅ |
| Memory cap with admission and preemption; INT8 KV pool; memory-cap experiment | 7 | ✅ |
| INT4 + calibrated keys, quality table, SJF, energy; **v1.0** | 8 | ✅ |
| Chunked prefill, prefix caching | after v1.0 | Designed: [docs/future-work.md](docs/future-work.md) |
```

- One row per week, and the designed features.

**8. Serving** (lines 189–197)

````markdown
Serve the model with paged KV memory under a 2 GiB cap (FP16 weights on a T4), an INT8 KV
cache with calibrated keys, and stream from it. On a laptop CPU the weights are float32
(1.9 GB): drop `--device cuda` and use `--memory 3GiB`.

```bash
python -m folio.server --device cuda --runner paged --memory 2GiB --kv-dtype int8 --kv-calibration results/kv-calibration.pt
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "folio", "messages": [{"role": "user", "content": "Hi!"}], "stream": true}'
```
````

- The serve command and the laptop variant, then a streaming `curl`. Both were run before being written down.

**9. Measuring** (lines 199–204)

````markdown
Measure it (`docs/benchmarking.md` explains the protocol):

```bash
python -m folio.bench.run --name try --n 30 --rate 1
python scripts/perplexity.py --kv-calibration results/kv-calibration.pt
```
````

- A short benchmark run and the perplexity command.

**10. Layout** (lines 209–209)

```markdown
folio/            the engine: model/ (A) · cache/ (A) · quality/ (A) · engine/ (B) · server/ (C) · bench/ (C) · interfaces.py
```

- `quality/` is Track A's.

**11. ** (lines 213–213)

```markdown
docs/             design.md, benchmarking protocol, future-work.md (designed, not built)
```

- `future-work.md`.

**12. Team** (lines 225–225)

```markdown
The [roadmap](roadmap/) is our 8-week plan: a first-principles Project Bible and 48 one-hour days per developer.
```

- 8 weeks, 48 days per developer.

#### File 2 of 4 (edit this file): `results/charts/README.md`

Every chart kind listed.

**1. Chart kinds** (lines 8–10)

```markdown
- **memory**: max simultaneous users under each memory cap, paged next to reserved.
- **policies**: TTFT-SLO attainment against request rate, FCFS next to SJF (simulated or measured).
- **energy**: output tokens per joule at each load, FP16 next to INT8 KV.
```

- Memory, policies and energy join progression and latency.

#### File 3 of 4 (generated): `results/charts/policies.png`

The chart the README shows.

```bash
python -c "from folio.bench.plots import policies_chart; policies_chart('results/policies-sim.json', 'results/charts/policies')"
```

#### File 4 of 4 (generated): `results/charts/policies.svg`

The same chart as a vector image, sharp at any size. The command above writes both files; you don't run it twice.

```bash
python -c "from folio.bench.plots import policies_chart; policies_chart('results/policies-sim.json', 'results/charts/policies')"
```

### Step 4: Test it (2 min)

**1. Check the links and the formatting**

Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them.

```bash
pytest -q
ruff check .
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W8D3.md`: the one README number you'd defend first, and its source.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   README.md
  modified:   results/charts/README.md
Untracked files:
  notes/c/W8D3.md
  results/charts/policies.png
  results/charts/policies.svg
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add README.md results/charts/README.md notes/c/W8D3.md results/charts/policies.png results/charts/policies.svg
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs: the v1.0 README: quality, scheduling and energy results, an 8-week status, how to serve; the policies chart"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w8d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs: the v1.0 README: quality, scheduling and energy results, an 8-week status, how to serve; the policies chart (C-W8-D3)" --body "The v1.0 README: corrected INT4 capacity, quality/scheduling/energy sections labelled by source, charts by data source, the 8-week status, tested serve and measure commands; adds the policies chart."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Why did the INT4 row change from 3,264 to 3,456 B per token?**

INT4 now stores one 2-byte scale per 32 values (two per head) instead of one per head: 96 × (32 + 4) = 3,456.

**Q: Why does the README say "simulated" next to the scheduling numbers?**

They come from the real scheduler in virtual time with a cost model, not the T4. Readers must know which numbers are measured.

**Q: What went wrong the first time the serve command was run, and how does the README handle it?**

On a laptop CPU the weights are float32 (1.9 GB), so a 2 GiB cap left no room for KV and the server refused to start. The README uses --device cuda on the T4 and says to use --memory 3GiB on a laptop.

**Q: State the principle of proportional ink for bar charts.**

The ink must be proportional to the value, so bars start at zero; otherwise their lengths misrepresent the ratios.

**Q: [Interview] How do you keep a project's README results honest?**

Generate tables and charts from committed results files with one command, label each number's source (GPU, simulated, informal laptop), leave placeholders until something is measured, and run every command in the README before publishing it.

Needs: A-W8-D3 (quality table), B-W8-D2 (policy simulation)

Unblocks: C-W8-D4 (the README to demo from)

## C-W8-D4: A five-minute demo script, and resume bullets

Week 8, day 4 · Must · learn 16 min, build 38 min

**Today's goal:** Write a five-minute demo in five beats, each a checked command with a fallback, and Track C's resume bullets.

### Before you start

- The v1.0 README is merged (C-W8-D3).

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w8d4-work
```

You should see:

```
Switched to a new branch 'c/w8d4-work'
```

### Step 1: Understand the idea (8 min)

**What should the audience remember?** Today's reading (Peyton Jones) says a talk should leave people with one idea, carried by examples. Folio's: **many users from one small GPU, never over the memory cap, and twice the users from a quantized cache for almost no quality.**

**Five minutes, five beats, each a command.**

| Beat | Shows | Command |
|---|---|---|
| 1. Real model, from scratch | the SDK streaming an answer | `scripts/demo_client.py` |
| 2. Many users at once | `running` and `last_batch_size` while load runs | `folio.bench.run` in the background, then `/v1/engine/stats` |
| 3. A hard memory cap | 4,531 blocks; a BurstGPT burst stays under it | `/v1/engine/config`, `scripts/burst_cap_test.py` |
| 4. Twice the users | 8,788 blocks with INT8 + calibrated keys; the quality table | restart with `--kv-dtype int8 --kv-calibration` |
| 5. Who waits | the policies chart: 0.71 vs 0.27, the long prompts' cost | the chart |

**Depth, not breadth.** The reading's "non-uniform depth": go deep on one thing (the memory cap) and lightly over the rest. Correctness gets one sentence and a pointer to the tests.

**Every step checked against the code.** The first draft ran the load and *then* read `/v1/engine/stats`: by then nothing is running and the numbers show zeros. The script runs the load in the background (`&`), waits 8 seconds, then reads the stats.

**Every step has a fallback.** Colab without a T4, a slow download, a burst that takes too long, a question nobody rehearsed: each has a line in the table at the end. The server is started before the talk and restarted only once, in beat 4.

**Resume bullets, Track C:** the OpenAI-compatible server and bridge, the benchmark harness, the memory-cap experiment, and energy plus generated results.

### Step 2: Read (8 min)

Read: [How to give a good research talk](https://simon.peytonjones.org/assets/pdfs/giving-a-talk.pdf) by Simon Peyton Jones, John Hughes, John Launchbury (SIGPLAN Notices, 1993) (paper, checked 2026-11-29)

Section 2 "What to say", including 2.1 "Using examples" and 2.2 "Pruning: saying enough without saying too much".

Look for:

- The audience and the one-thing questions.
- Why examples matter most.
- Non-uniform depth: deep on one part, light on the rest.

### Step 3: Write the script (24 min)

#### File 1 of 2 (new file): `docs/demo.md`

The demo script.

**1. The one idea** (lines 1–6)

```markdown
# The demo: five minutes, one T4

What the audience should leave with: **Folio serves many users from one small GPU, never
goes over its memory cap, and quantizing the KV cache fits twice as many users for almost no
quality.** Every step below is a command that was run before the demo; the fallback for each
is a saved output or chart, so a slow network never stalls the talk.
```

- What the audience must leave with, and the rule that every step has a fallback.

**2. Before** (lines 8–19)

````markdown
## Before the demo (10 minutes, not on stage)

On a Colab T4, in the repository at tag `v1.0`:

```bash
pip install -e ".[dev,energy]"
bash scripts/download_data.sh --model
python -m folio.server --device cuda --runner paged --memory 2GiB > server.log 2>&1 &
```

Open three panes: the server log, a shell, and the README's Results section. Have the charts
open in tabs: `results/charts/progression.png`, `memory.png`, `policies.png`.
````

- Install, download, start the server, open the panes and charts.

**3. Beat 1** (lines 21–30)

````markdown
## 1. It is a real model, written from scratch (45 s)

> "Every layer of this model is our code. It matches Hugging Face token for token."

```bash
python scripts/demo_client.py "Explain a KV cache in one sentence."
```

The official OpenAI SDK streams the answer from Folio. Say: the test suite checks greedy
output against Hugging Face on every change (`tests/model/`).
````

- The SDK streams; the tests prove the match.

**4. Beat 2** (lines 32–43)

````markdown
## 2. Many users at once (60 s)

> "One decode step costs about the same for 1 user or 16, so we batch them."

```bash
python -m folio.bench.run --name demo --n 60 --rate 4 --synthetic &
sleep 8; curl -s localhost:8000/v1/engine/stats | python -m json.tool
```

While the load runs, point at `running` and `last_batch_size` (up to 16 requests in one
step), then at the throughput line when the run finishes. Then show the
progression chart: each stage of the project, same workload, what it bought.
````

- Load in the background, stats while it runs, then the progression chart.

**5. Beat 3** (lines 45–59)

````markdown
## 3. A hard memory cap (75 s)

> "Edge machines have no spare memory. Folio turns `--memory 2GiB` into a fixed number of
> blocks at startup and never allocates more."

```bash
curl -s localhost:8000/v1/engine/config | python -m json.tool   # "memory": num_blocks 4,531
python scripts/burst_cap_test.py --n 300 --rate 8
```

The burst replays real BurstGPT arrivals. The verdict shows peak GPU memory under the cap,
every request completed or rejected cleanly, and how many preemptions it took. If the server
log prints the preemption warning, say what it means: the cap is too small for this load, and
the server degrades instead of crashing. Then the memory chart: paged fits far more users than
reserving the maximum length up front.
````

- 4,531 blocks; the burst verdict; the preemption warning; the memory chart.

**6. Beat 4** (lines 61–74)

````markdown
## 4. Twice the users for almost no quality (60 s)

Restart with an INT8 cache and calibrated keys:

```bash
pkill -f folio.server
python -m folio.server --device cuda --runner paged --memory 2GiB --kv-dtype int8 \
  --kv-calibration results/kv-calibration.pt > server.log 2>&1 &
curl -s localhost:8000/v1/engine/config | python -m json.tool   # num_blocks 8,788
```

Same cap, 1.94× the blocks. Show the quality table in the README: plain INT8 costs 3.9%
perplexity because a few of Qwen's key channels are huge; calibrated per-channel key scales
bring it to 0.1%. INT4 fits 3.6× the users for +11.7%.
````

- The INT8 restart, 8,788 blocks, the quality table.

**7. Beat 5** (lines 76–80)

```markdown
## 5. Who waits, and what it costs (40 s)

The policies chart: near capacity, shortest-prompt-first keeps far more short requests under a
1-second TTFT (0.71 vs 0.27 at 3 requests/s), and long prompts wait about twice as long. Say
it is simulated on the real scheduler, and that FCFS stays the default.
```

- The policies chart, labelled simulated.

**8. Close** (lines 82–87)

```markdown
## Close (20 s)

> "From-scratch model, continuous batching, paged memory under a hard cap, quantized KV with
> measured quality cost. Everything in the README is regenerated from results files."

Then: what we would build next is chunked prefill (`docs/future-work.md`).
```

- One sentence, and what's next.

**9. Fallbacks** (lines 89–96)

```markdown
## If something fails on stage

| Failure | Fallback |
|---|---|
| Colab has no T4 | Laptop: drop `--device cuda`, use `--memory 3GiB` (float32 weights) |
| Model download is slow | The server was started before the talk; never restart it except in step 4 |
| Burst test takes too long | `--n 100`; or show the saved verdict in `results/` |
| A question nobody rehearsed | "Let me show you where that is measured" → README Results or `docs/design.md` |
```

- One line per likely failure.

#### File 2 of 2 (edit this file): `docs/resume.md`

Track C's bullets.

**1. Track C** (lines 32–42)

```markdown
## Serving & Evaluation (Track C)

- Built an OpenAI-compatible server (FastAPI, Server-Sent Events) over a synchronous engine
  through an asyncio bridge; the official OpenAI Python SDK streams from it (`tests/server/`).
- Wrote the benchmark harness: open-loop load generator with Poisson and BurstGPT arrivals,
  TTFT / TPOT / ITL percentiles, repeats with 95% confidence intervals, and a results format
  that records the machine, the git commit and the server's configuration (`folio/bench/`).
- Designed the memory-cap experiment: maximum simultaneous users by bisection, paged vs
  reserved KV, checked against predictions from the bytes-per-token arithmetic.
- Added GPU energy measurement from NVML with idle-power subtraction (tokens per joule), and
  made every README table and chart regenerate from results files with one command.
```

- The server and bridge, the harness, the memory-cap experiment, energy and generated results.

### Step 4: Run it once (8 min)

**1. Check the links and the formatting**

Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them.

```bash
pytest -q
ruff check .
```

**2. Run the demo once, with a timer**

On a laptop (drop `--device cuda`, use `--memory 3GiB`) or the T4: every command in the script, in order, timed. Fix anything that didn't do what the script says, and cut until it fits in five minutes.

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W8D4.md`: how long each beat took, and what you cut.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/resume.md
Untracked files:
  docs/demo.md
  notes/c/W8D4.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/resume.md docs/demo.md notes/c/W8D4.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs: a five-minute demo script with a fallback for every step, and Track C resume bullets"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w8d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs: a five-minute demo script with a fallback for every step, and Track C resume bullets (C-W8-D4)" --body "Adds docs/demo.md (five beats, each a checked command with a fallback) and Track C's resume bullets."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What is the one idea the demo must leave behind?**

Folio serves many users from one small GPU, never exceeds its memory cap, and a quantized cache fits twice the users for almost no quality.

**Q: Why does beat 2 run the load in the background?**

After a foreground run finishes, nothing is running and the stats show zeros. Running it with & and reading stats 8 s later shows batches forming.

**Q: What does "non-uniform depth" mean for this demo?**

Go deep on one part (the memory cap and what quantization buys) and skim the rest with pointers to evidence.

**Q: Why is the server started before the talk?**

Loading the model and downloads can be slow; the demo restarts it only once (for INT8), so a slow network can't stall the talk.

**Q: [Interview] Walk me through a demo of your project in two minutes.**

Stream an answer through the OpenAI SDK from our from-scratch model; show many requests batching via the stats endpoint; show the 2 GiB cap as 4,531 blocks and a burst staying under it; restart with INT8 + calibrated keys for 8,788 blocks and point at the quality table (+0.1% perplexity).

Needs: C-W8-D3 (v1.0 README), B-W8-D4 (resume.md)

Unblocks: C-W8-D5 (the demo to rehearse)

## C-W8-D5: Track C's questions and answers, and the full rehearsal

Week 8, day 5 · Must · learn 16 min, build 40 min

**Today's goal:** Write the evaluation and serving questions with answers checked against the code, then rehearse all three tracks' questions and the demo together.

### Before you start

- Track B's questions are merged (B-W8-D5): today adds to the same file.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w8d5-work
```

You should see:

```
Switched to a new branch 'c/w8d5-work'
```

### Step 1: Understand the idea (6 min)

**Questions about evaluation are where projects get caught out.** Today's reading lists the classic "benchmarking crimes": selective benchmarking, no variance reported, improper baselines, relative numbers without absolute ones, and so on. Go through the list and ask which one *your* results could be accused of. The answers go in `docs/qa.md`.

**Track C's questions:**
- How an async web server talks to a synchronous engine (one background task owns the engine and runs each step in a worker thread; handlers only leave commands; a queue per request).
- Is it really OpenAI-compatible (the official SDK in the tests)?
- TTFT, TPOT, ITL, and why p99.
- Why open-loop Poisson arrivals, and why a closed loop hides overload.
- How benchmarks are made reproducible (protocol, repeats, CIs, recorded config).
- How the maximum number of users is measured (bisection: all ran together, none preempted, all finished).
- How energy is measured, and what "net" means (and that it's GPU-only).
- Why some numbers are labelled informal, and what you'd measure next.

**Check every answer against the code before writing it.** The first draft said the bridge "hands tokens across threads". Not quite: one asyncio task owns the engine, and only `engine.step` runs in a worker thread (`asyncio.to_thread`); tokens reach handlers through per-request asyncio queues on the event loop. The answer was rewritten from `folio/server/bridge.py`. A wrong answer in the Q&A file is worse than none, because you'll repeat it confidently.

**The rehearsal (after you push).** All three of you, 20 minutes: each asks another track's questions at random. Then the demo once through, with a timer.

### Step 2: Read (10 min)

Read: [Systems Benchmarking Crimes](https://gernot-heiser.org/benchmarking-crimes.html) by Gernot Heiser (article, checked 2026-11-29)

Sections "Benchmarking Crimes" and "Benchmarking Best Practice" (General rules, Test data and results, Statistics).

Look for:

- Selective benchmarking and improper baselines.
- Reporting variance and absolute numbers.
- Which crimes your own results could be accused of.

### Step 3: Write the questions (18 min)

#### File 1 of 1 (edit this file): `docs/qa.md`

Track C's questions.

**1. Serving and metrics** (lines 94–111)

```markdown
## Serving & Evaluation (Track C)

**How does an async web server talk to a synchronous engine?**
One background asyncio task owns the engine and runs its steps. Handlers never touch the
engine: they leave commands (add, abort) that the loop applies between steps, and each request
reads its tokens from its own queue (`RequestStream`; `folio/server/bridge.py`). Each step runs
in a worker thread (`asyncio.to_thread`), so the event loop keeps accepting requests and
streaming tokens meanwhile; only one step runs at a time, so the engine needs no locks. A client
that disconnects aborts its request, freeing its slot.

**Is it really OpenAI-compatible?**
The official OpenAI Python SDK streams from it in the tests (`tests/server/`), for both
`/v1/completions` and `/v1/chat/completions`, with Server-Sent Events.

**What are TTFT, TPOT and ITL, and why report p99?**
Time to first token (how long before anything appears), time per output token after that,
and the gap between consecutive tokens. Users notice the worst cases, so we report p50 and p99,
not only the mean.
```

- The bridge (checked against its code), compatibility, and the latency metrics.

**2. Evaluation** (lines 113–137)

```markdown
**Why open-loop load with Poisson arrivals?**
Real users don't wait for each other. A closed loop (send the next request when one finishes)
hides overload, because a slow server slows the load too. BurstGPT replays real burstiness.

**How do you make benchmarks reproducible?**
`docs/benchmarking.md`: warmup, 3 repeats, mean ± 95% confidence interval, fixed seeds, one GPU
type (T4). Every results file records the machine, library versions, git commit and server
configuration, and every table and chart is regenerated from those files.

**How is the maximum number of users measured?**
Bisection on the number of simultaneous requests: the largest number that all complete
without preemption under the cap, compared against the prediction from bytes per token.

**How is energy measured, and what does "net" mean?**
NVML's GPU energy counter before and after each run (joules). Idle power is measured once
with the server up and no requests; net energy subtracts idle × duration. Tokens per joule
divides output tokens by energy. GPU only: the CPU and memory are not counted.

**Why are some numbers labelled informal?**
They come from a laptop (Apple CPU/GPU, float32). Official numbers come only from the T4
protocol. Nothing is reported before it is measured, and the README says which is which.

**What would you measure next?**
The energy runs and the policy sweeps on the T4 (notebook cells 11 and 12), then the quality
table with FP16 weights on the T4.
```

- Open loop, reproducibility, max users, energy, informal numbers, and what's next.

### Step 4: Rehearse together (15 min)

**1. Check the links and the formatting**

Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them.

```bash
pytest -q
ruff check .
```

**2. The full rehearsal**

All three of you, 20 minutes: each asks another track's questions at random, answers name their evidence. Then the demo once through with a timer. Fix what failed, and commit.

### Step 5: Save and share your work (7 min)

**1. Write your notes**

In `notes/c/W8D5.md`: the benchmarking crime your results are most exposed to, and your answer.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/qa.md
Untracked files:
  notes/c/W8D5.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/qa.md notes/c/W8D5.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs: Track C's questions and answers for the final review"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w8d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs: Track C's questions and answers for the final review (C-W8-D5)" --body "Adds Track C's questions and answers (checked against the code) to docs/qa.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Name three benchmarking crimes.**

Any three of: selective benchmarking (only favourable cases), no variance/error bars, improper or missing baselines, relative numbers without absolute ones, unrepresentative workloads, unlabelled setups.

**Q: How does Folio's bridge connect async handlers to the synchronous engine?**

One background asyncio task owns the engine and runs each step in a worker thread (asyncio.to_thread), keeping the event loop free; handlers leave add/abort commands applied between steps, and each request reads tokens from its own RequestStream queue.

**Q: Why does a closed-loop load generator hide overload?**

It sends the next request only when one finishes, so a slow server automatically slows the load; real users don't wait for each other.

**Q: What counts as "fits" when bisecting the maximum users?**

All n requests ran together (peak running = n), none was preempted, and every one finished in full.

Needs: B-W8-D5 (docs/qa.md)

## C-W8-D6: Final integration: v1.0

Week 8, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 8 PR, run everything on `main`, rehearse the demo together, and teach each other what you built. Then tag and release v1.0.

### Before you start

- Every PR from this week is approved, or nearly. Bring your notes for the teach-back.

**1. Get the latest code**

Moves you to `main` and downloads everything merged this week.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

### Step 1: Read (6 min)

Read: [Managing releases in a repository](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) by GitHub Docs (docs, checked 2026-11-29)

Sections "About release management" and "Creating a release" (web UI and GitHub CLI).

Look for:

- How a release relates to a tag.
- Release notes and attached assets.
- Creating a release with `gh release create`.

### Step 2: Merge the week and test it together (20 min)

**Project complete: v1.0.** Folio serves OpenAI-compatible requests from a from-scratch Qwen2.5-0.5B with a paged, quantized KV cache (INT8 and INT4 with calibrated keys) and a memory-aware continuous-batching scheduler with two queue policies. The README, design notes, demo and Q&A tell the story, every table regenerates from results/, and all three developers can answer questions about every part. C creates the **v1.0** release.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge in day order within each track; A's quality table before C's README (C quotes it), B's simulation before C's README, and the three docs/qa.md PRs A, then B, then C.

```bash
gh pr merge <number> --squash --delete-branch
```

**3. Get the latest code**

Downloads `main` with everyone's merged work.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**4. Reinstall**

Picks up any new dependencies added this week.

```bash
uv pip install -e ".[dev]"
```

**5. Run every test**

All the fast tests, then the tests that load the real model weights. Everything must pass on `main` before the teach-back.

```bash
pytest -q
pytest -q -m model
```

You should see:

```
... passed
```

### Step 3: Teach-back call (20 min)

About 6 minutes each, as you'd tell an interviewer.

- **A:** perplexity through the cache, the outlier key channels, calibration (+3.9% → +0.1%), INT4 in nibbles and the quality table.
- **B:** FCFS vs SJF with aging, the simulation on the real scheduler (0.27 → 0.71 at 3 requests/s, and what it costs), and the designs for chunked prefill and prefix caching.
- **C:** energy from the NVML counter (total vs net), the energy runs, the v1.0 README and the demo.

### Step 4: Review a teammate's work (10 min)

A reviews C's README numbers against results/, B reviews A's design section, C reviews B's future-work design. Then run the demo once, all together.

### Step 5: Tag the week

**1. Tag the milestone**

A tag is a permanent name for this exact commit. `v1.0` marks the end of Week 8, so anyone can come back to it with `git switch --detach v1.0`.

```bash
git tag -a v1.0 -m "Week 8 milestone"
git push origin v1.0
```

**2. Create the GitHub release**

Turns the tag into a release page that lists every PR merged this week.

```bash
gh release create v1.0 --title "Week 8" --generate-notes
```

### Step 6: Check yourself

**Q: Which three numbers answer Folio's research question?**

Users that fit under the cap per precision (4,531 / 8,788 / 16,112 blocks in 2 GiB for FP16 / INT8 / INT4), the perplexity change (+0.1% INT8, +11.7% INT4 with calibrated keys), and the latency under load from the T4 sweeps.

**Q: Why is this release 1.0 and not 0.8?**

Semantic versioning reserves 0.y.z for development where anything may change. v1.0 marks the finished project: its interfaces, results and documents are what the team will present and stand behind.

**Q: Which numbers in the README are not T4 measurements, and how are they labelled?**

The policy comparison (simulated on the real scheduler) and the laptop perplexity numbers (Apple laptop CPU, informal). Energy stays a placeholder until cell 12 runs.

**Q: What would you build next, and where is it designed?**

Chunked prefill, then prefix caching, which share the prefill-from-position-k groundwork; docs/future-work.md has the designs, first tests and the ordered backlog.

Needs: A-W8-D5 (every Week 8 PR), B-W8-D5 (every Week 8 PR), C-W8-D5 (every Week 8 PR)
