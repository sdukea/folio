"""Profile steady-state decode steps of the paged engine with torch.profiler.

    python scripts/profile_decode.py --device cpu --requests 12 --steps 5

Prints the top operators by self time and saves the table (and a Chrome trace you can open
at https://ui.perfetto.dev) under results/profiles/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from folio.engine.factory import build_paged_engine
from folio.interfaces import SamplingParams
from folio.model.qwen2 import Qwen2ForCausalLM


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    ap.add_argument("--requests", type=int, default=12, help="sequences decoding together")
    ap.add_argument("--prompt-tokens", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=10, help="decode steps before profiling")
    ap.add_argument("--steps", type=int, default=5, help="decode steps to profile")
    ap.add_argument("--out-dir", default="results/profiles")
    return ap.parse_args(argv)


def steady_decode_engine(model, requests: int, prompt_tokens: int, warmup: int):
    """An engine with `requests` sequences all decoding, after `warmup` decode steps."""
    engine = build_paged_engine(model, kv_budget_bytes=512 * 2**20, max_num_seqs=requests)
    params = SamplingParams(temperature=0, max_tokens=10_000, ignore_eos=True)
    for i in range(requests):
        engine.add_request(f"r{i}", [(i + t) % 1000 + 1 for t in range(prompt_tokens)], params)
    while engine.scheduler.waiting:  # prefill steps, until everyone is running
        engine.step()
    for _ in range(warmup):  # the first steps are slower (allocator, caches): skip them
        engine.step()
    return engine


def profile_decode(engine, steps: int, device: str) -> profile:
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    with profile(activities=activities, record_shapes=True) as prof:
        for _ in range(steps):
            with record_function("folio.step"):
                engine.step()
            if device == "cuda":
                torch.cuda.synchronize()  # GPU work is asynchronous: wait so it is counted
    return prof


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    model = Qwen2ForCausalLM.from_pretrained(args.model, dtype=dtype, device=args.device)
    engine = steady_decode_engine(model, args.requests, args.prompt_tokens, args.warmup)
    prof = profile_decode(engine, args.steps, args.device)
    key = "self_cuda_time_total" if args.device == "cuda" else "self_cpu_time_total"
    table = prof.key_averages().table(sort_by=key, row_limit=25)
    print(table)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"decode-{args.device}.txt"
    path.write_text(table)
    prof.export_chrome_trace(str(out / f"decode-{args.device}.trace.json"))
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
