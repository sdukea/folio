"""How much does the KV cache buy, and how close is decode to the memory-bandwidth limit?

Run: python scripts/bench_cache.py [--device cpu|mps|cuda] [--peak-gbps 320]
Writes results/cache_speedup/<hostname>.json.
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import time
from pathlib import Path

import torch

from folio.bench.env import environment
from folio.model.generate import generate_cached, greedy_generate
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.utils.memory import bytes_per_decode_step

MODEL = "models/Qwen2.5-0.5B-Instruct"
PROMPT = list(range(1000, 1032))  # 32 arbitrary token ids: the content doesn't matter for timing


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed(fn, new_tokens: int, device: str) -> float:
    sync(device)
    start = time.perf_counter()
    fn(PROMPT, new_tokens)
    sync(device)
    return time.perf_counter() - start


def measure_tpot(fn, new_tokens: int, device: str, repeats: int = 3) -> float:
    """Seconds per output token after the first, as in hf_baseline.py."""
    timed(fn, 4, device)  # warm-up
    first = statistics.median(timed(fn, 1, device) for _ in range(repeats))
    total = statistics.median(timed(fn, new_tokens, device) for _ in range(repeats))
    return (total - first) / (new_tokens - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--peak-gbps", type=float, help="the device's memory bandwidth, e.g. 320 for a T4"
    )
    args = ap.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    model = Qwen2ForCausalLM.from_pretrained(MODEL, dtype=dtype, device=args.device)
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    kv_per_token = 2 * 24 * 2 * 64 * model.model.embed_tokens.weight.element_size()
    no_eos = frozenset()  # never stop early: we want exactly new_tokens tokens
    runners = {
        "no cache": lambda prompt, n: greedy_generate(model, prompt, n, eos_ids=no_eos),
        "kv cache": lambda prompt, n: generate_cached(model, prompt, n, eos_ids=no_eos),
    }

    rows = []
    for new_tokens in (64, 256):
        for name, fn in runners.items():
            tpot = measure_tpot(fn, new_tokens, args.device)
            row = {"runner": name, "new_tokens": new_tokens, "tpot_ms": round(tpot * 1000, 2)}
            if name == "kv cache":  # bytes read per step, at the average context length
                context = len(PROMPT) + new_tokens // 2
                gbps = bytes_per_decode_step(weight_bytes, context, kv_per_token) / tpot / 1e9
                row["achieved_gbps"] = round(gbps, 1)
                if args.peak_gbps:
                    row["mbu"] = round(gbps / args.peak_gbps, 3)  # memory-bandwidth utilization
            rows.append(row)
            print(row)

    out = Path("results/cache_speedup") / f"{socket.gethostname()}-{args.device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"environment": environment(), "results": rows}, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
