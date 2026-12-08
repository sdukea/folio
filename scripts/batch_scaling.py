"""How does one decode step's time grow with the number of sequences in the batch?

Run: python scripts/batch_scaling.py [--device cpu|mps|cuda]
Uses Hugging Face's model with its KV cache, so it measures pure decode steps.
"""

from __future__ import annotations

import argparse
import copy
import statistics
import time

import torch
from transformers import AutoModelForCausalLM

MODEL = "models/Qwen2.5-0.5B-Instruct"


def pick_device(name: str | None) -> str:
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def time_decode_step(model, batch_size: int, device: str, prefix_len: int = 32, repeats: int = 7):
    """Median seconds for one forward pass producing one token for each of batch_size sequences."""
    prefix = torch.randint(0, 150_000, (batch_size, prefix_len), device=device)
    cache = model(prefix, use_cache=True).cache  # prefill: fill the KV cache once
    nxt = torch.randint(0, 150_000, (batch_size, 1), device=device)
    times = []
    for _ in range(repeats):
        step_cache = copy.deepcopy(cache)  # each repeat starts from the same 32-token cache
        sync(device)
        start = time.perf_counter()
        model(nxt, cache=step_cache, use_cache=True)  # one decode step
        sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device")
    args = ap.parse_args()
    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    time_decode_step(model, 1, device)  # warm-up
    print(f"device: {device}\n{'batch':>5}  {'step ms':>8}  {'tokens/s':>9}  {'vs batch 1':>10}")
    base = None
    for batch in (1, 2, 4, 8, 16):
        t = time_decode_step(model, batch, device)
        base = base or t
        print(f"{batch:>5}  {t * 1000:>8.1f}  {batch / t:>9.0f}  {t / base:>9.2f}x")


if __name__ == "__main__":
    main()
