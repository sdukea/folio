"""Folio's first baseline: Hugging Face generate() on Qwen2.5-0.5B-Instruct, timed.

Run: python scripts/hf_baseline.py [--device cpu|mps|cuda] [--no-cache] [--new-tokens 64]
Prints TTFT, TPOT and tokens per second, and writes results/baseline/<hostname>.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "models/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in two sentences why the sky is blue."


def pick_device(name: str | None) -> str:
    """Use the requested device, or the fastest one available."""
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    """Wait for queued GPU work to finish, so timers measure the work and not just its launch."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed_generate(model, inputs, new_tokens: int, use_cache: bool, device: str):
    """Greedy-generate exactly `new_tokens` tokens. Returns (seconds, output ids)."""
    sync(device)
    start = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=new_tokens,
        min_new_tokens=new_tokens,
        do_sample=False,
        use_cache=use_cache,
    )
    sync(device)
    return time.perf_counter() - start, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--new-tokens", type=int, default=64)
    args = ap.parse_args()
    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.float16
    use_cache = not args.no_cache

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    messages = [{"role": "user", "content": PROMPT}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    timed_generate(model, inputs, 4, use_cache, device)  # warm-up: not measured
    t_first, _ = timed_generate(model, inputs, 1, use_cache, device)  # prefill + first token
    t_all, out = timed_generate(model, inputs, args.new_tokens, use_cache, device)
    tpot = (t_all - t_first) / (args.new_tokens - 1)  # time per output token after the first

    result = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "device": device,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "use_cache": use_cache,
        "prompt_tokens": prompt_len,
        "new_tokens": args.new_tokens,
        "ttft_s": round(t_first, 4),
        "tpot_ms": round(tpot * 1000, 2),
        "tokens_per_s": round(1 / tpot, 1),
        "text": tok.decode(out[0, prompt_len:], skip_special_tokens=True),
    }
    print(json.dumps(result, indent=2))
    suffix = "" if use_cache else "-nocache"
    path = Path("results/baseline") / f"{socket.gethostname()}{suffix}-{args.new_tokens}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
