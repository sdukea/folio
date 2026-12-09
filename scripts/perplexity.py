"""WikiText-2 perplexity with each KV precision.

    python scripts/perplexity.py --device cpu --windows 4

Needs the weights (scripts/download_data.sh --model) and data/processed/wikitext2_test.txt
(scripts/preprocess_data.py). On a T4 use --device cuda (FP16 weights).
"""

from __future__ import annotations

import argparse
import json

import torch

from folio.model.qwen2 import Qwen2ForCausalLM
from folio.quality.calibrate import load_key_scales
from folio.quality.perplexity import kv_perplexity


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--text", default="data/processed/wikitext2_test.txt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--kv-dtypes", nargs="+", default=["auto", "int8", "int4"])
    ap.add_argument("--kv-calibration", help="key scales from scripts/calibrate_kv.py")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--prefill", type=int, default=64)
    ap.add_argument("--windows", type=int, default=4, help="windows to score (None: all)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    from transformers import AutoTokenizer

    args = parse_args(argv)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(args.model, dtype=dtype, device=args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    with open(args.text) as f:
        ids = tokenizer(f.read())["input_ids"]
    scales = load_key_scales(args.kv_calibration) if args.kv_calibration else None
    rows = []
    for kv_dtype in args.kv_dtypes:
        key_scales = scales if kv_dtype != "auto" else None  # FP16 has nothing to calibrate
        row = kv_perplexity(
            model, ids, kv_dtype, args.window, args.prefill, args.windows, key_scales
        )
        row["weights"] = str(dtype).removeprefix("torch.")
        rows.append(row)
        print(json.dumps(row))
    return rows


if __name__ == "__main__":
    main()
