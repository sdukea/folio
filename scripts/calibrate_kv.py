"""Measure per-channel key scales on WikiText-2 train and save them for --kv-calibration.

python scripts/calibrate_kv.py --tokens 1024
"""

from __future__ import annotations

import argparse

import pyarrow.parquet as pq

from folio.model.qwen2 import Qwen2ForCausalLM
from folio.quality.calibrate import calibrate_key_scales, save_key_scales


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train", default="data/raw/wikitext2/train.parquet")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--out", default="results/kv-calibration.pt")
    args = ap.parse_args(argv)
    model = Qwen2ForCausalLM.from_pretrained(args.model)
    lines = pq.read_table(args.train).column("text").to_pylist()
    ids = AutoTokenizer.from_pretrained(args.model)("".join(lines[:2_000]))["input_ids"]
    scales = calibrate_key_scales(model, ids[: args.tokens])
    save_key_scales(scales, args.out)
    ratio = (scales.amax(dim=-1) / scales.median(dim=-1).values).max()
    print(f"wrote {args.out}: {tuple(scales.shape)}, largest channel / median = {ratio:.0f}x")


if __name__ == "__main__":
    main()
