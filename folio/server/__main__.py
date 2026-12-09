"""Serve the real model: python -m folio.server --model models/Qwen2.5-0.5B-Instruct"""

from __future__ import annotations

import argparse

import torch
import uvicorn
from fastapi import FastAPI
from transformers import AutoTokenizer

from folio.engine.budget import MemoryBudget, parse_size, weight_bytes
from folio.engine.engine import LLMEngine
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.engine.policy import make_policy
from folio.engine.scheduler import (
    ContinuousScheduler,
    FIFOScheduler,
    Scheduler,
    StaticBatchScheduler,
)
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, CachedRunner, NoCacheRunner, PagedRunner
from folio.quality.calibrate import load_key_scales
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import ChatRenderer, PlainRenderer

RUNNERS = {
    "nocache": NoCacheRunner,
    "cached": CachedRunner,
    "batched": BatchedRunner,
    "paged": PagedRunner,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Folio's OpenAI-compatible server")
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    ap.add_argument("--runner", default="cached", choices=sorted(RUNNERS))
    ap.add_argument("--scheduler", default="continuous", choices=["fifo", "static", "continuous"])
    ap.add_argument(
        "--queue-policy", default="fcfs", choices=["fcfs", "sjf"], help="who starts first"
    )
    ap.add_argument(
        "--aging", type=float, default=100.0, help="SJF aging, prompt tokens per second"
    )
    ap.add_argument("--max-num-seqs", type=int, default=8, help="requests running at once")
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096, help="tokens per step")
    ap.add_argument("--memory", default="2GiB", help="memory cap for --runner paged, e.g. 2GiB")
    ap.add_argument(
        "--activation-reserve", default="256MiB", help="part of the cap kept for activations"
    )
    ap.add_argument("--watermark", type=float, default=0.01, help="share of blocks kept free")
    ap.add_argument("--max-model-len", type=int, default=None, help="prompt + output limit")
    ap.add_argument(
        "--kv-mode", default="paged", choices=["paged", "reserved"], help="see BlockManager"
    )
    ap.add_argument(
        "--kv-dtype", default="auto", choices=["auto", "int8", "int4"], help="KV precision"
    )
    ap.add_argument("--kv-calibration", help="key scales from scripts/calibrate_kv.py (int8/int4)")
    ap.add_argument("--max-waiting", type=int, default=None, help="queue length before 429")
    ap.add_argument("--tiny", action="store_true", help="tiny random model: for CI smoke tests")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    return ap.parse_args(argv)


def make_scheduler(args: argparse.Namespace) -> Scheduler:
    if args.scheduler == "fifo":
        return FIFOScheduler()
    if args.scheduler == "static":
        return StaticBatchScheduler(args.max_num_seqs, args.max_num_batched_tokens)
    return ContinuousScheduler(
        args.max_num_seqs,
        args.max_num_batched_tokens,
        queue_policy=make_policy(args.queue_policy, args.aging),
    )


def server_config(args: argparse.Namespace, memory: dict | None = None) -> dict:
    """How the server was started: shown at GET /v1/engine/config and saved with every result."""
    return {
        "model": args.model,
        "device": args.device,
        "dtype": "float32" if args.device == "cpu" else "float16",
        "runner": args.runner,
        "scheduler": args.scheduler,
        "queue_policy": args.queue_policy,
        "aging": args.aging if args.queue_policy == "sjf" else None,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "kv_mode": args.kv_mode,
        "kv_dtype": args.kv_dtype,
        "kv_calibration": args.kv_calibration,
        "watermark": args.watermark,
        "max_model_len": args.max_model_len,
        "max_waiting": args.max_waiting,
        "memory": memory,  # the budget breakdown, for --runner paged only
    }


def build_real_app(args: argparse.Namespace) -> FastAPI:
    """Tokenizer + our Qwen2 + a model runner + B's engine + C's async bridge, as one app."""
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = Qwen2ForCausalLM.from_pretrained(args.model, dtype=dtype, device=args.device)
    memory = None
    if args.runner == "paged":  # the block manager owns KV memory, so the factory wires it
        budget = MemoryBudget(
            parse_size(args.memory), weight_bytes(model), parse_size(args.activation_reserve)
        )
        block_bytes = 16 * kv_bytes_per_token(model, args.kv_dtype)
        budget.check(1, block_bytes)  # fail at startup, not on the first request
        memory = budget.report(block_bytes)
        engine = build_paged_engine(
            model,
            tokenizer,
            kv_budget_bytes=budget.kv_bytes,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            watermark=args.watermark,
            max_model_len=args.max_model_len,
            max_waiting=args.max_waiting,
            kv_mode=args.kv_mode,
            kv_dtype=args.kv_dtype,
            key_scales=load_key_scales(args.kv_calibration) if args.kv_calibration else None,
            queue_policy=make_policy(args.queue_policy, args.aging),
        )
    else:
        engine = LLMEngine(
            RUNNERS[args.runner](model),
            scheduler=make_scheduler(args),
            tokenizer=tokenizer,
            max_model_len=args.max_model_len,
            max_waiting=args.max_waiting,
        )
    return create_app(
        AsyncEngine(engine, tokenizer),
        renderer=ChatRenderer(args.model),
        server_config=server_config(args, memory),
    )


class CharTokenizer:
    """A stand-in tokenizer for the tiny model: one token per character, no files needed."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 256 for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(97 + i % 26) for i in ids)


def build_tiny_app(args: argparse.Namespace) -> FastAPI:
    """The whole real stack with a tiny random model: fast enough for CI, no downloads."""
    model = Qwen2ForCausalLM(tiny_config(), max_positions=4096)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    tokenizer = CharTokenizer()
    runner = BatchedRunner(model.eval())
    engine = LLMEngine(runner, scheduler=make_scheduler(args), tokenizer=tokenizer)
    config = {**server_config(args), "model": "tiny-random", "runner": "batched"}
    return create_app(
        AsyncEngine(engine, tokenizer), renderer=PlainRenderer(), server_config=config
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    app = build_tiny_app(args) if args.tiny else build_real_app(args)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
