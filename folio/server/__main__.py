"""Serve the real model: python -m folio.server --model models/Qwen2.5-0.5B-Instruct"""

from __future__ import annotations

import argparse

import torch
import uvicorn
from fastapi import FastAPI
from transformers import AutoTokenizer

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import (
    ContinuousScheduler,
    FIFOScheduler,
    Scheduler,
    StaticBatchScheduler,
)
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, CachedRunner, NoCacheRunner
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import ChatRenderer

RUNNERS = {"nocache": NoCacheRunner, "cached": CachedRunner, "batched": BatchedRunner}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Folio's OpenAI-compatible server")
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    ap.add_argument("--runner", default="cached", choices=sorted(RUNNERS))
    ap.add_argument("--scheduler", default="continuous", choices=["fifo", "static", "continuous"])
    ap.add_argument("--max-num-seqs", type=int, default=8, help="requests running at once")
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096, help="tokens per step")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    return ap.parse_args(argv)


def make_scheduler(args: argparse.Namespace) -> Scheduler:
    if args.scheduler == "fifo":
        return FIFOScheduler()
    if args.scheduler == "static":
        return StaticBatchScheduler(args.max_num_seqs, args.max_num_batched_tokens)
    return ContinuousScheduler(args.max_num_seqs, args.max_num_batched_tokens)


def server_config(args: argparse.Namespace) -> dict:
    """How the server was started: shown at GET /v1/engine/config and saved with every result."""
    return {
        "model": args.model,
        "device": args.device,
        "dtype": "float32" if args.device == "cpu" else "float16",
        "runner": args.runner,
        "scheduler": args.scheduler,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
    }


def build_real_app(args: argparse.Namespace) -> FastAPI:
    """Tokenizer + our Qwen2 + a model runner + B's engine + C's async bridge, as one app."""
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = Qwen2ForCausalLM.from_pretrained(args.model, dtype=dtype, device=args.device)
    runner = RUNNERS[args.runner](model)
    engine = LLMEngine(runner, scheduler=make_scheduler(args), tokenizer=tokenizer)
    return create_app(
        AsyncEngine(engine, tokenizer),
        renderer=ChatRenderer(args.model),
        server_config=server_config(args),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    uvicorn.run(build_real_app(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
