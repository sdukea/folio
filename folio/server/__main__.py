"""Serve the real model: python -m folio.server --model models/Qwen2.5-0.5B-Instruct"""

from __future__ import annotations

import argparse

import torch
import uvicorn
from fastapi import FastAPI
from transformers import AutoTokenizer

from folio.engine.engine import LLMEngine
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import CachedRunner, NoCacheRunner
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import ChatRenderer

RUNNERS = {"nocache": NoCacheRunner, "cached": CachedRunner}


def build_real_app(model_dir: str, device: str = "cpu", runner: str = "cached") -> FastAPI:
    """Tokenizer + our Qwen2 + a model runner + B's engine + C's async bridge, as one app."""
    dtype = torch.float32 if device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = Qwen2ForCausalLM.from_pretrained(model_dir, dtype=dtype, device=device)
    engine = LLMEngine(RUNNERS[runner](model), tokenizer=tokenizer)
    return create_app(AsyncEngine(engine, tokenizer), renderer=ChatRenderer(model_dir))


def main() -> None:
    ap = argparse.ArgumentParser(description="Folio's OpenAI-compatible server")
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    ap.add_argument("--runner", default="cached", choices=sorted(RUNNERS))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app = build_real_app(args.model, args.device, args.runner)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
