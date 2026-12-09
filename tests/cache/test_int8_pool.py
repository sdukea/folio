from pathlib import Path

import pytest
import torch

from folio.cache.paged import Int8PagedKVPool, PagedKVPool, dequantize_int8, quantize_int8
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def test_round_trip_error_is_at_most_half_a_step():
    x = torch.randn(100, 2, 64) * 3
    q, scale = quantize_int8(x)
    assert q.dtype == torch.int8 and scale.shape == (100, 2)
    back = dequantize_int8(q, scale, torch.float32)
    step = scale.float().unsqueeze(-1)  # one int8 step is worth `scale`
    assert ((back - x).abs() <= 0.51 * step).all()  # 0.01: the stored scale is rounded to FP16


def test_zero_head_does_not_divide_by_zero():
    q, scale = quantize_int8(torch.zeros(3, 2, 8))
    assert torch.isfinite(scale.float()).all() and (q == 0).all()


def test_qwen_bytes_per_block():
    pool = Int8PagedKVPool(24, 1, 16, 2, 64)  # Qwen's dims, one block
    assert pool.bytes_per_block == 101_376  # 16 tokens x 6,336 B
    assert PagedKVPool(24, 1, 16, 2, 64).bytes_per_block == 196_608  # FP16, for comparison


def test_write_then_gather():
    pool = Int8PagedKVPool(1, 4, 4, 2, 8, torch.float32)
    k, v = torch.randn(6, 2, 8), torch.randn(6, 2, 8)
    pool.write(0, k, v, torch.tensor([8, 9, 10, 11, 4, 5]))  # block 2, then block 1
    gk, gv = pool.gather(0, torch.tensor([2, 1]), 6)
    torch.testing.assert_close(gk, k, atol=0.05, rtol=0.05)
    torch.testing.assert_close(gv, v, atol=0.05, rtol=0.05)
    bk, _ = pool.gather_batch(0, torch.tensor([[2, 1]]), 6)
    torch.testing.assert_close(bk[0], gk)


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def test_int8_holds_almost_twice_the_blocks():
    model = tiny_model()
    fp = build_paged_engine(model, kv_budget_bytes=2**20)
    int8 = build_paged_engine(model, kv_budget_bytes=2**20, kv_dtype="int8")
    ratio = int8.runner.pool.num_blocks / fp.runner.pool.num_blocks
    assert ratio == pytest.approx(
        kv_bytes_per_token(model) / kv_bytes_per_token(model, "int8"), rel=0.01
    )


def test_int8_engine_runs_to_the_end():
    engine = build_paged_engine(tiny_model(), kv_budget_bytes=2**20, kv_dtype="int8")
    for i in range(3):
        engine.add_request(f"r{i}", [i + 1] * (5 + 9 * i), SamplingParams(0, max_tokens=30))
    while engine.has_unfinished():
        engine.step()
    assert all(s.num_output_tokens == 30 for s in engine.seqs.values())
    assert engine.scheduler.block_manager.num_free_blocks == engine.runner.pool.num_blocks


@pytest.mark.model
def test_real_int8_agrees_with_fp_at_first():
    """INT8 changes the numbers slightly, so long greedy runs may diverge; the start must not."""
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    questions = ["What is a KV cache?", "Explain paging in operating systems."]
    prompts = [
        tok.encode(tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        ))
        for q in questions
    ]  # fmt: skip
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    outputs = {}
    for kv_dtype in ("auto", "int8"):
        engine = build_paged_engine(model, kv_budget_bytes=64 * 2**20, kv_dtype=kv_dtype)
        for i, p in enumerate(prompts):
            engine.add_request(f"r{i}", p, SamplingParams(temperature=0, max_tokens=8))
        while engine.has_unfinished():
            engine.step()
        outputs[kv_dtype] = {r: s.output_token_ids for r, s in engine.seqs.items()}
    assert outputs["int8"] == outputs["auto"]
