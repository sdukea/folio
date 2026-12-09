from pathlib import Path

import pytest
import torch

from folio.cache.paged import (
    Int4PagedKVPool,
    Int8PagedKVPool,
    PagedKVPool,
    pack_int4,
    unpack_int4,
)
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.quality.calibrate import calibrate_key_scales, load_key_scales, save_key_scales
from folio.quality.perplexity import kv_perplexity

QWEN = Path("models/Qwen2.5-0.5B-Instruct")


def test_pack_unpack_round_trip():
    codes = torch.arange(-7, 8, dtype=torch.int8).repeat(2)[:30].reshape(3, 10)
    packed = pack_int4(codes)
    assert packed.dtype == torch.uint8 and packed.shape == (3, 5)
    assert torch.equal(unpack_int4(packed), codes)


def test_pack_layout():
    # codes -7 (stored 1) then 7 (stored 15): one byte, low nibble first: 0xF1
    assert pack_int4(torch.tensor([-7, 7], dtype=torch.int8)).item() == 0xF1


def test_round_trip_error_within_half_a_step():
    pool = Int4PagedKVPool(1, 4, 16, 2, 64, torch.float32)
    x = torch.randn(10, 2, 64)
    q, scale = pool._quantize(x)
    back = pool._dequantize(q, scale)
    step = scale.float().repeat_interleave(32, dim=-1)  # each value's own group scale
    assert ((back - x).abs() <= 0.51 * step + 1e-6).all()


def test_qwen_bytes_per_block():
    def pool(cls):
        return cls(24, 1, 16, 2, 64, torch.float16)

    assert pool(Int4PagedKVPool).bytes_per_block == 16 * 3_456 == 55_296
    assert pool(Int8PagedKVPool).bytes_per_block == 101_376
    assert pool(PagedKVPool).bytes_per_block == 196_608


def test_write_then_gather():
    pool = Int4PagedKVPool(2, 4, 16, 2, 64, torch.float32)
    k, v = torch.randn(6, 2, 64), torch.randn(6, 2, 64)
    slots = torch.tensor([16, 17, 18, 48, 49, 50])  # blocks 1 and 3
    pool.write(1, k, v, slots)
    gk, gv = pool.gather(1, torch.tensor([1, 3]), 19)
    keep = [0, 1, 2, 16, 17, 18]
    assert (gk[keep] - k).abs().max() < 0.35 and (gv[keep] - v).abs().max() < 0.35
    bk, bv = pool.gather_batch(1, torch.tensor([[1, 3]]), 19)
    torch.testing.assert_close(bk[0], gk)


def test_key_scales_tame_outlier_channels():
    k = torch.randn(32, 2, 64, generator=torch.Generator().manual_seed(0))
    k[..., 5] *= 40  # one huge channel, like Qwen's
    v = torch.zeros_like(k)
    slots = torch.arange(32)
    errors = []
    for scales in (None, k.abs().amax(dim=0)):
        pool = Int4PagedKVPool(1, 2, 16, 2, 64, torch.float32)
        if scales is not None:
            pool.set_key_scales(scales.unsqueeze(0))
        pool.write(0, k, v, slots)
        gk, _ = pool.gather(0, torch.tensor([0, 1]), 32)
        ordinary = [c for c in range(64) if c != 5]
        errors.append((gk - k)[..., ordinary].abs().mean().item())
    assert errors[1] < errors[0] / 3  # ordinary channels get their levels back (~4.5x here)


def test_bad_key_scales():
    pool = Int8PagedKVPool(1, 2, 16, 2, 64)
    with pytest.raises(ValueError, match="positive"):
        pool.set_key_scales(torch.zeros(1, 2, 64))
    with pytest.raises(ValueError):
        pool.set_key_scales(torch.ones(2, 2, 64))


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def test_calibration_shape_and_file(tmp_path):
    model = tiny_model()
    scales = calibrate_key_scales(model, list(range(1, 100)), chunk=40)
    c = tiny_config()
    assert scales.shape == (c.num_hidden_layers, c.num_key_value_heads, c.head_dim)
    assert (scales > 0).all()
    save_key_scales(scales, tmp_path / "k.pt")
    assert torch.equal(load_key_scales(tmp_path / "k.pt"), scales)


def test_int4_engine_holds_more_and_finishes():
    model = tiny_model()
    budget = 64 * 16 * kv_bytes_per_token(model)  # 64 full-precision blocks
    engine = build_paged_engine(model, kv_budget_bytes=budget, kv_dtype="int4")
    assert engine.scheduler.block_manager.allocator.num_blocks > 64 * 3
    for i in range(3):
        engine.add_request(f"r{i}", [i + 1] * 20, SamplingParams(temperature=0, max_tokens=12))
    while engine.has_unfinished():
        engine.step()
    assert all(s.num_output_tokens == 12 for s in engine.seqs.values())
    assert (
        engine.scheduler.block_manager.num_free_blocks
        == engine.scheduler.block_manager.allocator.num_blocks
    )


def test_tiny_perplexity_order():
    model = tiny_model()
    ids = torch.randint(
        0, tiny_config().vocab_size, (130,), generator=torch.Generator().manual_seed(0)
    ).tolist()
    ppl = {
        d: kv_perplexity(model, ids, d, window=64, prefill=8)["perplexity"]
        for d in ("auto", "int4")
    }
    assert ppl["int4"] == pytest.approx(ppl["auto"], rel=0.1)


@pytest.mark.model
def test_qwen_calibrated_quality():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    model = Qwen2ForCausalLM.from_pretrained(QWEN)
    tok = AutoTokenizer.from_pretrained(QWEN)
    train = "".join(
        pq.read_table("data/raw/wikitext2/train.parquet").column("text").to_pylist()[:2_000]
    )
    scales = calibrate_key_scales(model, tok(train)["input_ids"][:1_024])
    ids = tok(Path("data/processed/wikitext2_test.txt").read_text()[:20_000])["input_ids"]

    def ppl(kv_dtype, key_scales=None):
        return kv_perplexity(model, ids, kv_dtype, 256, 32, 1, key_scales)["perplexity"]

    full = ppl("auto")
    assert ppl("int8", scales) < full * 1.01  # calibrated INT8: within 1%
    assert ppl("int4", scales) < ppl("int4")  # calibration helps INT4 a lot
