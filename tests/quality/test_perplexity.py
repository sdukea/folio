import math
from pathlib import Path

import pytest
import torch

from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner
from folio.quality.perplexity import kv_perplexity, window_nll

QWEN = Path("models/Qwen2.5-0.5B-Instruct")
TEXT = Path("data/processed/wikitext2_test.txt")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def token_ids(n: int, seed: int = 0) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, tiny_config().vocab_size, (n,), generator=g).tolist()


def test_decode_through_cache_equals_full_forward():
    model, ids = tiny_model(), token_ids(40)
    nll = window_nll(PagedRunner(model, num_blocks=8), ids, prefill=5)
    with torch.no_grad():  # the whole sequence in one forward pass, no cache at all
        logits = model(torch.tensor(ids), torch.arange(len(ids)))
    expected = torch.nn.functional.cross_entropy(
        logits[4:-1].float(), torch.tensor(ids[5:]), reduction="none"
    )
    assert len(nll) == 35
    torch.testing.assert_close(torch.tensor(nll), expected, atol=1e-4, rtol=1e-4)


def test_window_arithmetic():
    result = kv_perplexity(tiny_model(), token_ids(150), window=64, prefill=16)
    assert result["windows"] == 2  # 150 tokens hold two full windows of 64
    assert result["tokens_scored"] == 2 * (64 - 16)
    assert result["perplexity"] == pytest.approx(math.exp(result["mean_nll"]))


def test_int8_close_to_full_precision():
    model, ids = tiny_model(), token_ids(130)
    full = kv_perplexity(model, ids, "auto", window=64, prefill=8)
    int8 = kv_perplexity(model, ids, "int8", window=64, prefill=8)
    assert int8["perplexity"] != full["perplexity"]  # the cache really is quantized
    assert int8["perplexity"] == pytest.approx(full["perplexity"], rel=0.02)


@pytest.mark.parametrize("prefill, window", [(0, 64), (64, 64)])
def test_bad_prefill(prefill, window):
    with pytest.raises(ValueError, match="prefill"):
        kv_perplexity(tiny_model(), token_ids(100), window=window, prefill=prefill)


@pytest.mark.model
def test_qwen_wikitext_int8():
    from transformers import AutoTokenizer

    model = Qwen2ForCausalLM.from_pretrained(QWEN)
    ids = AutoTokenizer.from_pretrained(QWEN)(TEXT.read_text()[:20_000])["input_ids"]
    full = kv_perplexity(model, ids, "auto", window=256, prefill=32, max_windows=1)
    int8 = kv_perplexity(model, ids, "int8", window=256, prefill=32, max_windows=1)
    assert 3 < full["perplexity"] < 40  # a real language model on real English text
    # One scale per 64 values costs Qwen several percent: its keys have a few huge channels
    # (A-W8-D2 measures why and fixes it). This bound catches a broken pool, not a small loss.
    assert int8["perplexity"] != full["perplexity"]
    assert int8["perplexity"] < full["perplexity"] * 1.10
