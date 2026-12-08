"""Pin Folio's KV-cache memory numbers for Qwen2.5-0.5B-Instruct."""

import pytest

from folio.utils.memory import (
    FP16,
    INT4,
    INT8,
    blocks_for_budget,
    bytes_per_decode_step,
    head_dim,
    kv_bytes_per_token,
)

# The fields we need, copied from models/Qwen2.5-0.5B-Instruct/config.json.
# Tests never read files or the network, so they run the same everywhere.
QWEN = {
    "hidden_size": 896,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "num_hidden_layers": 24,
}

KV_BUDGET_2GIB = 890_982_656  # 2 GiB minus weights and the activation reserve


def test_head_dim():
    assert head_dim(QWEN) == 64


def test_head_dim_rejects_uneven_split():
    with pytest.raises(ValueError):
        head_dim({**QWEN, "num_attention_heads": 15})


def test_kv_bytes_fp16():
    assert kv_bytes_per_token(QWEN) == 12_288


def test_kv_bytes_int8_with_scales():
    assert kv_bytes_per_token(QWEN, INT8, scale_bytes=2) == 6_336


def test_kv_bytes_int4_with_scales():
    assert kv_bytes_per_token(QWEN, INT4, scale_bytes=2) == 3_264


def test_mha_would_be_7x():
    mha = {**QWEN, "num_key_value_heads": 14}
    assert kv_bytes_per_token(mha) == 86_016 == 7 * kv_bytes_per_token(QWEN)


def test_blocks_for_budget():
    assert blocks_for_budget(KV_BUDGET_2GIB, kv_bytes_per_token(QWEN, FP16)) == 4_531
    assert blocks_for_budget(KV_BUDGET_2GIB, 6_336) == 8_788
    assert blocks_for_budget(KV_BUDGET_2GIB, 3_264) == 17_060


def test_bytes_per_decode_step():
    weights = 988_065_536  # 494,032,768 parameters x 2 bytes
    assert bytes_per_decode_step(weights, 512, 12_288) == weights + 6_291_456 == 994_356_992
