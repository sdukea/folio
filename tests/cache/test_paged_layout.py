import pytest
import torch

from folio.cache.paged import PagedKVPool, pool_for_budget, slots_for
from folio.model.config import ModelConfig

QWEN = ModelConfig(
    vocab_size=151_936,
    hidden_size=896,
    intermediate_size=4864,
    num_hidden_layers=24,
    num_attention_heads=14,
    num_key_value_heads=2,
    rope_theta=1_000_000.0,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
)  # Qwen2.5-0.5B's numbers, written out so CI needs no downloaded files


def test_slot_example():
    table = [7, 2, 9]  # logical block 0 is physical block 7, block 1 is 2, block 2 is 9
    assert slots_for(table, [37]) == [149]  # block 2 (physical 9), offset 5: 9 * 16 + 5
    assert slots_for(table, list(range(16))) == list(range(112, 128))
    assert slots_for(table, list(range(16, 32))) == list(range(32, 48))
    assert slots_for(table, list(range(32, 37))) == list(range(144, 149))


def test_pool_bytes():
    pool = PagedKVPool(24, 4531, 16, 2, 64, torch.float16, device="meta")  # no memory used
    assert pool.bytes_per_block == 196_608
    assert pool.bytes == 890_830_848


def test_pool_for_budget():
    pool = pool_for_budget(QWEN, 890_982_656, device="meta")
    assert pool.num_blocks == 4531


def test_out_of_table():
    with pytest.raises(IndexError, match="position 16 needs block 1"):
        slots_for([7], [16])
