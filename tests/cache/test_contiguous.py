import pytest
import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.utils.memory import kv_bytes_per_token


def small_cache(max_len: int = 8) -> ContiguousKVCache:
    return ContiguousKVCache(
        num_layers=2, max_len=max_len, num_kv_heads=2, head_dim=4, dtype=torch.float32
    )


def test_write_read_roundtrip():
    cache = small_cache()
    k, v = torch.randn(5, 2, 4), torch.randn(5, 2, 4)
    cache.write(1, k[:3], v[:3], start=0)  # a 3-token prompt
    cache.write(1, k[3:], v[3:], start=3)  # then 2 more tokens
    k_read, v_read = cache.read(1, 5)
    assert torch.equal(k_read, k) and torch.equal(v_read, v)
    assert cache.length == 5


def test_read_is_view():
    cache = small_cache()
    cache.write(0, torch.ones(2, 2, 4), torch.ones(2, 2, 4), start=0)
    k_read, _ = cache.read(0, 2)
    assert k_read.untyped_storage().data_ptr() == cache.k.untyped_storage().data_ptr()


def test_bytes_match_formula():
    cfg = {
        "hidden_size": 896,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "num_hidden_layers": 24,
    }
    with torch.device("meta"):
        cache = ContiguousKVCache(24, 2048, 2, 64, dtype=torch.float16, device="meta")
    assert cache.bytes == 25_165_824 == kv_bytes_per_token(cfg) * 2048  # 24 MiB


def test_overflow_and_overread_raise():
    cache = small_cache(max_len=4)
    with pytest.raises(ValueError):
        cache.write(0, torch.zeros(5, 2, 4), torch.zeros(5, 2, 4), start=0)
    with pytest.raises(ValueError):
        cache.read(0, 1)
