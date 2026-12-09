import torch

from folio.cache.paged import PagedKVPool
from folio.cache.paged_store import PagedCacheStore, padded_tables
from folio.interfaces import AttnMetadata
from folio.model.attention import Qwen2Attention
from folio.model.config import tiny_config


def test_padded_tables():
    assert padded_tables([[3], [5, 1, 7], [2, 4]]) == [[3, 0, 0], [5, 1, 7], [2, 4, 0]]


def test_read_batch_matches_gather():
    pool = PagedKVPool(1, 8, 4, 2, 8, torch.float32)
    pool.k.normal_()
    pool.v.normal_()
    store = PagedCacheStore(pool)
    tables = [[3], [5, 1, 7]]
    store.batch_tables = torch.tensor(padded_tables(tables))
    k, v = store.read_batch(0, 10)
    assert k.shape == (2, 10, 2, 8)
    k1, _ = pool.gather(0, torch.tensor(tables[1]), 10)
    torch.testing.assert_close(k[1], k1)  # same values as the one-sequence path


def test_batched_decode_equals_loop():
    """The batched path and the per-sequence loop give the same attention output."""
    cfg = tiny_config()
    attn = Qwen2Attention(cfg).eval()
    pool = PagedKVPool(1, 16, 4, cfg.num_key_value_heads, cfg.head_dim, torch.float32)
    pool.k.normal_()
    pool.v.normal_()
    store = PagedCacheStore(pool)
    tables, lens = [[2, 9], [4, 11, 6, 1], [7]], [6, 15, 3]  # very different lengths
    store.block_tables = {f"r{i}": torch.tensor(t) for i, t in enumerate(tables)}
    store.batch_tables = torch.tensor(padded_tables(tables))
    q = torch.randn(3, cfg.num_attention_heads, cfg.head_dim)
    meta = AttnMetadata(
        is_prefill=False,
        seq_lens=torch.tensor(lens, dtype=torch.int32),
        query_lens=torch.ones(3, dtype=torch.int32),
        cu_query_lens=torch.arange(4, dtype=torch.int32),
    )
    batched = attn._decode_packed(q, meta, store, ["r0", "r1", "r2"], 0)
    loop = attn._decode_packed(q, meta, OneAtATime(store), ["r0", "r1", "r2"], 0)
    torch.testing.assert_close(batched, loop, atol=1e-5, rtol=1e-5)


class OneAtATime:
    """The same store without read_batch, so attention falls back to its per-sequence loop."""

    def __init__(self, store: PagedCacheStore) -> None:
        self.store = store

    def read(self, layer: int, request_id: str, end: int):
        return self.store.read(layer, request_id, end)
