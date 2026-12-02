"""How big are real requests, in tokens and in KV-cache bytes?

Run: python scripts/request_sizes.py
Reads the Azure conversation trace prepared by scripts/preprocess_data.py.
"""

import numpy as np
import pyarrow.parquet as pq

TRACE = "data/processed/azure_conv.parquet"
BYTES_PER_TOKEN = 12_288  # 2 (K, V) x 24 layers x 2 KV heads x 64 head_dim x 2 bytes (FP16)
MIB = 2**20
GIB = 2**30


def kv_bytes(num_tokens: int, bytes_per_token: int = BYTES_PER_TOKEN) -> int:
    """FP16 KV-cache bytes for a sequence of `num_tokens` tokens (Qwen2.5-0.5B)."""
    return num_tokens * bytes_per_token


def main() -> None:
    table = pq.read_table(TRACE)
    prompt = np.asarray(table.column("context_tokens"))
    output = np.asarray(table.column("generated_tokens"))
    total = prompt + output
    print(f"{len(total):,} requests in {TRACE}\n")
    print(f"{'':6}{'prompt':>8}{'output':>8}{'total':>8}{'KV cache':>13}{'fit in 1 GiB':>14}")
    for p in (50, 90, 99):
        size = int(np.percentile(total, p))
        kv = kv_bytes(size)
        row = f"p{p:<5}{np.percentile(prompt, p):>8,.0f}{np.percentile(output, p):>8,.0f}{size:>8,}"
        print(f"{row}{kv / MIB:>9.1f} MiB{GIB // kv:>14,}")


if __name__ == "__main__":
    main()
