# Resume bullets

Every number links back to a results file or a test, so each bullet survives "how did you
measure that?". Laptop numbers are labelled informal; official ones come from the T4.

## Model & Quantization (Track A)

- Implemented Qwen2.5-0.5B's forward pass from scratch in PyTorch (RMSNorm, RoPE, grouped-query
  attention, SwiGLU); greedy output matches Hugging Face token for token (`tests/model/`).
- Built a paged KV cache (16-token blocks, block tables, slot mapping) and replaced 288
  per-sequence attention calls per step with one batched call per layer: decode step
  114.8 → 72.7 ms, 37% faster (laptop CPU, informal; `docs/design.md`).
- Designed INT8 and INT4 KV caches (INT4: two codes per byte, a scale per 32 values) that fit
  1.94× and 3.56× more tokens per GiB (`folio/cache/paged.py`).
- Found that Qwen's key outlier channels caused all of INT8's quality loss, and fixed it with
  offline per-channel key calibration: perplexity change +3.9% → +0.1% (INT8) and
  +189% → +11.7% (INT4) on WikiText-2 (`results/quality.json`; laptop CPU, informal).
