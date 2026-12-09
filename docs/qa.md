# Questions we expect, and our answers

Every developer must be able to answer every question here, not only their own track's.
Each answer names where to look, so it can be shown, not just said. Rehearse by having
someone from another track ask them in random order.

## Model & Quantization (Track A)

**How do you know your model is correct?**
Greedy output matches Hugging Face token for token on the real weights, and every module
(RMSNorm, RoPE, attention, MLP) matches its Hugging Face counterpart (`tests/model/`).
`scripts/diff_vs_hf.py` compares layer by layer, so a bug shows up in the layer that has it.

**What does the KV cache save, and what does it cost?**
Without it, each new token recomputes attention over the whole sequence. With it, each step
processes one token and reads the stored keys and values. The cost is memory: 12,288 B per
token for Qwen in FP16 (2 × 24 layers × 2 KV heads × 64 × 2 B).

**Why grouped-query attention matters for memory.**
Qwen has 14 query heads but only 2 KV heads, so the cache is 7× smaller than with full
multi-head attention. Batched decode shares each KV head with its 7 query heads without
copying (`enable_gqa=True`).

**Why is paged attention exactly equal to the contiguous cache?**
It stores the same keys and values; only where they live changes. `gather` reassembles a
sequence's blocks in order before attention. Tested: paged = contiguous, and the paged engine
matches Hugging Face (`tests/e2e/test_paged_token_match.py`).

**Why did plain INT8 lose 3.9% perplexity?**
A few key channels in every layer are 30–40× larger than the median, so one absmax scale per
head leaves the ordinary channels with very few codes. Values quantize almost for free.

**How does calibration fix it, and isn't it cheating?**
Keys are divided by fixed per-channel scales before quantizing and multiplied back after.
The scales come from WikiText-2 *train*; perplexity is measured on *test*. Nothing is tuned on
the evaluation text.

**Why groups of 32 for INT4?**
Smaller groups mean an outlier affects fewer values. 32 cost 96 B more per token than 64 and
were less sensitive to the calibration text in our experiments (`docs/design.md`).

**Is the quantized cache faster?**
We claim no speed-up: codes are expanded to float before attention. The win is capacity:
1.94× (INT8) and 3.56× (INT4) the tokens per GiB. A fused kernel is on the backlog.

**How reliable is the quality table?**
1,792 scored tokens of WikiText-2 test on a laptop CPU in float32: informal, and one run with
no error bars. Read +0.1% as "no measurable change", not "slightly worse"; the large gaps
(+3.9%, +189%) are what the table shows. The T4 run with all windows is backlog item 7.
