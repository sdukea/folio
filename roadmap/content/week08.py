"""Week 8 day pages: quality, policies, energy, and v1.0. Perplexity through the cache, INT4 with
calibrated keys, FCFS vs SJF, GPU energy, the final README, design notes, demo and Q&A."""

from common import integration_day
from week01 import CI_CHECKS


def run_tests(path: str, expect: str, explain: str = "") -> dict:
    """Today's tests without the slow real-model ones (those get their own step)."""
    return {"title": "Run today's tests", "cmd": f"pytest {path} -q -m 'not model'",
            "explain": explain or "Runs only today's tests. `-m 'not model'` skips the ones that load the real weights.",
            "expect": expect}


def model_tests(path: str, expect: str = "1 passed") -> dict:
    return {"title": "Run today's real-model test", "cmd": f"pytest {path} -q -m model",
            "explain": "Loads the downloaded Qwen weights and real WikiText-2 text. A minute or two on a laptop CPU.",
            "expect": expect}


DOCS_CHECK = {"title": "Check the links and the formatting", "cmd": "pytest -q\nruff check .",
              "explain": "Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's "
                         "preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them."}

# Readings, carried over from the earlier plan's pages (same links, same sections)
READ_A1 = {"title": "Perplexity of fixed-length models", "author": "Hugging Face Transformers documentation", "type": "docs", "url": "https://huggingface.co/docs/transformers/en/perplexity", "minutes": 10, "what": "Sections \"Calculating PPL with fixed-length models\" and \"Example: Calculating perplexity with GPT-2 in 🤗 Transformers\".", "look_for": ["The definition of perplexity from token log-likelihoods.", "Why disjoint chunks overestimate perplexity and how the sliding window fixes it.", "The stride/target-length logic in the example code (labels set to −100 for context-only tokens)."], "verified": "2026-11-29"}
READ_A2 = {"title": "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (ICML '24)", "author": "Zirui Liu et al.", "type": "paper", "url": "https://arxiv.org/abs/2402.02750", "minutes": 12, "what": "Sections 3.1 \"Preliminary Study of KV Cache Quantization\" and 3.2 \"Why Key and Value Cache Should Quantize Along Different Dimensions?\".", "look_for": ["The visualization of key and value magnitudes per channel and per token.", "Why per-channel key quantization reduces error.", "Why values are better quantized per token (their role in the attention output)."], "verified": "2026-11-29"}
READ_A3 = {"title": "Unlocking Longer Generation with Key-Value Cache Quantization", "author": "Hugging Face blog (Raushan Turganbay)", "type": "article", "url": "https://huggingface.co/blog/kv-cache-quantization", "minutes": 10, "what": "Sections \"Implementation Details\" and \"Comparing performance of fp16 and quantized cache\".", "look_for": ["Why keys and values are quantized per token here, and the residual full-precision window.", "The perplexity comparison on PG-19.", "Memory saved vs speed cost."], "verified": "2026-11-29"}
READ_A4 = {"title": "Technical Writing One: Documents", "author": "Google for Developers", "type": "docs", "url": "https://developers.google.com/tech-writing/one/documents", "minutes": 8, "what": "Sections \"State your document's scope\", \"State your audience\", \"Summarize key points at the start\", \"Write for your audience\" and \"Organize the document to meet your audience's needs\".", "look_for": ["Scope and audience statements.", "Leading with a summary.", "Organizing around readers' needs."], "verified": "2026-11-29"}
READ_A5 = {"title": "Why retrieval practice works", "author": "retrievalpractice.org (Pooja K. Agarwal)", "type": "article", "url": "https://www.retrievalpractice.org/why-it-works", "minutes": 6, "what": "The page's introduction (\"What is retrieval practice?\") and its summary of the research.", "look_for": ["What retrieval practice is.", "Why recalling beats re-reading.", "How to use it in a rehearsal."], "verified": "2026-11-29"}
READ_B1 = {"title": "Operating Systems: Three Easy Pieces, Chapter 7 \"Scheduling: Introduction\"", "author": "Remzi and Andrea Arpaci-Dusseau", "type": "article", "url": "https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf", "minutes": 18, "what": "Sections 7.1 Workload Assumptions through 7.7 Round Robin, and 7.10 Summary.", "look_for": ["Turnaround and response time.", "FIFO's convoy effect.", "SJF and STCF, and why they need job lengths.", "Round robin's trade-off."], "verified": "2026-11-29"}
READ_B2 = {"title": "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving (OSDI '24)", "author": "Yinmin Zhong et al.", "type": "paper", "url": "https://arxiv.org/abs/2401.09670", "minutes": 10, "what": "Section 6.1 \"Experiments Setup\" (the \"Metrics\" paragraph on SLO attainment and goodput) and the latency-requirement discussion in Section 2.3 \"Problems and Opportunities\".", "look_for": ["SLO attainment as the main metric.", "Goodput under a 90% attainment goal.", "Why TTFT and TPOT SLOs differ by application."], "verified": "2026-11-29"}
READ_B3 = {"title": "Automatic Prefix Caching (design)", "author": "vLLM documentation", "type": "docs", "url": "https://docs.vllm.ai/en/latest/design/prefix_caching.html", "minutes": 10, "what": "Sections \"Data Structure\", \"Operations\" (Block Allocation, Free, Eviction (LRU)) and \"Example\".", "look_for": ["What goes into a block's hash.", "How allocation reuses cached blocks.", "Reference counts and LRU eviction of free cached blocks."], "verified": "2026-11-29"}
READ_B4 = {"title": "Documenting Architecture Decisions", "author": "Michael Nygard (Cognitect blog, 2011)", "type": "article", "url": "https://www.cognitect.com/blog/2011/11/15/documenting-architecture-decisions", "minutes": 8, "what": "The whole post: the motivation, the ADR template (Context, Decision, Status, Consequences) and the Experience Report.", "look_for": ["Why decisions get lost without records.", "The four sections and what belongs in each.", "Superseding instead of editing."], "verified": "2026-11-29"}
READ_B5 = {"title": "The Feynman Learning Technique", "author": "Farnam Street", "type": "article", "url": "https://fs.blog/feynman-learning-technique/", "minutes": 6, "what": "Sections \"The Feynman Technique\" (the steps), \"What does it mean to 'know?'\" and \"Discover What You're Missing\".", "look_for": ["The steps of the technique.", "Knowing the name of something vs understanding it.", "Using gaps in your explanation to guide study."], "verified": "2026-11-29"}
READ_C1 = {"title": "The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization", "author": "Jae-Won Chung et al.", "type": "paper", "url": "https://arxiv.org/abs/2505.06371", "minutes": 15, "what": "Sections 2.2 \"Representing Real-World Deployments\" and 2.3 \"Energy Measurement at the Right Granularity\", and 3.1 \"Benchmark Flow\".", "look_for": ["Why a steady-state window represents deployment.", "Run vs request vs token granularity.", "The benchmark's measurement flow."], "verified": "2026-11-29"}
READ_C2 = {"title": "From Words to Watts: Benchmarking the Energy Costs of Large Language Model Inference", "author": "Siddharth Samsi et al.", "type": "paper", "url": "https://arxiv.org/abs/2310.03003", "minutes": 10, "what": "Sections IV-A2 \"Inference Energy\", IV-C \"Energy per Decoded Token: LLaMA 65B\" and IV-D \"Energy per Response: LLaMA 65B\".", "look_for": ["The energy metrics used: per second, per decoded token, per response.", "How configuration (shards, max generation length) changes energy per token.", "How their measurement setup compares to Folio's."], "verified": "2026-11-29"}
READ_C3 = {"title": "Fundamentals of Data Visualization, Chapter 17 \"The principle of proportional ink\"", "author": "Claus O. Wilke", "type": "article", "url": "https://clauswilke.com/dataviz/proportional-ink.html", "minutes": 8, "what": "Sections 17.1 \"Visualizations along linear axes\" and 17.2 \"Visualizations along logarithmic axes\".", "look_for": ["Why bars must start at zero.", "When to use points instead of bars.", "The problem with bars on log scales."], "verified": "2026-11-29"}
READ_C4 = {"title": "How to give a good research talk", "author": "Simon Peyton Jones, John Hughes, John Launchbury (SIGPLAN Notices, 1993)", "type": "paper", "url": "https://simon.peytonjones.org/assets/pdfs/giving-a-talk.pdf", "minutes": 8, "what": "Section 2 \"What to say\", including 2.1 \"Using examples\" and 2.2 \"Pruning: saying enough without saying too much\".", "look_for": ["The audience and the one-thing questions.", "Why examples matter most.", "Non-uniform depth: deep on one part, light on the rest."], "verified": "2026-11-29"}
READ_C5 = {"title": "Systems Benchmarking Crimes", "author": "Gernot Heiser", "type": "article", "url": "https://gernot-heiser.org/benchmarking-crimes.html", "minutes": 10, "what": "Sections \"Benchmarking Crimes\" and \"Benchmarking Best Practice\" (General rules, Test data and results, Statistics).", "look_for": ["Selective benchmarking and improper baselines.", "Reporting variance and absolute numbers.", "Which crimes your own results could be accused of."], "verified": "2026-11-29"}
READ_D6 = {"title": "Managing releases in a repository", "author": "GitHub Docs", "type": "docs", "url": "https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository", "minutes": 6, "what": "Sections \"About release management\" and \"Creating a release\" (web UI and GitHub CLI).", "look_for": ["How a release relates to a tag.", "Release notes and attached assets.", "Creating a release with `gh release create`."], "verified": "2026-11-29"}

# ============================================================ TRACK A texts
A_W8_D1_MD = """**What quality means here.** A quantized KV cache stores slightly wrong keys and values. The question is how much that hurts the model's predictions. **[[perplexity|Perplexity]]** answers it with one number: run real text through the model and ask how surprised it is by each next token.

```
perplexity = exp( mean over scored tokens of  −log p(true next token | everything before it) )
```

Lower is better. A model that guessed uniformly over Qwen's 151,936-token vocabulary would score 151,936; Qwen2.5-0.5B scores about 18 on WikiText-2.

**Measure it through the cache, not around it.** The quantized pool only matters when the model reads keys and values *back*. So each window is scored like serving:

1. The first `prefill` tokens (64) go in as one prefill step, like a prompt. Their keys and values are written into the pool.
2. Every later token is fed in by a **decode step with the true token** (teacher forcing), not the model's own choice. Each step reads all earlier keys and values back from the pool, quantized or not.
3. The logits of step *i* score token *i + 1*: `−log_softmax(logits)[token]`.

So every scored prediction has gone through the pool's `write` and `gather`, exactly as when serving users.

**Why the runner needs a new method.** `PagedRunner.execute` samples a token; perplexity needs the scores. Today `execute` is split: `logits(sched)` runs the step and returns `[num_seqs, vocab]`, and `execute` calls it and samples. Serving is unchanged.

**Windows.** WikiText-2's test split is 299,078 tokens: too long for one sequence. It is cut into consecutive 512-token windows; each window starts fresh (its own blocks, freed afterwards). The first 64 tokens of each window are context only, so every scored token has at least 64 tokens of context. Today's command scores 4 windows (1,792 tokens) to keep a laptop run to a few minutes.

**What to expect.** The tiny-model test checks the method itself: decoding through the cache must give the same log-likelihoods as one forward pass over the whole sequence (atol 1e-4). On real Qwen, INT8 costs several percent, more than 8-bit rounding should. Tomorrow finds out why."""

A_W8_D1_CHECK = [
    {"q": "Write the perplexity formula.", "a": "exp of the mean negative log-likelihood of each true next token given everything before it."},
    {"q": "Why score tokens with decode steps instead of one forward pass over the window?", "a": "A forward pass never reads keys and values back from the pool, so it can't see the pool's precision. Decode steps gather every earlier token's K/V from the (possibly quantized) pool, as serving does."},
    {"q": "What is teacher forcing, and why use it here?", "a": "Feeding the true next token instead of the model's own choice. Perplexity scores the model on the real text, so every step must condition on the real tokens."},
    {"q": "A uniform guess over Qwen's vocabulary: what perplexity?", "a": "151,936, the vocabulary size: each token gets probability 1/151,936."},
    {"q": "What does the tiny-model test compare, and why is it the important one?", "a": "Log-likelihoods from prefill + decode through the paged cache vs one full forward pass, within 1e-4. It proves the measurement method itself is right, so any quantized difference is the pool's, not a bug in scoring."},
    {"label": "Interview", "q": "How would you measure what KV-cache quantization costs in quality?", "a": "Perplexity on held-out text, computed through the real cache path: prefill a prompt, then teacher-forced decode steps that read K/V back from the quantized pool, scoring each true next token. Same windows and tokens for every precision, so only the cache differs."},
]

A_W8_D2_MD = """**Yesterday's surprise.** Plain INT8 raised perplexity by several percent. 8-bit rounding of well-behaved numbers costs far less. An experiment that quantized only the keys, or only the values, put **all of the loss in the keys**: values alone were free.

**The cause: outlier channels.** In every layer, a few of the 64 key channels are 30–40× larger than the median channel (today's reading finds the same in other models). With one absmax scale per token and head, those channels set the scale, and every ordinary channel lands on a handful of codes near zero. Attention scores are dot products with those keys, so the error goes straight into which tokens get attention.

**The fix: per-channel key smoothing, calibrated offline.**

```
calibration (once):  s[layer, head, c] = max |key| seen on calibration text, per channel c
write:   k' = k / s[layer]          then quantize k' as before
read:    k  = dequantize(k') * s[layer]
```

Dividing by each channel's own size makes every channel span about the same range, so the shared scale fits all of them. The scales are fixed numbers (`[24, 2, 64]` for Qwen, 13 KB): nothing is computed per request.

- `calibrate_key_scales` runs 1,024 tokens of WikiText-2 **train** through the model. It wraps this runner's `pool.write` with a function that records each channel's largest |key| on its way in, then calls the real `write`.
- Calibrate on *train*, measure on *test*: the scales never see the text they are judged on.
- `--kv-calibration results/kv-calibration.pt` loads them in the server; `set_key_scales` refuses the wrong shape or a non-positive scale.

**INT4: two codes per byte.** Codes are −7…7 (`scale = max|x| / 7`). Each is stored as `code + 8` (1…15) in a 4-bit **[[int4-packing|nibble]]**:

```
byte  = low | (high << 4)          # two codes in one uint8
low   = (byte & 0x0F) - 8
high  = (byte >> 4)   - 8
```

Worked through: codes −7 and 7 are stored as 1 and 15, so the byte is `1 | 15 << 4` = 0xF1. Shifts are done on `uint8`, so no sign bits leak.

**Groups of 32.** With only 15 levels, one outlier hurts more, so INT4 keeps one FP16 scale per 32 values instead of per 64. Per token for Qwen: 3,072 bytes of codes + 192 scales × 2 B = **3,456 B**, 3.56× fewer than FP16. The tiny test model has head_dim 16, so its group is `min(32, head_dim)`.

**One pool, two precisions.** `Int4PagedKVPool` inherits `write`, `gather` and the key scales from the INT8 pool; only `_allocate`, `_quantize` and `_dequantize` differ. That is why today first moves the INT8 pool's quantization into those three methods."""

A_W8_D2_CHECK = [
    {"q": "Why did INT8 lose quality in the keys but not the values?", "a": "A few key channels are 30–40× larger than the rest. One absmax scale per head is set by them, so ordinary key channels get very few codes. Values have no such outliers."},
    {"q": "Write what happens to a key on write and on read once calibrated scales are set.", "a": "Write: k / s (per layer, head, channel), then quantize. Read: dequantize, then multiply by s."},
    {"q": "Why calibrate on WikiText-2 train and not on test?", "a": "Perplexity is measured on test. Tuning anything on the evaluation text would flatter the result."},
    {"q": "Codes 3 and −2 → which byte?", "a": "Stored as 11 and 6: 11 | 6 << 4 = 11 + 96 = 107 (0x6B)."},
    {"q": "Bytes per token for Qwen with INT4 in groups of 32?", "a": "96 heads (2 × 24 × 2) × (32 code bytes + 2 scales × 2 B) = 96 × 36 = 3,456."},
    {"label": "Interview", "q": "Your INT8 KV cache costs 4% perplexity. How do you find and fix the cause?", "a": "Quantize keys and values separately to find which side loses. Look at per-channel magnitudes: outlier key channels set the per-head scale. Fix with per-channel smoothing (scales calibrated offline on held-out text, divided out before quantizing and multiplied back after) or finer groups, then re-measure."},
]

A_W8_D3_MD = """**One table, both sides of the trade.** Track A's research question is: what does each KV precision cost in quality, and what does it buy in users? Today's table answers both in one place:

| Column | Where it comes from |
|---|---|
| Perplexity | `scripts/perplexity.py --kv-calibration ...`, one JSON line per precision |
| Change | perplexity ÷ the unquantized row's − 1 |
| Bytes / token | the same arithmetic as the server (`folio/utils/memory.py`, Week 1) |
| Users in 1 GiB | whole 16-token blocks in the budget ÷ blocks per user |

**Users, the careful way.** A user of 1,024 tokens needs `ceil(1024 / 16)` = 64 blocks. 1 GiB holds `1,073,741,824 // (16 × 12,288)` = 5,461 FP16 blocks, so 85 users. A user of 1,025 tokens needs a 65th block, so 84. Counting whole blocks is what the block manager does, so the table predicts what the server will admit.

**Generate, never edit.** `python -m folio.quality.report` reads the perplexity lines, writes `results/quality.json` (schema `folio.quality/v1`) and rewrites the README between `<!-- quality-table:start -->` and `<!-- quality-table:end -->`. Week 7's `update_readme` gains `start` and `end` parameters, so the same function fills both tables.

**Label what you measured.** Today's numbers come from a laptop CPU in float32 weights: informal. The row is called "Unquantized", not "FP16", because on a laptop that cache is float32; the footnote says the bytes assume an FP16 cache, as on the T4.

**Today's numbers** (4 windows, 1,792 tokens): unquantized 17.76; INT8 +3.9% → **+0.1%** with calibrated keys; INT4 +189% → **+11.7%** with calibrated keys. INT8 fits 1.94× the users, INT4 3.56×.

**The calibration file is committed.** `results/kv-calibration.pt` is 13 KB and generated by a command, so it goes in the repository: anyone can serve with `--kv-calibration` without recalibrating."""

A_W8_D3_CHECK = [
    {"q": "1 GiB of KV at 6,336 B/token: how many 1,024-token users?", "a": "1,073,741,824 // (16 × 6,336) = 10,592 blocks; ÷ 64 = 165 users."},
    {"q": "Why count whole blocks instead of dividing bytes by tokens?", "a": "The block manager allocates whole 16-token blocks, so a user's last partly filled block still takes a full block. Whole blocks predict what the server admits."},
    {"q": "Why is the first row called \"Unquantized\" and not \"FP16\"?", "a": "On the laptop the weights and cache are float32. The bytes column assumes an FP16 cache, as on the T4, and the footnote says so."},
    {"q": "What does the report refuse, and why?", "a": "Runs without an unquantized ('auto') row: there would be nothing to compute the change against."},
    {"q": "Why commit results/kv-calibration.pt but generate the README table?", "a": "Both are generated. The table is rewritten by a command from the results; the calibration file is small and needed to serve, so it's committed rather than recomputed by everyone."},
    {"label": "Interview", "q": "INT4 fits 3.6× the users for +11.7% perplexity. Would you ship it?", "a": "Depends on the use: for capacity-bound chat on an edge box, maybe, after checking real tasks, not just perplexity. INT8 with calibrated keys is the safe default: twice the users for no measurable change. I'd offer INT4 as a flag and measure task quality before making it the default."},
]

A_W8_D4_MD = """**Two documents, two readers.** `docs/design.md` is for an engineer who will change the code: what is stored, why, what we tried and rejected, and what it doesn't buy. `docs/resume.md` is for someone deciding whether to interview you: one line per achievement, each with a number and where it was measured.

**A design section that survives questions.** Today's reading says: state the scope, know the reader, lead with the point. For Track A's section that means:

- **What is stored**, as a table: bytes per token for each pool, so the capacity claims can be checked by hand.
- **The finding**, stated plainly: Qwen's keys have outlier channels; plain INT8 lost 3.9%, INT4 collapsed.
- **The fix**, with the before/after numbers and where they come from.
- **Alternatives we rejected**, each with the reason. This is the part reviewers and interviewers read most: it shows the choice was made, not stumbled into.
- **What it does not buy**: no speed claim, because `gather` expands codes to float before attention and nobody measured a speed-up.

**Honest numbers only.** Every number in both files must trace to a results file, a test or a measured experiment, with its setup (laptop or T4, how many tokens). Two drafting mistakes to avoid, both caught in review of this very page: quoting an experiment's number from memory (the INT4 group-of-64 result has to say which calibration text it used), and claiming something that wasn't measured ("not faster on a laptop").

**Resume bullets.** Verb, what you built, the number, where it's measured:

> Found that Qwen's key outlier channels caused all of INT8's quality loss, and fixed it with offline per-channel key calibration: perplexity change +3.9% → +0.1% (INT8) … (`results/quality.json`; laptop CPU, informal).

Four bullets for Track A. B and C add theirs to the same file later this week."""

A_W8_D4_CHECK = [
    {"q": "Name the five parts of Track A's design section.", "a": "What is stored; the finding (outlier key channels); the fix (calibrated per-channel scales) with numbers; alternatives rejected; what it does not buy."},
    {"q": "Why does the section claim no speed-up?", "a": "Codes are dequantized to float in gather before attention, so a step does extra work, and no speed-up was measured. Only measured claims go in."},
    {"q": "Why was KIVI-style per-channel quantization rejected?", "a": "It needs a full-precision buffer of recent tokens and scales per token group; Folio's pool writes each token once into a fixed block layout. Offline smoothing gets most of the benefit with no layout change."},
    {"q": "What four things does a good resume bullet contain?", "a": "An action verb, what you built or found, a number, and where it is measured (with laptop/T4 labelled)."},
    {"label": "Interview", "q": "Tell me about a design decision you'd make differently.", "a": "Pick one from the rejected list with its trade-off, e.g. groups of 32 vs 64 for INT4: 64 saves 96 B per token but depended more on the calibration text in our experiments; with more time I'd measure both on the full test split on the T4 before choosing."},
]

A_W8_D5_MD = """**Why rehearse with questions.** Today's reading: recalling an answer strengthens memory far more than re-reading it. So the Q&A file isn't a script to memorize; it's a list of prompts someone else asks you, in random order, until you can answer each in under a minute and point at the evidence.

**What makes a good question.** The ones a sceptical engineer would actually ask:

- **How do you know it's correct?** (token match against Hugging Face, paged = contiguous)
- **What does it cost, and what does it buy?** (KV bytes, users, perplexity)
- **Why this design, not that one?** (groups of 32, calibration, no KIVI)
- **How reliable is the number?** (1,792 tokens on a laptop, one run, no error bars)

**Every answer names a place to look** (a test, a results file, a section of `design.md`), so in the final review you can show the evidence instead of asserting it.

**Admit the limits first.** "Is it faster?" — "We claim no speed-up; here's why." "How reliable is the table?" — "One informal run; read +0.1% as no measurable change." Saying it before you're asked is what makes the rest believable.

**The rehearsal (after you push).** 15 minutes with a teammate from another track: they pick questions at random from Track A's section, you answer without looking, they mark any answer that didn't point at evidence. Fix those answers in the file, then swap: you ask theirs tomorrow."""

A_W8_D5_CHECK = [
    {"q": "Why rehearse by being asked, not by re-reading?", "a": "Retrieval practice: recalling an answer strengthens memory and exposes gaps far better than re-reading."},
    {"q": "What must every answer in docs/qa.md include?", "a": "Where to look: a test, a results file or a section of design.md, so the answer can be shown, not just said."},
    {"q": "How do you answer \"is the quantized cache faster?\"", "a": "We claim no speed-up: gather dequantizes to float before attention. The win is capacity, 1.94× (INT8) and 3.56× (INT4) the tokens per GiB."},
    {"q": "How do you answer \"how reliable is the quality table?\"", "a": "1,792 tokens on a laptop CPU in float32, one run, no error bars: informal. +0.1% means no measurable change; the large gaps are what the table shows. The full T4 run is on the backlog."},
]

DAYS = [
    # ============================================================ TRACK A
    {
        "id": "A-W8-D1", "title": "Perplexity through the paged KV cache: FP16 vs INT8",
        "time": {"learn_min": 20, "build_min": 38},
        "goal": "Measure what a KV precision costs in quality: WikiText-2 perplexity, with every scored token read back from the paged pool.",
        "before": ["Week 7 is merged and tagged v0.7, including the INT8 pool (A-W7-D5).",
                   "`data/processed/wikitext2_test.txt` exists (`python scripts/preprocess_data.py`)."],
        "understand": A_W8_D1_MD, "understand_min": 10, "read": READ_A1,
        "code_min": 18, "test_min": 14, "ship_min": 6,
        "code_prep": [{"title": "Create the quality package", "cmd": "mkdir -p folio/quality\ntouch folio/quality/__init__.py",
                       "explain": "A new folder for quality measurements. The empty `__init__.py` makes it a Python package, so `from folio.quality.perplexity import ...` works."}],
        "files": {
            "folio/model/runner.py": {"purpose": "Split one step into scores and sampling.", "chunks": [
                ("        logits = self.logits(sched)", '"""One step without sampling', "`execute` and `logits`", [
                    "`execute` now calls `logits` and samples, exactly as before: serving is unchanged.",
                    "`logits` is everything `execute` did up to the forward pass. Perplexity calls it directly, because it needs the scores, not a sampled token."]),
                ("            return self.model.forward_packed(", ".", "Return the logits", ["The forward pass's result is returned instead of being sampled here."]),
            ]},
            "folio/quality/__init__.py": {"hidden": True},
            "folio/quality/perplexity.py": {"purpose": "Perplexity, decoded through the paged pool.", "chunks": [
                ('"""', "from folio.model.runner import PagedRunner", "The idea and the imports", [
                    "The docstring says the one thing that matters: every scored token is fed in by a decode step that reads earlier keys and values back from the pool.",
                    "151,936 is what a uniform guess over Qwen's vocabulary would score."]),
                ("def window_nll(", None, "`window_nll`: one window", [
                    "The first `prefill` tokens go in as one prefill step; `set_status(RUNNING)` because no scheduler is involved.",
                    "Each loop: score the true next token with `log_softmax` (in float32), then feed that true token in with a decode step (teacher forcing).",
                    "The last target's own prediction isn't needed, so the loop skips that final step.",
                    "`runner.free(seq)` gives the blocks back for the next window."]),
                ("def kv_perplexity(", None, "`kv_perplexity`: all windows", [
                    "Refuses a prefill of 0 or one that fills the whole window: there would be no context or nothing to score.",
                    "Consecutive, non-overlapping windows; `max_windows` keeps laptop runs short.",
                    "One runner with just enough blocks for one window (`num_blocks_for(window) + 1`), reused for every window.",
                    "The result records every setting, so a number is never separated from how it was measured."]),
            ]},
            "scripts/perplexity.py": {"purpose": "The command that runs it on WikiText-2.", "chunks": [
                ('"""', "from folio.quality.perplexity import kv_perplexity", "Usage and imports", ["Needs the weights and the preprocessed test text."]),
                ("def parse_args(", None, "Arguments", ["Defaults: both precisions, 512-token windows, 64 tokens of prefill, 4 windows."]),
                ("def main(", None, "`main`", [
                    "FP16 weights on CUDA, float32 on a CPU; the result records which.",
                    "The whole test split is tokenized once; each precision is scored on the same windows.",
                    "One JSON line per precision, so the output can be saved and fed to tomorrow's report."]),
            ]},
            "tests/quality/test_perplexity.py": {"step": "test", "purpose": "The method first, then the real model.", "chunks": [
                ("import math", None, "Helpers", ["A tiny random model and reproducible random token ids."]),
                ("def test_decode_through_cache_equals_full_forward", None, "The method is right", [
                    "Prefill 5, then decode 35 tokens through the cache, versus one forward pass over all 40 with no cache.",
                    "`logits[4:-1]` predicts tokens 5…39: the same 35 targets. They must match to 1e-4."]),
                ("def test_window_arithmetic", None, "Windows", ["150 tokens hold two windows of 64; each scores 64 − 16 = 48 tokens."]),
                ("def test_int8_close_to_full_precision", None, "INT8 on the tiny model", ["Different (the cache really is quantized) but within 2%."]),
                ("@pytest.mark.parametrize", None, "Bad settings", ["A prefill of 0, or as long as the window, is refused."]),
                ("@pytest.mark.model", None, "Real Qwen on real text", [
                    "A plausible perplexity (between 3 and 40) for real English.",
                    "INT8 must differ and stay under 1.10×: the bound catches a broken pool, not today's few-percent loss, which tomorrow explains."]),
            ]},
        },
        "test_run": [run_tests("tests/quality/test_perplexity.py", "5 passed, 1 deselected"),
                     model_tests("tests/quality/test_perplexity.py"),
                     {"title": "Measure it", "cmd": "python scripts/perplexity.py --windows 4",
                      "explain": "Four 512-token windows of WikiText-2 test, FP16 (float32 on a laptop) then INT8. A few minutes on a laptop CPU. Write both numbers in your notes.",
                      "expect": '{"kv_dtype": "auto", "perplexity": 17.7..., ...}\n{"kv_dtype": "int8", "perplexity": 18.4..., ...}'},
                     CI_CHECKS],
        "notes": "your FP16 and INT8 perplexities, and one sentence on why the measurement must go through the cache.",
        "pr_body": "Adds folio/quality/perplexity.py (WikiText-2 perplexity scored by teacher-forced decode steps through the paged pool), PagedRunner.logits, and scripts/perplexity.py. INT8 costs a few percent on Qwen; A-W8-D2 explains it.",
        "check": A_W8_D1_CHECK,
    },
    {
        "id": "A-W8-D2", "title": "INT4 nibble packing and calibrated key scales",
        "time": {"learn_min": 22, "build_min": 38},
        "goal": "Find out why INT8 loses quality, fix it with calibrated per-channel key scales, and add an INT4 pool with two codes per byte.",
        "before": ["Perplexity through the cache is merged (A-W8-D1).",
                   "`data/raw/wikitext2/train.parquet` exists (`bash scripts/download_data.sh`)."],
        "understand": A_W8_D2_MD, "understand_min": 10, "read": READ_A2,
        "code_min": 22, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/cache/paged.py": {"purpose": "Key scales, a refactored INT8 pool, and the INT4 pool.", "chunks": [
                ("    key_scales (A-W8-D2):", "no effect.", "The docstring", ["What the key scales are and why: a few huge channels no longer set the scale for the whole head."]),
                ("        self._allocate(shape, device)", "self.dtype = dtype", "The constructor", [
                    "Storage moves into `_allocate`, so the INT4 pool can store something different.",
                    "`key_scales` start as all ones: no effect until calibrated scales are set."]),
                ("    def _allocate(", "self.v_scale = torch.zeros(", "`_allocate`", ["The INT8 layout, unchanged: int8 codes and one FP16 scale per token and head."]),
                ("    def _quantize(", None, "`_quantize` and `_dequantize`", ["The two steps a subclass replaces. INT8 keeps using Week 7's functions."]),
                ("    def set_key_scales(", None, "`set_key_scales`", ["Refuses the wrong shape or a scale ≤ 0 (dividing by it would give infinities)."]),
                ('        """Codes plus FP16 scales', "return 2 * (codes + scales)", "`bytes_per_block`", [
                    "Uses each store's own element size, so the same code gives 101,376 B for INT8 and 55,296 for INT4."]),
                ("        k = k.float() / self.key_scales[layer]", "scales[layer].flatten(0, 1)[slot_mapping] = scale", "`write`", [
                    "Keys are divided by their channel scales before quantizing; values are left alone.",
                    "`flatten(0, 1)` turns `[blocks, 16, …]` into one row per slot, whatever the last dimensions are (INT4's codes are half as wide)."]),
                ("            q = store[layer][block_table].flatten(0, 1)[:seq_len]", "return (out[0] * self.key_scales[layer]).to(self.dtype), out[1].to(self.dtype)", "`gather`", [
                    "Dequantize, then multiply the keys back by their channel scales, then cast to the model's dtype."]),
                ("            q = store[layer][tables].flatten(1, 2)[:, :max_len]", "out[1].to(self.dtype)", "`gather_batch`", ["The same for every sequence at once (Week 7's batched decode), keys multiplied back."]),
                ("class Int4PagedKVPool(", "GROUP = 32", "`Int4PagedKVPool`", ["Everything but storage and (de)quantization is inherited, key scales included."]),
                ("    def _allocate(self, shape", "self.v_scale = torch.zeros(groups", "INT4 storage", [
                    "`min(32, head_dim)`: the tiny test model has head_dim 16, so its group is 16.",
                    "Codes: `uint8` with half the width. Scales: one per group."]),
                ("    def _quantize(self, x", None, "INT4 (de)quantization", [
                    "`unflatten` splits the last dimension into groups of 32; each group gets its own scale (levels 7).",
                    "Codes are packed two per byte; reading unpacks, multiplies each group by its scale and flattens back."]),
                ("def quantize_symmetric(", None, "`quantize_symmetric`", [
                    "Week 7's INT8 function with the number of levels as a parameter: 127 for INT8, 7 for INT4.",
                    "The scale is rounded to FP16 before computing codes, so writer and reader use the same number."]),
                ("def pack_int4(", None, "`pack_int4`", ["+8 makes every code 1…15. Even positions go in the low nibble, odd in the high one."]),
                ("def unpack_int4(", None, "`unpack_int4`", ["Masks and shifts back, −8, then interleaves low, high, low, … into the original order."]),
                ("def quantize_int8(", "return quantize_symmetric(x, levels=127)", "`quantize_int8`", ["Now one line: symmetric quantization with 127 levels."]),
            ]},
            "folio/quality/calibrate.py": {"purpose": "Measure the key scales once.", "chunks": [
                ('"""', "from folio.model.runner import PagedRunner", "Why, and the commands", ["Calibrate on text the evaluation never sees."]),
                ("@torch.no_grad()", None, "`calibrate_key_scales`", [
                    "`observe` wraps this runner's `pool.write`: it updates each channel's largest |key| and then calls the real `write`. The class is untouched.",
                    "Prefill steps only: every key of every token passes through `write` once.",
                    "`clamp(min=1e-3)`: a channel that never moved still divides safely."]),
                ("def save_key_scales(", None, "Saving", ["A plain tensor file."]),
                ("def load_key_scales(", None, "Loading", ["`weights_only=True`: loads a plain tensor and refuses pickled code."]),
            ]},
            "scripts/calibrate_kv.py": {"purpose": "The calibration command.", "chunks": [
                ('"""', "from folio.quality.calibrate import", "Usage and imports", ["Reads the train split straight from the Parquet file the download script saved."]),
                ("def main(", None, "`main`", [
                    "1,024 tokens from the start of WikiText-2 train.",
                    "Prints the largest channel ÷ median channel: about 44× for Qwen."]),
            ]},
            "folio/model/runner.py": {"purpose": "The runner chooses among three pools.", "chunks": [
                ("from folio.cache.paged import Int4PagedKVPool", ".", "Import", ["The new pool."]),
                ("        key_scales: torch.Tensor | None = None,", ".", "The parameter", ["Calibrated scales, or none."]),
                ('        pools = {"auto": PagedKVPool', "pool_class = pools[kv_dtype]", "Choosing the pool", ["A dict from name to class; an unknown name is refused with the three choices."]),
                ("        if key_scales is not None:", "self.pool.set_key_scales(key_scales)", "Setting the scales", ["Only quantized pools have `set_key_scales`."]),
            ]},
            "folio/engine/factory.py": {"purpose": "INT4 in the block arithmetic and the factory.", "chunks": [
                ("import torch", ".", "Import", ["For the type of `key_scales`."]),
                ('    kv_dtype="int4"', ".", "The docstring", ["The INT4 bytes per token for Qwen."]),
                ('    if kv_dtype == "int4":', "return heads * (c.head_dim // 2", "INT4 bytes per token", ["Half a byte per value plus 2 bytes per group, with the group chosen as the pool chooses it."]),
                ("    key_scales: torch.Tensor | None = None,", ".", "The parameter", ["Passed straight to the runner."]),
                ("    runner = PagedRunner(", "    )", "The runner", ["Gets the scales."]),
            ]},
            "folio/server/__main__.py": {"purpose": "`--kv-dtype int4` and `--kv-calibration`.", "chunks": [
                ("from folio.quality.calibrate import load_key_scales", ".", "Import", ["To load the scales file."]),
                ('"--kv-dtype", default="auto", choices=["auto", "int8", "int4"]^1', '"--kv-calibration"', "Flags", [
                    "`int4` joins the choices. `--kv-calibration` takes the file from `scripts/calibrate_kv.py`."]),
                ('"kv_calibration": args.kv_calibration,', ".", "In the config", ["Every results file records whether the server used calibrated scales."]),
                ("key_scales=load_key_scales(", ".", "Loading", ["Only when the flag is given."]),
            ]},
            "folio/quality/perplexity.py": {"purpose": "Perplexity with calibrated scales.", "chunks": [
                ("    key_scales: torch.Tensor | None = None,", ".", "The parameter", ["Passed to the runner."]),
                ("    runner = PagedRunner(", "    )", "The runner", ["Gets the scales."]),
                ('        "calibrated": key_scales is not None,', ".", "In the result", ["So every row says whether it was calibrated."]),
            ]},
            "scripts/perplexity.py": {"purpose": "Calibrated perplexity from the command line.", "chunks": [
                ("from folio.quality.calibrate import load_key_scales", ".", "Import", ["To load the scales file."]),
                ('    ap.add_argument("--kv-dtypes"', '    ap.add_argument("--kv-calibration"', "Arguments", ["INT4 is measured by default now; `--kv-calibration` is optional."]),
                ("    scales = load_key_scales(", ".", "Loading", ["Once, before the loop."]),
                ("        key_scales = scales if", "        )", "Each precision", ["The unquantized cache has nothing to calibrate, so it never gets scales."]),
            ]},
            "tests/cache/test_int4_pool.py": {"step": "test", "purpose": "Packing, the pool, calibration and the engine.", "chunks": [
                ("from pathlib import Path", None, "Imports", ["The pools, packing, the factory and calibration."]),
                ("def test_pack_unpack_round_trip", None, "Round trip", ["Every code −7…7 survives packing and unpacking."]),
                ("def test_pack_layout", None, "The layout", ["−7 then 7: stored 1 and 15, so one byte 0xF1 (low nibble first)."]),
                ("def test_round_trip_error_within_half_a_step", None, "Rounding error", ["Every value within half a step of its own group's scale."]),
                ("def test_qwen_bytes_per_block", None, "Qwen's bytes", ["55,296 (INT4), 101,376 (INT8), 196,608 (FP16) per 16-token block."]),
                ("def test_write_then_gather", None, "Write and gather", ["Slots in blocks 1 and 3; both gathers agree."]),
                ("def test_key_scales_tame_outlier_channels", None, "The fix, in miniature", [
                    "Channel 5 is 40× the rest, like Qwen's keys. With its own scale, the other channels' error drops more than 3× (about 4.5× here).",
                    "A fixed seed: the margin is checked on the same data every run."]),
                ("def test_bad_key_scales", None, "Bad scales", ["Zeros, or the wrong shape, are refused."]),
                ("def tiny_model", None, "", ["The tiny random model."]),
                ("def test_calibration_shape_and_file", None, "Calibration", ["One positive scale per layer, head and channel; saved and loaded unchanged."]),
                ("def test_int4_engine_holds_more_and_finishes", None, "INT4 in the engine", ["More than 3× the blocks of FP16 in the same budget; three requests finish and every block comes back."]),
                ("def test_tiny_perplexity_order", None, "Tiny perplexity", ["INT4 within 10% on the tiny random model."]),
                ("@pytest.mark.model", None, "Real Qwen, calibrated", ["Calibrated INT8 within 1% of unquantized; calibration helps INT4."]),
            ]},
        },
        "test_run": [run_tests("tests/cache/test_int4_pool.py", "10 passed, 1 deselected"),
                     model_tests("tests/cache/test_int4_pool.py"),
                     {"title": "Calibrate and measure", "cmd": "python scripts/calibrate_kv.py\npython scripts/perplexity.py --windows 4 --kv-calibration results/kv-calibration.pt",
                      "explain": "Writes the 13 KB scales file, then measures all three precisions with it. Compare with yesterday's INT8 number.",
                      "expect": "wrote results/kv-calibration.pt: (24, 2, 64), largest channel / median = 44x\n{\"kv_dtype\": \"auto\", ...}\n{\"kv_dtype\": \"int8\", \"calibrated\": true, \"perplexity\": 17.7..., ...}\n{\"kv_dtype\": \"int4\", \"calibrated\": true, \"perplexity\": 19.8..., ...}"},
                     CI_CHECKS],
        "notes": "your calibrated INT8 and INT4 perplexities, and the outlier finding in two sentences.",
        "pr_body": "Adds Int4PagedKVPool (two codes per byte, a scale per 32 values), calibrated per-channel key scales (folio/quality/calibrate.py, scripts/calibrate_kv.py, --kv-calibration), and INT4 in the factory and server.",
        "check": A_W8_D2_CHECK,
    },
    {
        "id": "A-W8-D3", "title": "The quality table: perplexity, bytes and users for each precision",
        "time": {"learn_min": 18, "build_min": 38},
        "goal": "Put both sides of the trade in one generated table: what each KV precision costs in perplexity and buys in users per GiB.",
        "before": ["INT4 and calibrated key scales are merged (A-W8-D2)."],
        "understand": A_W8_D3_MD, "understand_min": 8, "read": READ_A3,
        "code_min": 18, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/quality/report.py": {"purpose": "The table, its JSON and the README update.", "chunks": [
                ('"""', 'START, END = "<!-- quality-table:start -->"', "Usage, imports, constants", [
                    "The two commands: measure, then report.",
                    "Bytes come from Week 1's `folio/utils/memory.py`, the same arithmetic the server uses."]),
                ("def bytes_per_token(", None, "`bytes_per_token`", ["INT8: one 2-byte scale per head. INT4: one per group of 32 (as the pool chooses it). Otherwise FP16."]),
                ("def users_that_fit(", None, "`users_that_fit`", ["Whole blocks in the budget ÷ whole blocks per user, as the block manager counts."]),
                ("def build_quality(", None, "`build_quality`", [
                    "Refuses runs without an unquantized row: nothing to compare against.",
                    "One row per run: perplexity, the change in %, bytes and users. `auto` is renamed `fp16` in the file."]),
                ("def quality_table(", None, "`quality_table`", [
                    "\"Unquantized\" for the first row; precision names upper-cased, plus \", calibrated keys\".",
                    "The footnote states the text, tokens, window, device and the FP16 assumption."]),
                ("def main(", None, "Command line", ["`--device` is required: a table must say where it was measured."]),
            ]},
            "folio/bench/table.py": {"purpose": "One README updater for every table.", "chunks": [
                ("def update_readme(", "flags=re.DOTALL,", "`start` and `end`", ["Default to the progression table's markers, so Week 7's callers don't change."]),
            ]},
            "README.md": {"purpose": "The quality section.", "chunks": [
                ("### Quality: what each KV precision costs", "<!-- quality-table:end -->", "Quality", [
                    "Two sentences of method and why keys are calibrated, then the generated table between its markers."]),
            ]},
            "results/quality.json": {"purpose": "The table as data, written by the report.", "generated":
                'python scripts/perplexity.py --windows 4 --kv-calibration results/kv-calibration.pt > ppl.jsonl\n'
                'python -m folio.quality.report ppl.jsonl --device "Apple laptop CPU, float32 weights, informal" --readme README.md'},
            "results/kv-calibration.pt": {"purpose": "Yesterday's key scales, committed so anyone can serve with `--kv-calibration`.", "generated": "python scripts/calibrate_kv.py"},
            "tests/quality/test_report.py": {"step": "test", "purpose": "The arithmetic and the files.", "chunks": [
                ("import json", None, "Qwen's config", ["Only the four fields the arithmetic reads."]),
                ("def run(", None, "`run`", ["A perplexity line, as the script prints it."]),
                ("def test_qwen_bytes_per_token", None, "Qwen", ["12,288 / 6,336 / 3,456."]),
                ("def test_tiny_int4_uses_one_group_per_head", None, "Tiny model", ["head_dim 16: one group per head, as the pool chooses."]),
                ("def test_users_count_whole_blocks", None, "Whole blocks", ["1,024 tokens: 85 users; 1,025 tokens need a 65th block: 84."]),
                ("def test_build_quality_rows", None, "Rows", ["The change is relative to the unquantized row; INT8 fits more users."]),
                ("def test_needs_an_unquantized_row", None, "No baseline", ["A clear error."]),
                ("def test_table_text", None, "The text", ["Exact lines, so a format change is a deliberate one."]),
                ("def test_main_writes_json_and_readme", None, "End to end", ["Writes the JSON and replaces only what's between the markers."]),
            ]},
        },
        "test_run": [run_tests("tests/quality/test_report.py", "7 passed"), CI_CHECKS],
        "notes": "the table, and which row you'd make the default and why.",
        "pr_body": "Adds folio/quality/report.py: results/quality.json and a README table with perplexity, change, bytes per token and users per GiB for each KV precision. Commits results/kv-calibration.pt.",
        "check": A_W8_D3_CHECK,
    },
    {
        "id": "A-W8-D4", "title": "design.md: the KV quantization section, and resume bullets",
        "time": {"learn_min": 16, "build_min": 30},
        "goal": "Write down what the quantized caches store, the outlier finding, the fix, the rejected alternatives and the limits, then four resume bullets with real numbers.",
        "before": ["The quality table is merged (A-W8-D3)."],
        "understand": A_W8_D4_MD, "understand_min": 8, "read": READ_A4,
        "code_min": 22, "test_min": 2, "ship_min": 6,
        "code_title": "Write the documents",
        "files": {
            "docs/design.md": {"purpose": "Track A's design section.", "chunks": [
                ("## KV quantization (Track A)", "INT4 packs codes as", "What is stored", [
                    "Bytes per token for each pool, so every capacity claim can be checked by hand.",
                    "How quantization works, in two sentences: absmax, the FP16-rounded scale, quantize on write and dequantize on gather."]),
                ("### The finding:", "is rounded to a handful of codes.", "The finding", ["Plain INT8's loss, where it was (keys only) and why (outlier channels)."]),
                ("### The fix:", "(The quality table in the README", "The fix", ["How the scales are made and used, and the before/after numbers with their source."]),
                ("### Alternatives we rejected", "and the point of the cache is users per GiB.", "Rejected", [
                    "Each alternative with its reason. The INT4 groups-of-64 entry says exactly which experiment and which calibration text the numbers came from."]),
                ("### What it does not buy", None, "Limits", ["No speed claim, and why. The capacity win in users, and the backlog item for a fused kernel."]),
            ]},
            "docs/resume.md": {"purpose": "Resume bullets, every number traceable.", "chunks": [
                ("# Resume bullets", "Laptop numbers are labelled informal", "The rule", ["Every number links back to a results file or a test."]),
                ("## Model & Quantization (Track A)", None, "Track A", ["Four bullets: the forward pass, the paged cache and its speedup, the quantized pools, and the outlier fix."]),
            ]},
        },
        "test_run": [DOCS_CHECK],
        "notes": "which rejected alternative you'd defend first in an interview, and how.",
        "pr_body": "Adds Track A's section to docs/design.md (what is stored, outlier keys, calibration, rejected alternatives, what it does not buy) and docs/resume.md with Track A's bullets.",
        "check": A_W8_D4_CHECK,
    },
    {
        "id": "A-W8-D5", "title": "Track A's questions and answers, and a rehearsal",
        "time": {"learn_min": 14, "build_min": 40},
        "goal": "Write the questions a sceptical engineer would ask about the model and the caches, with answers that point at evidence, then rehearse them with a teammate.",
        "before": ["Track A's design section is merged (A-W8-D4)."],
        "understand": A_W8_D5_MD, "understand_min": 8, "read": READ_A5,
        "code_min": 18, "test_min": 15, "ship_min": 7,
        "code_title": "Write the questions",
        "files": {
            "docs/qa.md": {"purpose": "Questions every developer must answer.", "chunks": [
                ("# Questions we expect, and our answers", "in random order.", "How to use it", ["Everyone answers everything; rehearse by being asked."]),
                ("## Model & Quantization (Track A)", "test_paged_token_match.py", "Correctness and the cache", ["Correctness, what the cache saves, GQA, and why paged = contiguous."]),
                ("**Why did plain INT8 lose 3.9% perplexity?**", None, "Quantization", ["The finding, calibration, groups of 32, speed and how reliable the table is."]),
            ]},
        },
        "test_title": "Rehearse",
        "test_run": [DOCS_CHECK,
                     {"title": "Rehearse with a teammate", "cmd": "",
                      "explain": "15 minutes on a call with a developer from another track. They ask Track A's questions in random order; you answer without looking and name the evidence. Fix every answer they flag, then commit."}],
        "notes": "the question you answered worst, and the improved answer.",
        "pr_body": "Adds docs/qa.md with Track A's questions and evidence-backed answers for the final review.",
        "check": A_W8_D5_CHECK,
    },
]

# ============================================================ TRACK B texts
B_W8_D1_MD = """**Who starts first?** When more requests are waiting than can start, the scheduler admits them in some order. So far that order was arrival: **[[fcfs|FCFS]]** (first come, first served). Today it becomes a choice.

**FCFS's weakness: head-of-line blocking.** One 2,000-token prompt at the head of the queue makes every short request behind it wait for its prefill, the convoy effect in today's reading. The short requests' TTFT is ruined by someone else's prompt.

**[[sjf|SJF]]: shortest job first.** Run the shortest job first. The reading shows it minimizes average waiting when lengths are known. For an LLM request only the **prompt length** is known on arrival (the answer's length isn't), and the prompt is what the prefill costs. So Folio's SJF orders the waiting queue by prompt length: it optimizes time to first token.

**Starvation, and aging.** Pure SJF can make a long prompt wait forever if short ones keep arriving. Aging lowers a request's priority number the longer it waits:

```
priority = prompt_tokens − aging_tokens_per_s × seconds_waited       (lower runs first)
```

With aging 100, a 2,000-token prompt that has waited 19.5 s has priority 2,000 − 1,950 = 50: it ranks with a 50-token newcomer, and after that it wins.

**Preempted sequences always go first.** They already held a place and their blocks were taken (B-W7-D3); recomputing them sooner frees the queue sooner. The sort key is `(not preempted, priority)`, and Python's `sorted` is stable, so ties keep their queue order.

**Where it plugs in.** `ContinuousScheduler(queue_policy=...)` reorders `waiting` at the start of `schedule()`, then admission runs exactly as before: the head of the queue is admitted if its blocks fit, and nobody overtakes the head. The memory guarantees don't change; only who is at the head does.

**One clock.** Aging needs "now" on the same clock as each request's `arrival_time`. The engine already has a clock (B-W4-D5, injectable for tests), so it hands it to the scheduler. Tests use a fake clock and know exactly how long everyone waited.

**Server flags:** `--queue-policy fcfs|sjf` and `--aging 100`. FCFS stays the default."""

B_W8_D1_CHECK = [
    {"q": "What is head-of-line blocking in an LLM server?", "a": "A long prompt at the head of the queue delays every request behind it, because its prefill runs first: short requests get a bad TTFT because of someone else's prompt."},
    {"q": "Why does Folio's SJF sort by prompt length and not total length?", "a": "Only the prompt length is known on arrival; the answer's length isn't. The prompt sets the prefill cost, which is what TTFT waits for."},
    {"q": "With aging 100, when does a 1,000-token prompt rank with a 100-token newcomer?", "a": "After 9 s: 1,000 − 100 × 9 = 100."},
    {"q": "Why do preempted sequences go first?", "a": "They already held a place and lost their blocks to memory pressure; recomputing them sooner returns them to running and keeps their wait bounded."},
    {"q": "Does SJF change the memory guarantees? Why not?", "a": "No. It only reorders the waiting queue; admission still checks blocks for the head and nobody overtakes it."},
    {"label": "Interview", "q": "How would you add scheduling policies to a continuous-batching engine?", "a": "Keep admission (memory checks, head-of-line rule) unchanged and make the queue order pluggable: a policy object that reorders waiting requests each step. FCFS is the identity; SJF sorts by prompt length with aging against starvation; preempted requests first. Share one clock between engine and policy so waits are consistent and testable."},
]

B_W8_D2_MD = """**The metric: SLO attainment.** An SLO (service-level objective) is a promise like "first token within 1 second". **Attainment** is the share of requests that keep it. Today's reading (DistServe) uses it as the main metric because users notice the promise being broken, not the average. A policy is better if more requests meet the SLO at the same load.

**Why simulate first.** The real comparison runs on the T4 (notebook cell 11, an hour per policy). Before spending that hour, a simulation shows whether SJF helps at all, where, and what it costs, in under a second on a laptop.

**The real scheduler in virtual time.** Nothing about scheduling is faked:

- The real `LLMEngine`, `ContinuousScheduler` and queue policies run.
- `TimedRunner` is the fake runner plus a **cost model**: each step advances a virtual clock by what it would cost on the GPU: prefill 20 ms + 0.2 ms per prompt token, decode 30 ms.
- The engine and the policy read the same virtual clock, so ages and TTFTs are in virtual seconds.
- When nothing runs, the clock jumps to the next arrival.

Arrivals are seeded Poisson, so a run is exact and repeatable.

**The workload.** 80% short prompts (50–200 tokens), 20% long (1,000–3,000), outputs 20–200 tokens, 500 requests per rate. With these costs the server's capacity is about 4.8 requests per second.

**What it shows** (TTFT ≤ 1 s):

| Rate | FCFS | SJF + aging | Long prompts' TTFT p99 |
|---|---:|---:|---|
| 1 req/s | 1.00 | 1.00 | 1.0 s → 1.0 s |
| 2.5 req/s | 0.81 | 0.89 | 3.1 s → 9.2 s |
| 3 req/s | 0.27 | 0.71 | 9.3 s → 19.9 s |

With no queue there is nothing to reorder. Near capacity SJF keeps far more short requests within the SLO, and the long prompts pay: their p99 roughly doubles. That trade is the result, not just the attainment.

**Same format from the T4.** `--from-sweeps fcfs=... sjf=...` turns two real sweeps (run with `--ttft-slo`) into the same JSON, so the chart draws simulated or measured data alike and says which in its title."""

B_W8_D2_CHECK = [
    {"q": "Define SLO attainment.", "a": "The share of requests that meet the latency target, e.g. TTFT ≤ 1 s."},
    {"q": "What in the simulation is real and what is modelled?", "a": "The engine, scheduler and policies are the production code. Only step timing is modelled: a cost model advances a virtual clock per prefill and decode step."},
    {"q": "Why do FCFS and SJF score the same at 1 request/s?", "a": "There's almost never more than one request waiting, so there is nothing to reorder."},
    {"q": "What does SJF cost at 3 requests/s?", "a": "The long prompts' TTFT p99 roughly doubles (9.3 s → 19.9 s): short requests overtake them."},
    {"q": "Why does the clock jump when nothing runs?", "a": "With no work the virtual clock would never advance; jumping to the next arrival keeps the simulation exact and fast."},
    {"label": "Interview", "q": "How would you evaluate a new scheduling policy cheaply before a GPU run?", "a": "Run the real scheduler with a fake model runner that charges a measured cost model to a virtual clock, on a seeded mixed workload. Report SLO attainment across load and the cost to the disadvantaged class (e.g. long prompts' p99), then confirm the interesting rates on the GPU."},
]

B_W8_D3_MD = """**Two features, designed instead of built.** Chunked prefill and prefix caching are in every serious engine. Folio v1.0 doesn't build them, but the design is written so that someone could, and so the team can explain them in an interview.

**Why not build them now.** Both need **a prefill that starts in the middle of a sequence**: positions from *k*, attention over blocks already filled, slots from *k* on. Folio's prefill always starts at position 0. That groundwork touches the runner, the scheduler and the block manager at once, in the last week, with no time left to measure it. Measuring what we built won.

**Chunked prefill** (Sarathi-Serve). The problem is measured (B-W5-D1): a 1,000-token prompt is a 2-second step, and every running reply freezes for it. The design:

- `num_computed_tokens` per sequence; a request keeps prefilling while it's below the prompt length.
- **Mixed steps:** one decode token for every running request, and the leftover token budget for the next chunk of a prompt (256 tokens, say).
- Blocks allocated chunk by chunk; the first token sampled after the last chunk.
- Predicted: the longest gap drops from about 2,025 ms to about 540 ms (256 × 2 ms + one decode step), for a later first token on the long prompt.

**Prefix caching** (today's reading). Many requests share a system prompt. The design:

- A full block's identity is `hash(parent block's hash, its 16 token ids)`. Chaining in the parent means equal hashes imply equal everything-before, so equal K/V.
- Reference counts per block; a block at count 0 stays cached until it's reused, least recently used first.
- Admission reuses cached full blocks and prefills only the rest, from position *k*: the same groundwork. The last token is always recomputed (its logits are needed).
- A 300-token system prompt fills 18 full blocks: each request that reuses them skips 288 tokens of prefill and saves about 3.5 MB of FP16 KV.

**A design isn't finished without tests and a measurement plan.** Each feature lists the test that comes first (40 + 60 tokens prefilled in two steps = 100 in one) and how to measure it. The backlog orders the work after v1.0, each item with its first test."""

B_W8_D3_CHECK = [
    {"q": "What groundwork do chunked prefill and prefix caching share?", "a": "A prefill that starts at position k: positions from k, attention over the k tokens already in the blocks plus the new ones (causal), and slots from k."},
    {"q": "What does chunked prefill change in a step?", "a": "Steps become mixed: a decode token for every running request plus a chunk of a prompt in the leftover budget, so a long prompt no longer freezes running replies."},
    {"q": "Why does a block's hash include its parent's hash?", "a": "K/V depend on every earlier token. Chaining makes equal hashes mean an equal whole prefix, so the blocks really are interchangeable."},
    {"q": "Why is the prompt's last token always recomputed with prefix caching?", "a": "Its logits are needed to sample the first output token, and cached blocks store K/V, not logits."},
    {"q": "What's the first test for the shared groundwork?", "a": "Prefill a 100-token prompt in one step, and as 40 + 60 (the second step starting at position 40): the last token's logits must match."},
    {"label": "Interview", "q": "Explain prefix caching in a paged KV cache.", "a": "Identify each full block by a hash of its tokens chained with its parent's hash; keep a hash → block map with reference counts. On admission, reuse every cached full block of the prompt and prefill only the remainder from that position; free blocks at count 0 stay cached until LRU eviction. Shared system prompts then skip their prefill and share memory."},
]

B_W8_D4_MD = """**A decision record, not a diary.** Today's reading (Nygard's ADRs) says a decision is worth recording with its **context**, the **decision**, its **status** and its **consequences**, so that a newcomer understands why the code is the way it is and doesn't undo it by accident. Track B's section follows that shape:

- **Context:** who goes first when not everyone can run; FCFS's head-of-line blocking.
- **How it was measured:** the real scheduler in virtual time, the cost model, the workload, and the numbers (and that the T4 measures the same thing).
- **Decision:** FCFS stays the default; SJF is a flag.
- **Consequences:** SJF helps only near capacity and makes long prompts wait about twice as long, so it suits chat-like loads and hurts document-like ones.
- **Alternatives rejected:** SJF on predicted output length, strict priority classes, SJF without aging, each with its reason.

**Keep old sections true.** Adding queue policies makes an older line wrong: "waits in FIFO order". It now says "queue order (arrival order by default)". Updating it is part of today's change, not a separate cleanup.

**Every claim needs its evidence.** The draft of this section said that without aging "long prompts would wait without bound in the simulation". The simulation never ran without aging; the *test* (`test_aging_prevents_starvation`) does. The section cites the test.

**Resume bullets, Track B.** The continuous-batching scheduler and its equivalence test, paged memory management (4,531 blocks, 100 random workloads), admission and preemption with its measured cost, and the queue policies with the simulated attainment, labelled simulated."""

B_W8_D4_CHECK = [
    {"q": "What are the four parts of an ADR?", "a": "Context, decision, status and consequences."},
    {"q": "Why does today's change edit an old line in \"Who may start\"?", "a": "It said requests wait in FIFO order, which is no longer always true. A design doc must stay correct as the code changes."},
    {"q": "Why is FCFS the default?", "a": "SJF only helps near capacity and costs long prompts about twice the wait; that's right for chat-like loads and wrong for document work, so it's a flag."},
    {"q": "What evidence supports \"pure SJF starves long prompts\"?", "a": "test_aging_prevents_starvation: with aging 0 the long prompt never starts under a stream of short requests; with aging 100 it does."},
    {"label": "Interview", "q": "Tell me about a trade-off you measured and the decision you made.", "a": "FCFS vs SJF: at 3 requests/s SJF raised TTFT-SLO attainment from 0.27 to 0.71 but doubled the long prompts' p99. We kept FCFS as the default and shipped SJF as a flag, because the right answer depends on whether short interactive requests or long ones matter more."},
]

B_W8_D5_MD = """**Teach it to learn it.** Today's reading (the Feynman technique): explain a concept in simple words to someone who doesn't know it; where you stumble or reach for jargon is exactly what you don't understand yet. Go back, fix it, explain again.

**Track B's questions** are the ones an engineer from another team would ask about the engine:

- What continuous batching is and why it beats static batching (with the test that proves it's correct).
- Why batching helps decode so much (bandwidth, not arithmetic).
- How the server never exceeds its cap, and what happens when memory runs out mid-reply.
- Why recompute instead of swapping, and what 400 and 429 mean.
- Why FCFS is still the default, and why the simulation can be trusted.
- Why chunked prefill and prefix caching aren't built.

**Every answer cites evidence**: a test path, a measured number, or a section of `design.md`.

**The cross-teach (after you push).** 15 minutes: explain the scheduler and the block manager to a developer from Track A or C, without slides, as if they'd never seen the code. They then ask Track B's questions at random. Every place you stumbled goes back into the answer, in simpler words."""

B_W8_D5_CHECK = [
    {"q": "What are the steps of the Feynman technique?", "a": "Explain it simply as if to a beginner, find where you stumble, go back to the source to fill the gap, simplify and explain again."},
    {"q": "Explain in two sentences why the server can't exceed its memory cap.", "a": "The cap becomes a fixed pool of blocks at startup, after weights and an activation reserve, and every KV write goes into an allocated block. Requests start only if their blocks fit, and running ones that need more preempt the newest instead of allocating beyond the pool."},
    {"q": "What do you answer to \"how do you know the simulation means anything?\"", "a": "It runs the production engine, scheduler and policies; only step timing is a cost model. The T4 notebook measures the same comparison with real timings (cell 11)."},
    {"q": "What does 429 with Retry-After tell a client?", "a": "The request could fit, but the waiting queue is full: back off and retry after the given time."},
]

# ============================================================ TRACK C texts
C_W8_D1_MD = """**Power and energy.** Power is a rate (watts = joules per second); energy is the total (joules). What matters for "how many tokens does this electricity buy?" is energy: **tokens per joule**.

**The GPU keeps a meter.** NVML, the library behind `nvidia-smi`, has a counter of the energy the GPU has used since the driver loaded, in millijoules (Volta GPUs and newer; the T4 has it). Read it before and after a run: the difference is the run's energy, exactly, with no sampling.

```
energy_j     = counter_after − counter_before
avg_power_w  = energy_j / duration_s
tokens_per_j = output_tokens / energy_j
```

**Idle power.** A GPU draws power while doing nothing (tens of watts on a T4). So a run's energy has two parts:

```
total = idle_w × duration + what the work added
net   = total − idle_w × duration
```

Total tokens/J is what the electricity bill sees; **net tokens/J** compares configurations more fairly when runs take different times. Idle power is measured once per run command, with the server up and no requests: read the counter, sleep 5 s, read again. Net energy can come out slightly negative with noise; it's clamped at 0 and net tokens/J becomes `None` rather than a nonsense number.

**Granularity** (today's reading). Energy per *run*, at steady load, is what represents a deployment. Per request is hard (requests overlap in a batch), so Folio reports per run and divides by tokens.

**Where it plugs in.**
- `folio/bench/energy.py`: the meter (`NvmlEnergyMeter`, and `nvml_meter()` which returns `None` anywhere without NVML), `idle_power` and `energy_summary`.
- `run.py --energy`: refuses to start without NVML (silently measuring nothing would be worse); measures idle once; reads the counter around each repeat.
- Results files get `summary.energy`; aggregates include the energy metrics only when every repeat measured them.
- `pip install -e ".[energy]"` adds `nvidia-ml-py`, so laptops don't need it.

**Testable without a GPU.** The meter is a one-method protocol (`joules()`), and `idle_power` takes `sleep` and `clock` arguments, so tests use a fake meter and a fake clock."""

C_W8_D1_CHECK = [
    {"q": "Power vs energy: units and which one tokens/J uses.", "a": "Power in watts (J/s) is a rate; energy in joules is a total. Tokens per joule uses energy."},
    {"q": "600 J in 20 s with a 10 W idle draw and 3,000 tokens: tokens/J and net tokens/J?", "a": "Total: 3,000 / 600 = 5. Net energy 600 − 200 = 400 J, so 7.5 net tokens/J."},
    {"q": "Why does --energy refuse to run without NVML instead of skipping?", "a": "A run that silently measured nothing would look complete; failing loudly means every energy number really was measured."},
    {"q": "Why is net energy clamped at zero?", "a": "Idle power is measured separately and is noisy; a short light run can come out below idle × duration. A negative energy is meaningless, so it's 0 and net tokens/J is None."},
    {"q": "How do the tests check idle_power without a GPU?", "a": "A fake meter whose counter grows with a fake clock, and a fake sleep that advances that clock: 10 W for 5 s must give 10 W."},
    {"label": "Interview", "q": "How would you measure the energy efficiency of an inference server?", "a": "Read the GPU's cumulative energy counter (NVML) around a steady-state run, subtract idle power × duration for net energy, and report tokens per joule with repeats and confidence intervals. Measure idle once with the server up and no load, and label it GPU-only energy."},
]

C_W8_D2_MD = """**Two questions for the energy runs.**
1. **Does more load buy more tokens per joule?** Idle power is paid whatever happens; serving more users at once spreads it over more tokens, and batched decode costs little more per step. The prediction: tokens/J rises with load until the server saturates.
2. **Does an INT8 KV cache change energy?** It reads half the KV bytes per step but does extra work to dequantize. Nobody should guess the answer: measure it.

**The runs (notebook cell 12, about an hour on a T4).** For each KV precision (`auto`, `int8`): start a fresh server (paged, 2 GiB), then `run.py --energy --repeats 3` at 0.5, 1, 2 and 4 requests/s. Results land in `results/energy-t4/<variant>-rate<r>-agg.json`, with mean ± 95% CI over the repeats. `nvidia-ml-py` is installed inside the cell, since it's the `[energy]` extra.

**The chart: grouped bars.** One group per load, FP16 next to INT8, tokens per joule with error bars. The rules from earlier charts apply:

- Bars start at zero, or their heights mislead (`set_ylim(bottom=0)`).
- The footnote states what the numbers depend on: model, GPU, runner, cache size, that idle is included, and the number of repeats.
- The title states what is plotted, not a conclusion. ("More users share each joule" is a hypothesis until the T4 numbers exist.)

**A chart that can't be drawn from the wrong data.** `energy_chart` reads `energy.tokens_per_j` from aggregates; a results file measured without `--energy` has no such metric and raises `KeyError` instead of drawing an empty bar. The test checks it.

**In the spec.** The energy chart's eight entries point at the T4 aggregates. Until those runs exist the spec can't build it, like the other T4 charts; `build_from_spec` fails with the missing file's name."""

C_W8_D2_CHECK = [
    {"q": "Why might tokens per joule rise with load?", "a": "Idle power is paid regardless, and batched decode costs little more per step, so more simultaneous users spread the fixed energy over more tokens, until saturation."},
    {"q": "Why not predict INT8's effect on energy?", "a": "It reads fewer KV bytes but adds dequantization work; the net effect depends on the hardware, so it's measured, not guessed."},
    {"q": "Name two rules the energy chart follows.", "a": "Bars start at zero; the footnote states model, GPU, runner, cache, idle included and repeats; the title doesn't claim a result."},
    {"q": "What happens if an entry points at a run measured without --energy?", "a": "The aggregate/results file has no energy.tokens_per_j, so the chart raises KeyError instead of drawing a misleading bar."},
    {"label": "Interview", "q": "How would you present energy results honestly?", "a": "Tokens per joule with confidence intervals over repeats, bars from zero, the GPU and idle treatment in the footnote, GPU-only energy labelled as such, and a neutral title; state predictions as hypotheses until measured."},
]

C_W8_D3_MD = """**The README is the front page.** Most people who see Folio read only the README. Today it becomes the v1.0 version: every result so far, labelled by where it came from, and how to run it yourself.

**What changes, and why each one.**
- **The INT4 numbers.** The README's design table still said 3,264 bytes per token (one scale per head) and 17,060 blocks. INT4 now uses a scale per 32 values: **3,456 B, 16,112 blocks** in the 2 GiB budget's 890,982,656 B of KV. A front page with a stale number is worse than one without it.
- **Quality**, two sentences under the generated table: calibrated INT8 is free, INT4 fits 3.6× the users for +11.7%, and uncalibrated INT4 is unusable.
- **Scheduling**, with the policies chart (generated today from `results/policies-sim.json`) and a small table, clearly labelled **simulated**, naming the notebook cell that measures it on the T4.
- **Energy**: a placeholder that says exactly which cell fills it. Nothing is reported before it is measured.
- **The charts table** says where each chart's data comes from instead of which week it landed.
- **Status**: one row per week of the 8-week plan, and chunked prefill and prefix caching linked to their design.
- **Getting started** finally shows how to serve and measure. The command was run before writing it down: on a laptop CPU the weights are float32 (1.9 GB), so a 2 GiB cap fails at startup. The README says to use `--device cuda` on the T4, or `--memory 3GiB` on a laptop.

**Proportional ink** (today's reading). The amount of ink must be proportional to the value: bars start at zero; a line chart of a share uses the full 0–1 axis (the policies chart does). The reading also explains when points are better than bars.

**Generated files are committed.** `results/charts/policies.png` and `.svg` come from `python -m folio.bench.plots` (or `policies_chart` directly); the PNG is what GitHub shows in the README."""

C_W8_D3_CHECK = [
    {"q": "Why did the INT4 row change from 3,264 to 3,456 B per token?", "a": "INT4 now stores one 2-byte scale per 32 values (two per head) instead of one per head: 96 × (32 + 4) = 3,456."},
    {"q": "Why does the README say \"simulated\" next to the scheduling numbers?", "a": "They come from the real scheduler in virtual time with a cost model, not the T4. Readers must know which numbers are measured."},
    {"q": "What went wrong the first time the serve command was run, and how does the README handle it?", "a": "On a laptop CPU the weights are float32 (1.9 GB), so a 2 GiB cap left no room for KV and the server refused to start. The README uses --device cuda on the T4 and says to use --memory 3GiB on a laptop."},
    {"q": "State the principle of proportional ink for bar charts.", "a": "The ink must be proportional to the value, so bars start at zero; otherwise their lengths misrepresent the ratios."},
    {"label": "Interview", "q": "How do you keep a project's README results honest?", "a": "Generate tables and charts from committed results files with one command, label each number's source (GPU, simulated, informal laptop), leave placeholders until something is measured, and run every command in the README before publishing it."},
]

C_W8_D4_MD = """**What should the audience remember?** Today's reading (Peyton Jones) says a talk should leave people with one idea, carried by examples. Folio's: **many users from one small GPU, never over the memory cap, and twice the users from a quantized cache for almost no quality.**

**Five minutes, five beats, each a command.**

| Beat | Shows | Command |
|---|---|---|
| 1. Real model, from scratch | the SDK streaming an answer | `scripts/demo_client.py` |
| 2. Many users at once | `running` and `last_batch_size` while load runs | `folio.bench.run` in the background, then `/v1/engine/stats` |
| 3. A hard memory cap | 4,531 blocks; a BurstGPT burst stays under it | `/v1/engine/config`, `scripts/burst_cap_test.py` |
| 4. Twice the users | 8,788 blocks with INT8 + calibrated keys; the quality table | restart with `--kv-dtype int8 --kv-calibration` |
| 5. Who waits | the policies chart: 0.71 vs 0.27, the long prompts' cost | the chart |

**Depth, not breadth.** The reading's "non-uniform depth": go deep on one thing (the memory cap) and lightly over the rest. Correctness gets one sentence and a pointer to the tests.

**Every step checked against the code.** The first draft ran the load and *then* read `/v1/engine/stats`: by then nothing is running and the numbers show zeros. The script runs the load in the background (`&`), waits 8 seconds, then reads the stats.

**Every step has a fallback.** Colab without a T4, a slow download, a burst that takes too long, a question nobody rehearsed: each has a line in the table at the end. The server is started before the talk and restarted only once, in beat 4.

**Resume bullets, Track C:** the OpenAI-compatible server and bridge, the benchmark harness, the memory-cap experiment, and energy plus generated results."""

C_W8_D4_CHECK = [
    {"q": "What is the one idea the demo must leave behind?", "a": "Folio serves many users from one small GPU, never exceeds its memory cap, and a quantized cache fits twice the users for almost no quality."},
    {"q": "Why does beat 2 run the load in the background?", "a": "After a foreground run finishes, nothing is running and the stats show zeros. Running it with & and reading stats 8 s later shows batches forming."},
    {"q": "What does \"non-uniform depth\" mean for this demo?", "a": "Go deep on one part (the memory cap and what quantization buys) and skim the rest with pointers to evidence."},
    {"q": "Why is the server started before the talk?", "a": "Loading the model and downloads can be slow; the demo restarts it only once (for INT8), so a slow network can't stall the talk."},
    {"label": "Interview", "q": "Walk me through a demo of your project in two minutes.", "a": "Stream an answer through the OpenAI SDK from our from-scratch model; show many requests batching via the stats endpoint; show the 2 GiB cap as 4,531 blocks and a burst staying under it; restart with INT8 + calibrated keys for 8,788 blocks and point at the quality table (+0.1% perplexity)."},
]

C_W8_D5_MD = """**Questions about evaluation are where projects get caught out.** Today's reading lists the classic "benchmarking crimes": selective benchmarking, no variance reported, improper baselines, relative numbers without absolute ones, and so on. Go through the list and ask which one *your* results could be accused of. The answers go in `docs/qa.md`.

**Track C's questions:**
- How an async web server talks to a synchronous engine (one background task owns the engine and runs each step in a worker thread; handlers only leave commands; a queue per request).
- Is it really OpenAI-compatible (the official SDK in the tests)?
- TTFT, TPOT, ITL, and why p99.
- Why open-loop Poisson arrivals, and why a closed loop hides overload.
- How benchmarks are made reproducible (protocol, repeats, CIs, recorded config).
- How the maximum number of users is measured (bisection: all ran together, none preempted, all finished).
- How energy is measured, and what "net" means (and that it's GPU-only).
- Why some numbers are labelled informal, and what you'd measure next.

**Check every answer against the code before writing it.** The first draft said the bridge "hands tokens across threads". Not quite: one asyncio task owns the engine, and only `engine.step` runs in a worker thread (`asyncio.to_thread`); tokens reach handlers through per-request asyncio queues on the event loop. The answer was rewritten from `folio/server/bridge.py`. A wrong answer in the Q&A file is worse than none, because you'll repeat it confidently.

**The rehearsal (after you push).** All three of you, 20 minutes: each asks another track's questions at random. Then the demo once through, with a timer."""

C_W8_D5_CHECK = [
    {"q": "Name three benchmarking crimes.", "a": "Any three of: selective benchmarking (only favourable cases), no variance/error bars, improper or missing baselines, relative numbers without absolute ones, unrepresentative workloads, unlabelled setups."},
    {"q": "How does Folio's bridge connect async handlers to the synchronous engine?", "a": "One background asyncio task owns the engine and runs each step in a worker thread (asyncio.to_thread), keeping the event loop free; handlers leave add/abort commands applied between steps, and each request reads tokens from its own RequestStream queue."},
    {"q": "Why does a closed-loop load generator hide overload?", "a": "It sends the next request only when one finishes, so a slow server automatically slows the load; real users don't wait for each other."},
    {"q": "What counts as \"fits\" when bisecting the maximum users?", "a": "All n requests ran together (peak running = n), none was preempted, and every one finished in full."},
]

# ============================================================ TRACK B and C days
DAYS += [
    {
        "id": "B-W8-D1", "title": "Pluggable queue policies: FCFS and shortest-prompt-first with aging",
        "time": {"learn_min": 25, "build_min": 34},
        "goal": "Make the order in which waiting requests start a choice: FCFS (arrival order) or SJF (shortest prompt first, aged so long prompts can't starve).",
        "before": ["Week 7 is merged and tagged v0.7 (admission and preemption, B-W7-D2 and D3)."],
        "understand": B_W8_D1_MD, "understand_min": 7, "read": READ_B1,
        "code_min": 18, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/engine/policy.py": {"purpose": "The two policies.", "chunks": [
                ('"""', "from folio.interfaces import Sequence, SequenceStatus", "The idea", [
                    "FCFS's weakness and SJF's fix, the aging formula, and the worked example.",
                    "Why preempted sequences always go first."]),
                ("class FCFS:", None, "`FCFS`", ["The queue is already in arrival order: nothing to do."]),
                ("class SJF:", "        self.aging_tokens_per_s = aging_tokens_per_s", "`SJF`", ["Aging of 0 means pure SJF; negative is refused."]),
                ("    def priority(", "return seq.num_tokens", "`priority`", ["Prompt tokens minus aging × seconds waited: lower runs first."]),
                ("    def order(self, waiting", None, "`order`", [
                    "The key `(not preempted, priority)`: `False` sorts before `True`, so preempted sequences come first.",
                    "`sorted` is stable: ties keep their queue order."]),
                ("def make_policy(", None, "`make_policy`", ["From the server's flag to an object; an unknown name is a clear error."]),
            ]},
            "folio/engine/scheduler.py": {"purpose": "The scheduler reorders its queue before each step.", "chunks": [
                ("import time", "from folio.engine.policy import FCFS, SJF", "Imports", ["`time` and `Callable` for the clock; the policies."]),
                ("    queue_policy decides who is first", "See folio/engine/policy.py.", "The docstring", ["One sentence: who decides the order."]),
                ("        queue_policy: FCFS | SJF | None = None,", "clock: Callable", "Parameters", ["`None` means FCFS. The clock defaults to `time.monotonic`."]),
                ("        self.queue_policy = queue_policy or FCFS()", "self.clock = clock", "Stored", ["The engine replaces the clock with its own."]),
                ("        if len(self.waiting) > 1 and not isinstance", "self.waiting = deque(", "Reordering", [
                    "Only when there's a choice to make and the policy isn't FCFS (whose order is the queue's).",
                    "Everything after this line is unchanged: admission takes the head if its blocks fit."]),
                ("break  # nobody overtakes the head", ".", "A comment made true", ["\"First come\" was no longer always right: the head is whoever the policy put there."]),
            ]},
            "folio/engine/engine.py": {"purpose": "One clock for arrivals and aging.", "chunks": [
                ('        if hasattr(self.scheduler, "clock")', "self.scheduler.clock = clock", "Sharing the clock", ["Arrival times come from the engine's clock, so ages must too. Schedulers without a clock are left alone."]),
            ]},
            "folio/engine/factory.py": {"purpose": "The paged engine takes a policy.", "chunks": [
                ("from folio.engine.policy import FCFS, SJF", ".", "Import", ["For the type."]),
                ("    queue_policy: FCFS | SJF | None = None,", ".", "Parameter", ["Passed to the scheduler."]),
                ("max_num_seqs, max_num_batched_tokens, block_manager=block_manager, queue_policy", ".", "Scheduler", ["The policy goes in."]),
            ]},
            "folio/interfaces.py": {"purpose": "A comment brought up to date.", "chunks": [
                ("ttft_slo_s: float | None = None", ".", "SLO fields", ["They're used for SLO attainment (C-W6-D5, B-W8-D2), not by a policy."]),
            ]},
            "folio/server/__main__.py": {"purpose": "`--queue-policy` and `--aging`.", "chunks": [
                ("from folio.engine.policy import make_policy", ".", "Import", ["The factory function."]),
                ('"--queue-policy", default="fcfs"^1', "=)", "`--queue-policy`", ["FCFS by default."]),
                ('"--aging", type=float^1', "=)", "`--aging`", ["Prompt tokens per second; used only by SJF."]),
                ("    return ContinuousScheduler(", "=)", "Non-paged runners", ["The continuous scheduler gets the policy too."]),
                ('"queue_policy": args.queue_policy,', '"aging": args.aging', "In the config", ["Aging is recorded only when it matters."]),
                ("queue_policy=make_policy(", ".", "The paged engine", ["The factory gets the policy."]),
            ]},
            "tests/engine/test_policy.py": {"step": "test", "purpose": "The policies alone, then in the engine.", "chunks": [
                ("import pytest", None, "Helpers", ["A sequence with a chosen prompt length and arrival time."]),
                ("def test_fcfs_keeps_arrival_order", None, "FCFS", ["The long prompt stays first."]),
                ("def test_sjf_shortest_first", None, "SJF", ["Shortest first, without aging."]),
                ("def test_sjf_aging_example", None, "The worked example", [
                    "2,000 tokens after 19.5 s equals a 50-token newcomer: priority 50 each.",
                    "Half a second later the old request wins against a new 50-token one."]),
                ("def test_preempted_go_first", None, "Preempted first", ["Even a 500-token preempted sequence beats a 5-token newcomer."]),
                ("def test_make_policy", None, "Names", ["Bad names and negative aging are refused."]),
                ("class Clock:", None, "A fake clock", ["Tests decide exactly how much time passes."]),
                ("def engine_with(", None, "", ["One slot, so admission order is easy to see."]),
                ("def admission_order(", None, "", ["The order in which request ids first appear in the step timeline."]),
                ("@pytest.mark.parametrize(", None, "Through the engine", ["Three requests waiting at once: FCFS keeps arrival order, SJF goes short, mid, long."]),
                ("def starts_within(", None, "Starvation", ["A 300-token prompt waits while a 10-token request arrives every second."]),
                ("def test_aging_prevents_starvation", None, "", ["With aging it starts within 30 s; without, it never does."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_policy.py", "8 passed"), CI_CHECKS],
        "notes": "the aging formula, and when a 3,000-token prompt ranks with a 100-token newcomer at aging 100.",
        "pr_body": "Adds folio/engine/policy.py (FCFS, SJF with aging, preempted first), a queue_policy for ContinuousScheduler sharing the engine's clock, and --queue-policy/--aging on the server.",
        "check": B_W8_D1_CHECK,
    },
    {
        "id": "B-W8-D2", "title": "SLO attainment, FCFS vs SJF, simulated on the real scheduler",
        "time": {"learn_min": 17, "build_min": 40},
        "goal": "Find out where SJF helps and what it costs before an hour of T4 time: the real engine and scheduler in virtual time, a mixed workload, TTFT-SLO attainment and a chart.",
        "before": ["Queue policies are merged (B-W8-D1)."],
        "understand": B_W8_D2_MD, "understand_min": 7, "read": READ_B2,
        "code_min": 24, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/bench/policy_sim.py": {"purpose": "The simulation, and the same format from real sweeps.", "chunks": [
                ('"""', 'POLICIES_SCHEMA = "folio.policies/v1"', "The idea and the imports", ["What's real (engine, scheduler, policies) and what's modelled (step time)."]),
                ("@dataclass(frozen=True)", None, "`CostModel`", [
                    "Seconds per step: prefill 20 ms + 0.2 ms per prompt token, decode 30 ms. Rough T4 numbers; only their ratios matter for comparing policies.",
                    "`frozen=True`: a cost model can't be changed by accident halfway through a run."]),
                ("class SimRequest:^1", None, "`SimRequest`", ["When it arrives, and how long its prompt and answer are."]),
                ("class VirtualClock:", None, "`VirtualClock`", ["A number that only moves when told: the engine and the policy both read it."]),
                ("class TimedRunner(", None, "`TimedRunner`", ["The fake runner, plus the step's cost added to the clock before it runs."]),
                ("def mixed_workload(", None, "`mixed_workload`", [
                    "Poisson arrivals: the gap to the next request is `expovariate(rate)`.",
                    "One in five prompts is long (1,000–3,000 tokens). Seeded: the same workload for both policies."]),
                ("def simulate(", None, "`simulate`", [
                    "The real scheduler and engine, sharing the virtual clock.",
                    "If nothing runs, the clock jumps to the next arrival; every request that has arrived is added; then one engine step.",
                    "`ignore_eos=True`: each request produces exactly its output length.",
                    "TTFT = first token time − arrival, in virtual seconds."]),
                ("def attainment(", None, "Attainment and percentiles", ["The share within the SLO; a simple nearest-rank percentile."]),
                ("def compare(", None, "`compare`", [
                    "The same workload for every policy at each rate.",
                    "The long prompts' p99 TTFT is recorded too: that's what SJF costs.",
                    "The cost model and seed go in the file, so the numbers can be reproduced."]),
                ("def from_sweeps(", None, "`from_sweeps`", ["Real T4 sweeps in the same format. A sweep run without SLOs is refused by name."]),
                ("def main(", None, "Command line", ["Simulate by default, or convert sweeps; print one line per row."]),
            ]},
            "folio/bench/plots.py": {"purpose": "The policies chart.", "chunks": [
                ("POLICY_STYLE = ", ".", "Colours", ["One colour and label per policy, used by every policies chart."]),
                ("def policies_chart(", "return save(fig, out)", "`policies_chart`", [
                    "One line per policy: attainment against rate.",
                    "A dashed line at the goal (90% of requests must pass).",
                    "The y axis always runs 0–1: attainment is a share.",
                    "The title says \"simulated\" or \"measured\", from the file."]),
                ('        elif chart["kind"] == "policies":', "made.append(policies_chart(", "In the spec", ["A new chart kind."]),
            ]},
            "notebooks/colab_benchmark.py": {"purpose": "The real comparison, as a notebook cell.", "chunks": [
                ("POLICIES = False", ".", "Parameter", ["Off by default: about an hour."]),
                ("# %% 11. Queue policies", "srv.wait()", "Two servers, two sweeps", [
                    "A fresh paged server per policy, the same sweep, with a 1 s TTFT and 100 ms TPOT SLO."]),
                ("    print(sh(", "# fmt: skip", "The same format", ["`--from-sweeps` turns both sweeps into `results/policies-t4.json`."]),
                ("# %% 12. Copy everything", ".", "", ["The final copy is now cell 12."]),
            ]},
            "results/charts/spec.json": {"purpose": "The chart in the spec.", "chunks": [
                ('"kind": "policies"^2', '"source": "results/policies-sim.json"', "The policies chart", ["From the simulation for now; the T4 file has the same format."]),
            ]},
            "results/policies-sim.json": {"purpose": "The simulation's results.", "generated": "python -m folio.bench.policy_sim"},
            "tests/bench/test_policy_sim.py": {"step": "test", "purpose": "The model, the workload and the result.", "chunks": [
                ("import json", None, "Imports", ["The simulation, the chart and the policies."]),
                ("def test_cost_model", None, "The cost model", ["500 prompt tokens: 0.02 + 0.1 = 0.12 s (`approx`: floating point)."]),
                ("def test_workload_is_seeded", None, "The workload", ["Same seed, same requests; arrivals increase; about 20% long."]),
                ("def test_alone_ttft_is_one_prefill", None, "One request alone", ["Its TTFT is exactly one prefill: 0.02 + 0.0002 × 100."]),
                ("def test_sjf_helps_under_load", None, "The finding", [
                    "No queue at 0.5 requests/s: the same attainment.",
                    "At 3: SJF better by more than 0.2, and the long prompts' p99 worse."]),
                ("def test_same_workload_same_answer", None, "Determinism", ["Two runs, identical TTFTs."]),
                ("def fake_sweep(", None, "", ["A sweep folder with only what `from_sweeps` reads."]),
                ("def test_from_sweeps", None, "From sweeps", ["Rows in order; a sweep without attainment is refused."]),
                ("def test_cli_and_chart", None, "End to end", ["The command writes the file and the chart draws it."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_policy_sim.py", "7 passed"),
                     {"title": "Run the simulation", "cmd": "python -m folio.bench.policy_sim",
                      "explain": "Five rates, both policies, 500 requests each: a second or two. Writes `results/policies-sim.json`.",
                      "expect": "fcfs  rate  1.0  attainment 1.00\n sjf  rate  1.0  attainment 1.00\n...\nfcfs  rate  3.0  attainment 0.27\n sjf  rate  3.0  attainment 0.71\n..."},
                     CI_CHECKS],
        "notes": "the attainment table, and what SJF costs the long prompts at 3 requests/s.",
        "pr_body": "Adds folio/bench/policy_sim.py (FCFS vs SJF on the real engine in virtual time, SLO attainment, and the same format from T4 sweeps), the policies chart, results/policies-sim.json, and notebook cell 11.",
        "check": B_W8_D2_CHECK,
    },
]

DAYS += [
    {
        "id": "B-W8-D3", "title": "Chunked prefill and prefix caching, designed, and the backlog",
        "time": {"learn_min": 18, "build_min": 36},
        "goal": "Write the designs for chunked prefill and prefix caching precisely enough to build from, with first tests and a measurement plan, and order the work after v1.0.",
        "before": ["The policy simulation is merged (B-W8-D2)."],
        "understand": B_W8_D3_MD, "understand_min": 8, "read": READ_B3,
        "code_min": 28, "test_min": 2, "ship_min": 6,
        "code_title": "Write the design",
        "files": {
            "docs/future-work.md": {"purpose": "The two designs and the backlog.", "chunks": [
                ("# Designed, not built", "of the work after v1.0.", "What this page is", ["What v1.0 ships, and what this page does: designs, tests, measurements, and why they were left out."]),
                ("## Why both were left out", None, "Why not now", ["Both need prefill from the middle of a sequence; measuring what we built won."]),
                ("## Shared groundwork", None, "The groundwork", [
                    "Positions from k (for RoPE), attention over the past plus the new tokens with an offset causal mask, and slots from k.",
                    "The first test: 40 + 60 tokens prefilled in two steps must equal 100 in one."]),
                ("## Chunked prefill", None, "Chunked prefill", [
                    "The measured problem, then `num_computed_tokens`, mixed steps, per-sequence `(start, num_new_tokens)`, chunk-by-chunk blocks.",
                    "The prediction (about 540 ms instead of 2,025), how to measure it, and the tests."]),
                ("## Prefix caching", None, "Prefix caching", [
                    "Chained block hashes, reference counts, LRU reuse of free cached blocks, admission from position k, shared blocks never written.",
                    "Memory accounting, quantized caches, the 3.5 MB arithmetic, the measurement and the tests."]),
                ("## Backlog after v1.0", None, "The backlog", ["Eight items in order, each with why and its first test; what's out of scope."]),
            ]},
            "docs/design.md": {"purpose": "A pointer from the stalls section.", "chunks": [
                ("stalls themselves needs chunked prefill", "designed, not built", "The link", ["The decode-first section now says where chunked prefill is designed."]),
            ]},
        },
        "test_run": [DOCS_CHECK],
        "notes": "explain the shared groundwork to yourself in three sentences, as if to Track A.",
        "pr_body": "Adds docs/future-work.md: chunked prefill and prefix caching designed (groundwork, tests, measurement plans) but not built, and the ordered backlog after v1.0.",
        "check": B_W8_D3_CHECK,
    },
    {
        "id": "B-W8-D4", "title": "design.md: the queue-policy decision, and resume bullets",
        "time": {"learn_min": 15, "build_min": 30},
        "goal": "Record the queue-policy decision with its context, evidence, consequences and rejected alternatives, keep older sections true, and write Track B's resume bullets.",
        "before": ["Track A's design section and resume file are merged (A-W8-D4)."],
        "understand": B_W8_D4_MD, "understand_min": 7, "read": READ_B4,
        "code_min": 22, "test_min": 2, "ship_min": 6,
        "code_title": "Write the documents",
        "files": {
            "docs/design.md": {"purpose": "Track B's decision record.", "chunks": [
                ("- **Fits, but not now:**", "Nobody overtakes the head of the queue.", "An old line made true", ["Waiting is in queue order now, arrival order by default."]),
                ("## Queue policies (Track B)", "Preempted sequences always go first.", "Context", ["Where the policy plugs in, and what FCFS and SJF + aging do."]),
                ("### How it was measured", None, "Evidence", ["What's real and what's modelled, the workload, capacity, and the table."]),
                ("### Decision", None, "Decision", ["FCFS stays the default, and why SJF is a flag."]),
                ("### Alternatives we rejected", None, "Rejected", ["Predicted output length, priority classes, and SJF without aging (citing the test)."]),
            ]},
            "docs/resume.md": {"purpose": "Track B's bullets.", "chunks": [
                ("## Engine (Track B)", None, "Track B", ["Four bullets: the scheduler, memory management, admission and preemption, and the policies (labelled simulated)."]),
            ]},
        },
        "test_run": [DOCS_CHECK],
        "notes": "the decision in one sentence you'd say in an interview.",
        "pr_body": "Adds Track B's queue-policy section to docs/design.md (context, evidence, decision, rejected alternatives), updates the Who may start section, and adds Track B's resume bullets.",
        "check": B_W8_D4_CHECK,
    },
    {
        "id": "B-W8-D5", "title": "Track B's questions and answers, and a cross-teach",
        "time": {"learn_min": 14, "build_min": 40},
        "goal": "Write the questions an engineer would ask about the engine, with answers that cite evidence, then teach the scheduler and block manager to another track.",
        "before": ["Track A's questions are merged (A-W8-D5): today adds to the same file."],
        "understand": B_W8_D5_MD, "understand_min": 8, "read": READ_B5,
        "code_min": 18, "test_min": 15, "ship_min": 7,
        "code_title": "Write the questions",
        "files": {
            "docs/qa.md": {"purpose": "Track B's questions.", "chunks": [
                ("## Engine (Track B)", "12 KiB per token copied each way.", "Batching and memory", ["Continuous batching, why batching helps, the cap, preemption and recompute."]),
                ("**What do 400 and 429 mean?**", None, "Admission and policies", ["400 vs 429, FCFS as default, trusting the simulation, and the features not built."]),
            ]},
        },
        "test_title": "Cross-teach",
        "test_run": [DOCS_CHECK,
                     {"title": "Teach it, then be asked", "cmd": "",
                      "explain": "15 minutes: explain the scheduler and block manager to a developer from Track A or C, no slides. Then they ask Track B's questions at random. Rewrite every answer where you stumbled, in simpler words, and commit."}],
        "notes": "where you stumbled while teaching, and the simpler explanation.",
        "pr_body": "Adds Track B's questions and evidence-backed answers to docs/qa.md.",
        "check": B_W8_D5_CHECK,
    },
    # ============================================================ TRACK C
    {
        "id": "C-W8-D1", "title": "GPU energy per run: idle baseline, net energy, tokens per joule",
        "time": {"learn_min": 25, "build_min": 34},
        "goal": "Measure what a benchmark run costs in energy from the GPU's own counter, separate idle power from the work, and record tokens per joule in every results file.",
        "before": ["Week 7 is merged and tagged v0.7."],
        "understand": C_W8_D1_MD, "understand_min": 10, "read": READ_C1,
        "code_min": 18, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/bench/energy.py": {"purpose": "The meter and the arithmetic.", "chunks": [
                ('"""', "from typing import Protocol", "The idea", ["The NVML counter, idle power, and total vs net, in the module's docstring."]),
                ("class EnergyMeter(Protocol):", None, "`EnergyMeter`", ["Anything with `joules()`: the real meter, or a fake in tests."]),
                ("class NvmlEnergyMeter:", None, "`NvmlEnergyMeter`", [
                    "`pynvml` is imported inside, so machines without it can still import this module.",
                    "Reads the counter once at construction: a GPU without one fails here, not halfway through a run.",
                    "Millijoules → joules."]),
                ("def nvml_meter(", None, "`nvml_meter`", ["`None` on any failure: no GPU, no driver, no package."]),
                ("def idle_power(", None, "`idle_power`", ["Counter, sleep, counter: watts. `sleep` and `clock` are arguments so tests can fake time."]),
                ("def energy_summary(", None, "`energy_summary`", [
                    "Net energy is clamped at 0; net tokens/J is `None` rather than infinite or negative.",
                    "Guards against division by zero for empty runs."]),
            ]},
            "folio/bench/results.py": {"purpose": "Energy in the results file.", "chunks": [
                ("    energy: dict | None = None,", ".", "Parameter", ["Optional: most runs don't measure energy."]),
                ("    if energy:", 'summary["energy"] = energy', "Stored", ["Under `summary.energy`, next to the latency numbers."]),
            ]},
            "folio/bench/run.py": {"purpose": "`--energy`.", "chunks": [
                ("from folio.bench.energy import", ".", "Import", ["The three functions."]),
                ('    ap.add_argument("--energy"', ".", "The flag", ["Off by default."]),
                ("    meter = nvml_meter() if args.energy else None", "idle_w = idle_power(meter)", "Before the repeats", [
                    "No NVML with `--energy`: stop with a clear message.",
                    "Idle power once, before any request."]),
                ("        j0 = meter.joules() if meter else 0.0", ".", "Around each repeat", ["The counter before the run…"]),
                ("        energy = None", "energy = energy_summary(", "", ["…and after: energy, with tokens from the requests that succeeded."]),
                ("            write_results(", "            )", "Saved", ["Energy is passed with everything else."]),
            ]},
            "folio/bench/stats.py": {"purpose": "Energy across repeats.", "chunks": [
                ('ENERGY = ["energy.tokens_per_j"', ".", "The metrics", ["Tokens per joule, net tokens per joule, average power."]),
                ("    measured_energy = all(", "for m in HEADLINE + (ENERGY", "Aggregated", ["Only if every repeat measured energy: a mean over some repeats would mislead."]),
            ]},
            "pyproject.toml": {"purpose": "An optional extra.", "chunks": [
                ('energy = ["nvidia-ml-py"]', ".", "`[energy]`", ["`pip install -e \".[energy]\"` on the T4; laptops and CI don't need it."]),
            ]},
            "tests/bench/test_energy.py": {"step": "test", "purpose": "Energy without a GPU.", "chunks": [
                ("import json", None, "Imports", ["The run command, results and aggregates, and the fake server."]),
                ("class FakeMeter:", None, "A fake meter", ["Joules grow with a fake clock at a chosen wattage."]),
                ("def test_idle_power", None, "Idle power", ["10 W for 5 fake seconds measures 10 W."]),
                ("def test_energy_summary_example", None, "The worked example", ["600 J, 20 s, 10 W idle, 3,000 tokens: 30 W, 400 J net, 5 and 7.5 tokens/J."]),
                ("def test_net_never_negative", None, "Noise", ["Below idle × duration: 0 J net and `None`."]),
                ("def test_no_nvml_means_none", None, "No NVML", ["Making `import pynvml` fail gives `None`."]),
                ("def run_with_meter(", None, "", ["A real run against the fake server with a fake meter that reports 50 J."]),
                ("def test_run_records_energy", None, "In the results", ["50 J, and tokens/J from the run's own tokens."]),
                ("def test_repeats_aggregate_energy", None, "In aggregates", ["Two repeats, two values."]),
                ("def test_no_energy_flag_without_gpu", None, "No GPU", ["`--energy` stops with a message that names NVML."]),
                ("def test_aggregate_without_energy_unchanged", None, "Unchanged", ["Runs without energy aggregate exactly as before."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_energy.py", "8 passed"), CI_CHECKS],
        "notes": "the total vs net distinction, and the worked example.",
        "pr_body": "Adds folio/bench/energy.py (NVML energy counter, idle power, net energy, tokens per joule), run.py --energy, energy in results files and aggregates, and the [energy] extra.",
        "check": C_W8_D1_CHECK,
    },
    {
        "id": "C-W8-D2", "title": "Energy runs: FP16 vs INT8 at four loads, and the chart",
        "time": {"learn_min": 18, "build_min": 36},
        "goal": "Set up the T4 energy runs (FP16 and INT8 KV at four loads, three repeats) and the grouped-bar chart that will show them.",
        "before": ["Energy measurement is merged (C-W8-D1)."],
        "understand": C_W8_D2_MD, "understand_min": 8, "read": READ_C2,
        "code_min": 20, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/bench/plots.py": {"purpose": "The energy chart.", "chunks": [
                ("ENERGY_STYLE = ", ".", "Colours", ["One per KV precision."]),
                ("def energy_chart(", "return save(fig, out)", "`energy_chart`", [
                    "Loads in the order given; two bars per load, offset by half a bar width either side.",
                    "Means and error bars from the aggregates (`value` from Week 6).",
                    "Bars from zero, labels inside the bars, a neutral title, and the note at the bottom."]),
                ('        elif chart["kind"] == "energy":', "made.append(energy_chart(", "In the spec", ["A new chart kind."]),
            ]},
            "notebooks/colab_benchmark.py": {"purpose": "The runs, as a notebook cell.", "chunks": [
                ("ENERGY = False", ".", "Parameter", ["Off by default: about an hour."]),
                ("# %% 12. Energy", None, "Cell 12", [
                    "Installs the `[energy]` package, then for each precision: a fresh server, and four loads with three repeats each and `--energy`.",
                    "Results copied to Drive after each precision."]),
                ("# %% 13. Copy everything", ".", "", ["The final copy is now cell 13."]),
            ]},
            "results/charts/spec.json": {"purpose": "The chart in the spec.", "chunks": [
                ('"kind": "energy"^2', '"entries": [', "The energy chart", ["The note says what the numbers depend on."]),
                ('"0.5 req/s"^1', None, "Low loads", ["0.5 and 1 request/s, FP16 then INT8."]),
                ('"2 req/s"^1', None, "High loads", ["2 and 4 requests/s."]),
            ]},
            "tests/bench/test_plots.py": {"step": "test", "purpose": "The chart draws, and refuses the wrong data.", "chunks": [
                ("    energy_chart,", ".", "Import", ["The new chart."]),
                ("from folio.bench.stats import aggregate_repeats", ".", "", ["To build aggregates in tests."]),
                ("def fake_energy_agg(", None, "Fake aggregates", ["Two repeats with an energy section each, aggregated as `run.py` would."]),
                ("def test_energy_chart_files", None, "It draws", ["Three entries (one load has only FP16): PNG and SVG written."]),
                ("def test_energy_chart_needs_energy", None, "Wrong data", ["A run without `--energy` raises instead of drawing."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_plots.py", "8 passed"),
                     {"title": "Run the energy cell on the T4", "cmd": "# In the Colab notebook: set ENERGY = True, then Runtime → Run all",
                      "explain": "About an hour. Download `results/energy-t4/` and commit it in the integration PR; then `python -m folio.bench.plots` draws the chart."},
                     CI_CHECKS],
        "notes": "your prediction for both questions, to compare with the T4 numbers.",
        "pr_body": "Adds the energy chart (tokens per joule, FP16 vs INT8 at four loads, grouped bars from zero), its spec entry, and notebook cell 12 for the T4 runs.",
        "check": C_W8_D2_CHECK,
    },
    {
        "id": "C-W8-D3", "title": "The v1.0 README: every result, labelled, and how to run it",
        "time": {"learn_min": 16, "build_min": 34},
        "goal": "Make the README the v1.0 front page: correct numbers, the quality, scheduling and energy sections with their sources, the 8-week status, and commands that were actually run.",
        "before": ["The quality table (A-W8-D3) and the policy simulation (B-W8-D2) are merged."],
        "understand": C_W8_D3_MD, "understand_min": 8, "read": READ_C3,
        "code_min": 26, "test_min": 2, "ship_min": 6,
        "code_title": "Write the README",
        "code_prep": [{"title": "Draw the policies chart", "cmd": "python -c \"from folio.bench.plots import policies_chart; policies_chart('results/policies-sim.json', 'results/charts/policies')\"",
                       "explain": "Draws only the chart whose data exists today (the others wait for the T4 runs). Writes `results/charts/policies.png` and `.svg`."}],
        "files": {
            "README.md": {"purpose": "The v1.0 front page.", "chunks": [
                ("| **KV-cache quantization**", ".", "Quantization", ["What the scales really are now."]),
                ("| INT4 (+ scales) |", ".", "INT4 capacity", ["3,456 B per token: 16,112 blocks, 257,792 tokens in the 2 GiB budget."]),
                ("INT8 with calibrated keys is free", "INT4 is unusable", "What the quality table says", ["Two sentences under the generated table."]),
                ("### Scheduling: who waits", "FCFS stays the default", "Scheduling", ["Labelled simulated, with the chart, three rows and what SJF costs."]),
                ("### Energy", "*Filled in from the T4 runs.*", "Energy", ["A placeholder naming the notebook cell."]),
                ("| Chart | Question it answers | Data |", "| Energy | Tokens per joule", "The charts", ["Where each chart's data comes from."]),
                ("| Milestone | Week | Status |", "| Chunked prefill, prefix caching |", "Status", ["One row per week, and the designed features."]),
                ("Serve the model with paged KV memory", "=```", "Serving", [
                    "The serve command and the laptop variant, then a streaming `curl`. Both were run before being written down."]),
                ("Measure it (", "=```", "Measuring", ["A short benchmark run and the perplexity command."]),
                ("folio/            the engine:", ".", "Layout", ["`quality/` is Track A's."]),
                ("docs/             design.md", ".", "", ["`future-work.md`."]),
                ("The [roadmap](roadmap/) is our 8-week plan", ".", "Team", ["8 weeks, 48 days per developer."]),
            ]},
            "results/charts/README.md": {"purpose": "Every chart kind listed.", "chunks": [
                ("- **memory**:", "- **energy**:", "Chart kinds", ["Memory, policies and energy join progression and latency."]),
            ]},
            "results/charts/policies.png": {"purpose": "The chart the README shows.", "generated": "python -c \"from folio.bench.plots import policies_chart; policies_chart('results/policies-sim.json', 'results/charts/policies')\""},
            "results/charts/policies.svg": {"purpose": "The same chart as a vector image, sharp at any size. The command above writes both files; you don't run it twice.", "generated": "python -c \"from folio.bench.plots import policies_chart; policies_chart('results/policies-sim.json', 'results/charts/policies')\""},
        },
        "test_run": [DOCS_CHECK],
        "notes": "the one README number you'd defend first, and its source.",
        "pr_body": "The v1.0 README: corrected INT4 capacity, quality/scheduling/energy sections labelled by source, charts by data source, the 8-week status, tested serve and measure commands; adds the policies chart.",
        "check": C_W8_D3_CHECK,
    },
    {
        "id": "C-W8-D4", "title": "A five-minute demo script, and resume bullets",
        "time": {"learn_min": 16, "build_min": 38},
        "goal": "Write a five-minute demo in five beats, each a checked command with a fallback, and Track C's resume bullets.",
        "before": ["The v1.0 README is merged (C-W8-D3)."],
        "understand": C_W8_D4_MD, "understand_min": 8, "read": READ_C4,
        "code_min": 24, "test_min": 8, "ship_min": 6,
        "code_title": "Write the script",
        "files": {
            "docs/demo.md": {"purpose": "The demo script.", "chunks": [
                ("# The demo: five minutes, one T4", "is a saved output or chart", "The one idea", ["What the audience must leave with, and the rule that every step has a fallback."]),
                ("## Before the demo", None, "Before", ["Install, download, start the server, open the panes and charts."]),
                ("## 1. It is a real model", None, "Beat 1", ["The SDK streams; the tests prove the match."]),
                ("## 2. Many users at once", None, "Beat 2", ["Load in the background, stats while it runs, then the progression chart."]),
                ("## 3. A hard memory cap", None, "Beat 3", ["4,531 blocks; the burst verdict; the preemption warning; the memory chart."]),
                ("## 4. Twice the users", None, "Beat 4", ["The INT8 restart, 8,788 blocks, the quality table."]),
                ("## 5. Who waits", None, "Beat 5", ["The policies chart, labelled simulated."]),
                ("## Close", None, "Close", ["One sentence, and what's next."]),
                ("## If something fails on stage", None, "Fallbacks", ["One line per likely failure."]),
            ]},
            "docs/resume.md": {"purpose": "Track C's bullets.", "chunks": [
                ("## Serving & Evaluation (Track C)", None, "Track C", ["The server and bridge, the harness, the memory-cap experiment, energy and generated results."]),
            ]},
        },
        "test_title": "Run it once",
        "test_run": [DOCS_CHECK,
                     {"title": "Run the demo once, with a timer", "cmd": "",
                      "explain": "On a laptop (drop `--device cuda`, use `--memory 3GiB`) or the T4: every command in the script, in order, timed. Fix anything that didn't do what the script says, and cut until it fits in five minutes."}],
        "notes": "how long each beat took, and what you cut.",
        "pr_body": "Adds docs/demo.md (five beats, each a checked command with a fallback) and Track C's resume bullets.",
        "check": C_W8_D4_CHECK,
    },
    {
        "id": "C-W8-D5", "title": "Track C's questions and answers, and the full rehearsal",
        "time": {"learn_min": 16, "build_min": 40},
        "goal": "Write the evaluation and serving questions with answers checked against the code, then rehearse all three tracks' questions and the demo together.",
        "before": ["Track B's questions are merged (B-W8-D5): today adds to the same file."],
        "understand": C_W8_D5_MD, "understand_min": 6, "read": READ_C5,
        "code_min": 18, "test_min": 15, "ship_min": 7,
        "code_title": "Write the questions",
        "files": {
            "docs/qa.md": {"purpose": "Track C's questions.", "chunks": [
                ("## Serving & Evaluation (Track C)", "not only the mean.", "Serving and metrics", ["The bridge (checked against its code), compatibility, and the latency metrics."]),
                ("**Why open-loop load with Poisson arrivals?**", None, "Evaluation", ["Open loop, reproducibility, max users, energy, informal numbers, and what's next."]),
            ]},
        },
        "test_title": "Rehearse together",
        "test_run": [DOCS_CHECK,
                     {"title": "The full rehearsal", "cmd": "",
                      "explain": "All three of you, 20 minutes: each asks another track's questions at random, answers name their evidence. Then the demo once through with a timer. Fix what failed, and commit."}],
        "notes": "the benchmarking crime your results are most exposed to, and your answer.",
        "pr_body": "Adds Track C's questions and answers (checked against the code) to docs/qa.md.",
        "check": C_W8_D5_CHECK,
    },
]

# ============================================================ DAY 6: v1.0
W8_TEACH = """About 6 minutes each, as you'd tell an interviewer.

- **A:** perplexity through the cache, the outlier key channels, calibration (+3.9% → +0.1%), INT4 in nibbles and the quality table.
- **B:** FCFS vs SJF with aging, the simulation on the real scheduler (0.27 → 0.71 at 3 requests/s, and what it costs), and the designs for chunked prefill and prefix caching.
- **C:** energy from the NVML counter (total vs net), the energy runs, the v1.0 README and the demo."""
W8_REVIEW = "A reviews C's README numbers against results/, B reviews A's design section, C reviews B's future-work design. Then run the demo once, all together."
W8_MILESTONE = ("**Project complete: v1.0.** Folio serves OpenAI-compatible requests from a from-scratch Qwen2.5-0.5B with a paged, "
                "quantized KV cache (INT8 and INT4 with calibrated keys) and a memory-aware continuous-batching scheduler with two "
                "queue policies. The README, design notes, demo and Q&A tell the story, every table regenerates from results/, and "
                "all three developers can answer questions about every part. C creates the **v1.0** release.")
W8_D6_CHECK = [
    {"q": "Which three numbers answer Folio's research question?", "a": "Users that fit under the cap per precision (4,531 / 8,788 / 16,112 blocks in 2 GiB for FP16 / INT8 / INT4), the perplexity change (+0.1% INT8, +11.7% INT4 with calibrated keys), and the latency under load from the T4 sweeps."},
    {"q": "Why is this release 1.0 and not 0.8?", "a": "Semantic versioning reserves 0.y.z for development where anything may change. v1.0 marks the finished project: its interfaces, results and documents are what the team will present and stand behind."},
    {"q": "Which numbers in the README are not T4 measurements, and how are they labelled?", "a": "The policy comparison (simulated on the real scheduler) and the laptop perplexity numbers (Apple laptop CPU, informal). Energy stays a placeholder until cell 12 runs."},
    {"q": "What would you build next, and where is it designed?", "a": "Chunked prefill, then prefix caching, which share the prefill-from-position-k groundwork; docs/future-work.md has the designs, first tests and the ordered backlog."},
]
for _t, _tag in (("A", None), ("B", None), ("C", "v1.0")):
    DAYS.append(integration_day(
        f"{_t}-W8-D6", "Final integration: v1.0",
        "Merge every Week 8 PR, run everything on `main`, rehearse the demo together, and teach each other what you built." + (" Then tag and release v1.0." if _tag else ""),
        merge_note="Merge in day order within each track; A's quality table before C's README (C quotes it), B's simulation before C's README, and the three docs/qa.md PRs A, then B, then C.",
        teach=W8_TEACH, review=W8_REVIEW, milestone=W8_MILESTONE, tag=_tag, read=READ_D6))
    DAYS[-1]["check"] = W8_D6_CHECK

# Every Week 8 page: its own branch name, tier and dependencies (the earlier plan's no longer apply)
DEPS = {
    "A-W8-D1": ([("A-W7-D5", "INT8 pool")], [("A-W8-D2", "the INT8 loss to explain")]),
    "A-W8-D2": ([("A-W8-D1", "perplexity through the cache")], [("A-W8-D3", "calibrated scales"), ("C-W8-D2", "INT8 for the energy runs")]),
    "A-W8-D3": ([("A-W8-D2", "INT4 and calibration")], [("A-W8-D4", "the numbers"), ("C-W8-D3", "the quality table")]),
    "A-W8-D4": ([("A-W8-D3", "quality table")], [("B-W8-D4", "design.md and resume.md exist")]),
    "A-W8-D5": ([("A-W8-D4", "design section")], [("B-W8-D5", "docs/qa.md exists")]),
    "B-W8-D1": ([("B-W7-D3", "preemption")], [("B-W8-D2", "policies to compare")]),
    "B-W8-D2": ([("B-W8-D1", "queue policies")], [("C-W8-D3", "the scheduling results")]),
    "B-W8-D3": ([("B-W8-D2", "the engine as built")], [("C-W8-D3", "status links to the design")]),
    "B-W8-D4": ([("B-W8-D2", "the evidence"), ("A-W8-D4", "design.md and resume.md")], [("B-W8-D5", "the decision to defend")]),
    "B-W8-D5": ([("A-W8-D5", "docs/qa.md")], [("C-W8-D5", "Track B's questions")]),
    "C-W8-D1": ([("C-W6-D3", "repeats and aggregates")], [("C-W8-D2", "energy in results")]),
    "C-W8-D2": ([("C-W8-D1", "energy measurement"), ("A-W8-D2", "--kv-dtype")], [("C-W8-D3", "the energy section")]),
    "C-W8-D3": ([("A-W8-D3", "quality table"), ("B-W8-D2", "policy simulation")], [("C-W8-D4", "the README to demo from")]),
    "C-W8-D4": ([("C-W8-D3", "v1.0 README"), ("B-W8-D4", "resume.md")], [("C-W8-D5", "the demo to rehearse")]),
    "C-W8-D5": ([("B-W8-D5", "docs/qa.md")], []),
}
for _t in "ABC":
    DEPS[f"{_t}-W8-D6"] = ([(f"{x}-W8-D5", "every Week 8 PR") for x in "ABC"], [])
for _d in DAYS:
    _t, _n = _d["id"][0], _d["id"][-1]
    _d.setdefault("branch", f"{_t.lower()}/w8d{_n}-work")
    _d.setdefault("tier", "Must")
    if _d["id"] in DEPS:
        _needs, _unblocks = DEPS[_d["id"]]
        _d["deps"] = {"needs": [{"id": i, "note": n} for i, n in _needs],
                      "unblocks": [{"id": i, "note": n} for i, n in _unblocks]}
