# Datasets

Datasets are never committed. `bash scripts/download_data.sh` fetches them into `data/raw/` (add `--model` for the weights), and `.venv/bin/python scripts/preprocess_data.py` writes benchmark-ready files to `data/processed/`. Both scripts are safe to re-run.

## ShareGPT V3 (unfiltered, cleaned split)

Main workload: real user prompts with realistic prompt and output lengths.

- Source: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered
- Size: 642 MB
- Tier: Must
- Fetch: scripts/download_data.sh (ShareGPT_V3_unfiltered_cleaned_split.json)
- Fields: id, conversations[].from (human / gpt), conversations[].value
- Processed: data/processed/sharegpt.jsonl (first human turn, Qwen token lengths, vLLM-style length filter) and sharegpt_sample_1000_seed0.jsonl
- Used on: C-W3-D4, C-W4-D5, C-W5-D3

## BurstGPT v1.1 (without failures)

Bursty real-world arrival times and token counts, replayed to stress the scheduler and the memory cap.

- Source: https://github.com/HPMLL/BurstGPT
- Size: 136 MB
- Tier: Must
- Fetch: scripts/download_data.sh (BurstGPT_without_fails_2.csv)
- Fields: Timestamp, Model, Request tokens, Response tokens, Total tokens, Log Type
- Processed: data/processed/burstgpt.parquet (t seconds from first request, token counts)
- Used on: C-W5-D1, B-W7-D4

## WikiText-2 (raw)

Output quality: perplexity of FP16 vs INT8 vs INT4 KV caches.

- Source: https://huggingface.co/datasets/Salesforce/wikitext
- Size: 7.7 MB (3 parquet splits)
- Tier: Must
- Fetch: scripts/download_data.sh (wikitext-2-raw-v1 parquet)
- Fields: text
- Processed: data/processed/wikitext2_test.txt (test split joined with blank lines)
- Used on: A-W8-D1, A-W8-D2, A-W8-D3

## Azure LLM Inference Trace 2023

Production arrival pattern for conversation and coding services. Downloaded with the others but not used in the 8-week plan: a second workload is a post-v1.0 idea.

- Source: https://github.com/Azure/AzurePublicDataset
- Size: 1 MB
- Tier: Stretch
- Fetch: scripts/download_data.sh (AzureLLMInferenceTrace_conv.csv, _code.csv)
- Fields: TIMESTAMP, ContextTokens, GeneratedTokens
- Processed: data/processed/azure_conv.parquet, azure_code.parquet
- Used on: not used in the 8-week plan
