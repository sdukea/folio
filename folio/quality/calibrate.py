"""Per-channel key scales for the INT8 and INT4 KV pools (A-W8-D2).

Qwen's keys have a few channels about 30x larger than the rest. With one scale per head (or
group), those channels set the scale and every ordinary key gets only a few levels: INT8
cost 8% perplexity (A-W8-D1). The fix: measure each channel's largest |key| on calibration
text once, divide keys by it before quantizing and multiply back after. Then every channel
spans about the same range.

    python scripts/calibrate_kv.py      # writes results/kv-calibration.pt
    python -m folio.server --runner paged --kv-dtype int4 --kv-calibration results/kv-calibration.pt

Calibrate on text the evaluation never sees (WikiText-2 *train*; perplexity uses *test*).
"""

from __future__ import annotations

from pathlib import Path

import torch

from folio.engine.blocks import num_blocks_for
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner


@torch.no_grad()
def calibrate_key_scales(
    model: Qwen2ForCausalLM, token_ids: list[int], chunk: int = 512
) -> torch.Tensor:
    """The largest |key| per layer, KV head and channel: [layers, kv_heads, head_dim]."""
    c = model.cfg
    amax = torch.zeros(c.num_hidden_layers, c.num_key_value_heads, c.head_dim)
    runner = PagedRunner(model, num_blocks=num_blocks_for(chunk), kv_dtype="auto")
    write = runner.pool.write

    def observe(layer, k, v, slot_mapping, check=False):  # watch every key on its way in
        amax[layer] = torch.maximum(amax[layer], k.abs().amax(dim=0).float().cpu())
        write(layer, k, v, slot_mapping, check)

    runner.pool.write = observe  # this runner only; the class is untouched
    for i, start in enumerate(range(0, len(token_ids), chunk)):
        piece = list(token_ids[start : start + chunk])
        seq = Sequence(f"cal{i}", piece, SamplingParams(max_tokens=1))
        seq.set_status(SequenceStatus.RUNNING)
        runner.logits(SchedulerOutput([seq], is_prefill=True, num_batched_tokens=len(piece)))
        runner.free(seq)
    return amax.clamp(min=1e-3)  # a channel that never moved still divides safely


def save_key_scales(scales: torch.Tensor, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(scales, path)


def load_key_scales(path: str | Path) -> torch.Tensor:
    return torch.load(path, weights_only=True)  # weights_only: a plain tensor, no pickled code
