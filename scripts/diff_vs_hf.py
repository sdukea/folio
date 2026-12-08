"""Compare Folio's Qwen2 with Hugging Face's, layer by layer (float32, CPU).

Run: python scripts/diff_vs_hf.py
If a layer's difference jumps, the bug is in that layer.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from folio.model.qwen2 import Qwen2ForCausalLM

MODEL = "models/Qwen2.5-0.5B-Instruct"


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    messages = [{"role": "user", "content": "What is a KV cache?"}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = torch.tensor(tok.encode(text))
    positions = torch.arange(len(ids))

    ref = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager"
    )
    ours = Qwen2ForCausalLM.from_pretrained(MODEL)

    with torch.no_grad():
        hf = ref.eval()(ids[None], output_hidden_states=True)
        states: list[torch.Tensor] = []
        logits = ours(ids, positions, capture=states)

    print(f"{len(ids)} tokens. Max absolute difference per layer:")
    print(f"  embedding  {(states[0] - hf.hidden_states[0][0]).abs().max().item():.2e}")
    for i in range(1, 24):  # HF's last hidden state has the final norm applied, so stop at 23
        print(f"  layer {i - 1:2d}   {(states[i] - hf.hidden_states[i][0]).abs().max().item():.2e}")
    final = ours.model.norm(states[24])
    print(f"  final norm {(final - hf.hidden_states[24][0]).abs().max().item():.2e}")
    print(f"  logits     {(logits - hf.logits[0]).abs().max().item():.2e}")
    same = torch.equal(logits.argmax(-1), hf.logits[0].argmax(-1))
    print(f"predicted token identical at every position: {same}")


if __name__ == "__main__":
    main()
