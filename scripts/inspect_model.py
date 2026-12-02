"""List every tensor in Qwen2.5-0.5B-Instruct and count its parameters.

Run: python scripts/inspect_model.py
Reads only the safetensors header, so it's instant even though the file is 988 MB.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from safetensors import safe_open

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
CONFIG_FIELDS = [
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "vocab_size",
    "rope_theta",
    "tie_word_embeddings",
]


def tensor_shapes(model_dir: Path = MODEL_DIR) -> dict[str, list[int]]:
    """Name -> shape for every tensor in the checkpoint, read from the file header only."""
    shapes = {}
    with safe_open(model_dir / "model.safetensors", framework="pt") as f:
        for name in f.keys():
            shapes[name] = list(f.get_slice(name).get_shape())
    return shapes


def main() -> None:
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    print("config:")
    for key in CONFIG_FIELDS:
        print(f"  {key:22} {cfg[key]}")

    shapes = tensor_shapes()
    print(f"\n{len(shapes)} tensors. Layer 0:")
    for name, shape in sorted(shapes.items()):
        if name.startswith("model.layers.0."):
            print(f"  {name.removeprefix('model.layers.0.'):32} {shape}")
    print("Outside the layers:")
    for name, shape in sorted(shapes.items()):
        if not name.startswith("model.layers."):
            print(f"  {name:32} {shape}")

    total = sum(math.prod(s) for s in shapes.values())
    embed = math.prod(shapes["model.embed_tokens.weight"])
    print(f"\ntotal parameters: {total:,}")
    print(f"embedding table:  {embed:,} ({embed / total:.1%} of the model)")
    print(f"lm_head.weight present: {'lm_head.weight' in shapes}")


if __name__ == "__main__":
    main()
