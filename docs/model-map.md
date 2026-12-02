# Qwen2.5-0.5B-Instruct: what every tensor does

24 identical decoder layers, each with the 12 tensors below (names start with `model.layers.N.`).
Shapes are `[out, in]`, as PyTorch's `nn.Linear` stores them.

| Tensor | Shape | Role |
|---|---|---|
| `input_layernorm.weight` | [896] | RMSNorm scale applied before attention |
| `self_attn.q_proj.weight` | [896, 896] | Projects each token to 14 query heads × 64 |
| `self_attn.q_proj.bias` | [896] | Query bias (Qwen2 uses biases on Q, K and V) |
| `self_attn.k_proj.weight` | [128, 896] | Projects to 2 key heads × 64 (grouped-query attention) |
| `self_attn.k_proj.bias` | [128] | Key bias |
| `self_attn.v_proj.weight` | [128, 896] | Projects to 2 value heads × 64 |
| `self_attn.v_proj.bias` | [128] | Value bias |
| `self_attn.o_proj.weight` | [896, 896] | Mixes the 14 heads' outputs back into 896 numbers (no bias) |
| `post_attention_layernorm.weight` | [896] | RMSNorm scale applied before the MLP |
| `mlp.gate_proj.weight` | [4864, 896] | SwiGLU gate: widens to 4,864 |
| `mlp.up_proj.weight` | [4864, 896] | SwiGLU up projection |
| `mlp.down_proj.weight` | [896, 4864] | Narrows back to 896 |

Outside the layers:

| Tensor | Shape | Role |
|---|---|---|
| `model.embed_tokens.weight` | [151936, 896] | One row per vocabulary token; also the output projection (tied) |
| `model.norm.weight` | [896] | Final RMSNorm before the logits |

There is no `lm_head.weight`: the logits reuse the embedding table (`tie_word_embeddings: true`).
