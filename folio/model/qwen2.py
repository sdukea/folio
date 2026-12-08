"""Folio's own Qwen2 forward pass (no KV cache yet)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from folio.cache.contiguous import ContiguousKVCache
from folio.cache.store import SeqCacheStore
from folio.interfaces import AttnMetadata
from folio.model.attention import Qwen2Attention
from folio.model.batch import PackedBatch
from folio.model.config import ModelConfig
from folio.model.layers import RMSNorm
from folio.model.loader import load_weights
from folio.model.mlp import Qwen2MLP
from folio.model.rope import RotaryCache


class Qwen2DecoderLayer(nn.Module):
    """One of the 24 identical layers: attention, then the MLP, each with a residual add."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Qwen2Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = Qwen2MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: ContiguousKVCache | None = None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn = self.self_attn(self.input_layernorm(x), cos, sin, cache, layer_idx, positions)
        h = x + attn
        return h + self.mlp(self.post_attention_layernorm(h))

    def forward_packed(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        meta: AttnMetadata,
        store: SeqCacheStore,
        request_ids: list[str],
        layer_idx: int,
    ) -> torch.Tensor:
        """The same layer for a packed batch: attention writes every sequence's cache."""
        normed = self.input_layernorm(x)
        h = x + self.self_attn.forward_packed(normed, cos, sin, meta, store, request_ids, layer_idx)
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen2Model(nn.Module):
    """Embedding table, 24 layers and the final norm. Attribute names match the checkpoint."""

    def __init__(self, cfg: ModelConfig, max_positions: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Qwen2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        rope = RotaryCache(cfg.head_dim, cfg.rope_theta, max_positions)
        # Buffers move with model.to(device). persistent=False keeps them out of state_dict(),
        # because they're computed, not loaded from the checkpoint.
        self.register_buffer("rope_cos", rope.cos, persistent=False)
        self.register_buffer("rope_sin", rope.sin, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        capture: list[torch.Tensor] | None = None,
        cache: ContiguousKVCache | None = None,
    ) -> torch.Tensor:
        """input_ids, positions: int64 [T] -> hidden states [T, hidden], after the final norm.

        If `capture` is a list, the embedding output and every layer's output are appended
        to it, for comparing with Hugging Face layer by layer.
        """
        if positions.max().item() >= self.rope_cos.shape[0]:
            raise ValueError("position beyond max_positions")
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]  # looked up once per pass
        if capture is not None:
            capture.append(x)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache, i, positions)
            if capture is not None:
                capture.append(x)
        return self.norm(x)

    def forward_packed(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        meta: AttnMetadata,
        store: SeqCacheStore,
        request_ids: list[str],
    ) -> torch.Tensor:
        """A packed batch through all layers -> hidden states [T, hidden]."""
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]
        for i, layer in enumerate(self.layers):
            x = layer.forward_packed(x, cos, sin, meta, store, request_ids, i)
        return self.norm(x)


class Qwen2ForCausalLM(nn.Module):
    """The model plus the output step that turns hidden states into scores for every token."""

    def __init__(self, cfg: ModelConfig, max_positions: int = 4096) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = Qwen2Model(cfg, max_positions)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        capture: list[torch.Tensor] | None = None,
        cache: ContiguousKVCache | None = None,
        last_only: bool = False,
    ) -> torch.Tensor:
        """-> logits [T, vocab]. The output layer reuses the embedding table (tied weights).

        last_only=True scores only the last position, all generation needs, which skips most
        of the work of the 151,936-wide output layer.
        """
        hidden = self.model(input_ids, positions, capture, cache)
        if last_only:
            hidden = hidden[-1:]
        return hidden @ self.model.embed_tokens.weight.T

    def forward_packed(
        self, batch: PackedBatch, store: SeqCacheStore, request_ids: list[str]
    ) -> torch.Tensor:
        """One forward pass for every scheduled sequence -> logits [num_seqs, vocab].

        Only each sequence's last token is scored: that's all choosing the next token needs.
        """
        hidden = self.model.forward_packed(
            batch.input_ids, batch.positions, batch.meta, store, request_ids
        )
        return hidden[batch.last_token_index] @ self.model.embed_tokens.weight.T

    @classmethod
    def from_pretrained(
        cls, model_dir: str | Path, dtype: torch.dtype = torch.float32, device: str = "cpu"
    ) -> Qwen2ForCausalLM:
        """Build the model from config.json and load model.safetensors into it."""
        cfg = ModelConfig.from_json(Path(model_dir) / "config.json")
        model = cls(cfg)
        # strict=True: every checkpoint tensor must find a parameter and vice versa.
        model.load_state_dict(load_weights(model_dir), strict=True)
        return model.to(device=device, dtype=dtype).eval()
