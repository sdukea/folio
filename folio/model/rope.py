"""Rotary position embeddings (RoPE) for Qwen2: rotation speeds and the cos/sin tables."""

from __future__ import annotations

import torch


def rope_inv_freq(head_dim: int, theta: float) -> torch.Tensor:
    """Rotation speed of each pair of dimensions: theta ** (-2i / head_dim), i = 0 .. d/2 - 1."""
    if head_dim % 2:
        raise ValueError("RoPE rotates pairs of numbers, so head_dim must be even")
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    return 1.0 / (theta**exponents)


class RotaryCache:
    """Precomputed cos/sin for every position, in Hugging Face's "rotate_half" layout.

    Dimension j is paired with dimension j + head_dim/2, so both halves of a row are equal.
    """

    def __init__(
        self, head_dim: int, theta: float, max_positions: int, device: torch.device | None = None
    ) -> None:
        self.head_dim = head_dim
        self.max_positions = max_positions
        inv_freq = rope_inv_freq(head_dim, theta).to(device)
        positions = torch.arange(max_positions, dtype=torch.float32, device=device)
        freqs = torch.outer(
            positions, inv_freq
        )  # [max_positions, head_dim / 2]: angle = pos * speed
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_positions, head_dim]
        self.cos = emb.cos()
        self.sin = emb.sin()

    def lookup(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: int64 [num_tokens] -> (cos, sin), each float32 [num_tokens, head_dim]."""
        if positions.max().item() >= self.max_positions:
            raise ValueError("position beyond the RoPE cache; raise max_positions")
        return self.cos[positions], self.sin[positions]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[..., d] -> [-x2, x1], where x1 and x2 are the first and second halves of the last dim."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries [T, Hq, d] and keys [T, Hkv, d] by each token's angles (cos/sin: [T, d])."""
    cos, sin = cos[:, None, :], sin[:, None, :]  # [T, 1, d]: the same angle for every head
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot
