"""Mock VLM backbone with the API surface our S2 strategist needs.

In the paper we use PaliGemma-3B with LoRA on the language transformer. Here
we expose the same `encode_vision_language(image, text) -> (B, ctx_len, hidden)`
interface so the rest of the code is unaware of the swap.

For unit tests we ship a small randomly-initialized transformer that takes
ViT-style patch tokens and naive byte-level token embeddings.
"""
from __future__ import annotations
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Tiny tokenizer (byte-level), only used in the mock backbone
# ---------------------------------------------------------------------------
class ByteTokenizer:
    pad_id, bos_id, eos_id = 0, 1, 2
    vocab_size = 260

    def encode(self, s: str, max_len: int = 64) -> torch.Tensor:
        ids = [self.bos_id] + [b + 3 for b in s.encode("utf-8")[: max_len - 2]] + [self.eos_id]
        ids = ids + [self.pad_id] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def encode_batch(self, ss: List[str], max_len: int = 64) -> torch.Tensor:
        return torch.stack([self.encode(s, max_len) for s in ss])


# ---------------------------------------------------------------------------
# Patch embedding
# ---------------------------------------------------------------------------
class PatchEmbed(nn.Module):
    def __init__(self, image_size: int = 224, patch_size: int = 16, dim: int = 384):
        super().__init__()
        assert image_size % patch_size == 0
        self.n_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, dim) * 0.02)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: (B, 3, H, W) uint8 or float
        if img.dtype == torch.uint8:
            img = img.float() / 255.0
        h = self.proj(img).flatten(2).transpose(1, 2)      # (B, n, dim)
        return h + self.pos


# ---------------------------------------------------------------------------
# VLM backbone
# ---------------------------------------------------------------------------
class VLMBackbone(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 1024,
        n_layers: int = 12,
        n_heads: int = 16,
        image_size: int = 224,
        patch_size: int = 16,
        vocab_size: int = 260,
        max_text_len: int = 64,
        frozen_layers: int = 0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.tokenizer = ByteTokenizer()
        self.patch = PatchEmbed(image_size, patch_size, hidden_dim)
        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.text_pos = nn.Parameter(torch.randn(1, max_text_len, hidden_dim) * 0.02)
        self.modality_embed = nn.Parameter(torch.randn(2, hidden_dim) * 0.02)
        self.max_text_len = max_text_len

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 4,
            dropout=0.0, batch_first=True, activation="gelu", norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.frozen_layers = frozen_layers
        self._freeze()

    def _freeze(self):
        # Freeze the first `frozen_layers` transformer layers.
        if self.frozen_layers <= 0:
            return
        for i, blk in enumerate(self.transformer.layers):
            if i < self.frozen_layers:
                for p in blk.parameters():
                    p.requires_grad = False

    def encode_vision_language(
        self,
        image: torch.Tensor,
        text: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (joint_tokens, pooled_cls). joint_tokens: (B, n_v + n_t, hidden)."""
        v = self.patch(image) + self.modality_embed[0]
        ids = self.tokenizer.encode_batch(text, self.max_text_len).to(image.device)
        t = self.token_embed(ids) + self.text_pos[:, : ids.size(1)] + self.modality_embed[1]
        x = torch.cat([v, t], dim=1)
        h = self.transformer(x)
        cls = h.mean(dim=1)
        return h, cls

    @property
    def context_dim(self) -> int:
        return self.hidden_dim


# ---------------------------------------------------------------------------
# Lightweight LoRA wrapper (used when finetuning a real VLM)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        d_in, d_out = base.in_features, base.out_features
        self.A = nn.Parameter(torch.randn(d_in, rank) * (1.0 / rank ** 0.5))
        self.B = nn.Parameter(torch.zeros(rank, d_out))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.A @ self.B)


if __name__ == "__main__":
    vlm = VLMBackbone(hidden_dim=128, n_layers=2, n_heads=4)
    img = torch.rand(2, 3, 224, 224)
    h, cls = vlm.encode_vision_language(img, ["pick up the cup", "open the drawer"])
    print(h.shape, cls.shape)
