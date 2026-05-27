"""S0 reactor (200 Hz).

A small CNN+MLP policy that takes the current observation and the *nominal*
S1 action (i.e. the next-step action decoded from the manifold chunk) and
outputs a small residual ΔAction. This is the "fast hands" of the system.

Crucially, S0 does NOT alter the LAM latent — it operates downstream of the
embodiment decoder so the manifold-level smoothness guarantees are preserved.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualReactor(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        obs_feat_dim: int = 128,
        action_dim: int = 7,
        hidden_dim: int = 256,
        residual_scale: float = 0.1,
    ):
        super().__init__()
        self.residual_scale = residual_scale
        # Small image encoder — efficient by design.
        self.vis = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(64, 128, 5, stride=2, padding=2), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, obs_feat_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(obs_feat_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, image: torch.Tensor, nominal_action: torch.Tensor) -> torch.Tensor:
        """image: (B, 3, H, W), nominal_action: (B, A) -> corrected (B, A)."""
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        feat = self.vis(image)
        delta = self.head(torch.cat([feat, nominal_action], dim=-1))
        delta = torch.tanh(delta) * self.residual_scale
        return nominal_action + delta


if __name__ == "__main__":
    s0 = ResidualReactor(action_dim=7)
    img = torch.rand(4, 3, 224, 224)
    a = torch.randn(4, 7)
    out = s0(img, a)
    print("S0 out:", out.shape)
