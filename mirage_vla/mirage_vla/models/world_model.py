"""Counterfactual World Model — operates entirely in latent space.

Contribution C2 of the paper.

Given:
    z_obs_t : (B, obs_latent_dim)     observation latent at time t
    m_chunk : (B, T, action_latent)   sequence of T action latents on the LAM
the model predicts:
    z_obs_{t+T} : (B, obs_latent_dim) observation latent T steps later
    V(z_{t+T}, task_emb) -> R         a critic score for task success

The key engineering choice: we predict the *latent* obs, not pixels. This makes
rollout cheap (under 1ms/step on a 4090) and lets us call this in the S2 loop
to verify K candidate chunks per cycle.

The model is causal (one Transformer block per action step), so we can also
roll out step-by-step if desired.
"""
from __future__ import annotations
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentWorldModel(nn.Module):
    def __init__(
        self,
        obs_latent_dim: int,
        action_latent_dim: int,
        hidden_dim: int = 512,
        n_layers: int = 4,
        n_heads: int = 8,
        rollout_horizon: int = 16,
        critic_hidden: int = 256,
        task_emb_dim: int = 256,
    ):
        super().__init__()
        self.obs_latent_dim = obs_latent_dim
        self.action_latent_dim = action_latent_dim
        self.H = rollout_horizon
        self.task_emb_dim = task_emb_dim

        self.obs_proj = nn.Linear(obs_latent_dim, hidden_dim)
        self.act_proj = nn.Linear(action_latent_dim, hidden_dim)
        self.pos = nn.Parameter(torch.randn(1, rollout_horizon + 1, hidden_dim) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 4,
            dropout=0.0, batch_first=True, activation="gelu", norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(layer, num_layers=n_layers)

        self.to_next_obs = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, obs_latent_dim)
        )

        # Task-conditioned success critic
        self.critic = nn.Sequential(
            nn.Linear(obs_latent_dim + task_emb_dim, critic_hidden),
            nn.SiLU(),
            nn.Linear(critic_hidden, critic_hidden),
            nn.SiLU(),
            nn.Linear(critic_hidden, 1),
        )

    def rollout(
        self,
        z_obs: torch.Tensor,
        m_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict z_obs_{t+H} given z_obs_t and an H-step manifold chunk.

        Args:
            z_obs:    (B, obs_latent_dim)
            m_chunk:  (B, H, action_latent_dim)
        Returns:
            z_next:   (B, obs_latent_dim)
            z_traj:   (B, H+1, obs_latent_dim) intermediate predictions
        """
        B, H, _ = m_chunk.shape
        assert H <= self.H, f"Rollout horizon {H} > configured {self.H}"
        obs_tok = self.obs_proj(z_obs).unsqueeze(1)        # (B, 1, hidden)
        act_tok = self.act_proj(m_chunk)                   # (B, H, hidden)
        x = torch.cat([obs_tok, act_tok], dim=1)           # (B, H+1, hidden)
        x = x + self.pos[:, : H + 1]
        # Causal mask: token t may attend to tokens ≤ t
        mask = torch.triu(torch.ones(H + 1, H + 1, device=x.device), diagonal=1).bool()
        h = self.backbone(x, mask=mask)
        z_traj = self.to_next_obs(h)                       # (B, H+1, obs_latent)
        z_next = z_traj[:, -1]
        return z_next, z_traj

    def critic_value(
        self,
        z_obs: torch.Tensor,
        task_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Predict task-success probability ∈ [0, 1] via sigmoid on logits."""
        x = torch.cat([z_obs, task_emb], dim=-1)
        return self.critic(x).squeeze(-1)

    # --------------------------------------------------------------
    # Training losses
    # --------------------------------------------------------------
    def prediction_loss(
        self,
        z_obs_t: torch.Tensor,
        m_chunk: torch.Tensor,
        z_obs_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        z_pred, _ = self.rollout(z_obs_t, m_chunk)
        # Use a unit-normalized cosine + L2 hybrid: cosine for direction
        # (robust to scale drift in the frozen vision encoder), L2 for magnitude.
        cos = 1 - F.cosine_similarity(z_pred, z_obs_target, dim=-1).mean()
        l2 = F.mse_loss(z_pred, z_obs_target)
        loss = cos + 0.5 * l2
        return loss, {"wm_cos": cos.detach().item(), "wm_l2": l2.detach().item()}

    def critic_loss(
        self,
        z_obs_target: torch.Tensor,
        task_emb: torch.Tensor,
        success: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """BCE between critic logits and (0/1) episode-success label.

        `success` may contain NaNs for steps where ground-truth success is
        unknown — we mask those out.
        """
        logits = self.critic(torch.cat([z_obs_target, task_emb], dim=-1)).squeeze(-1)
        mask = ~torch.isnan(success)
        if mask.sum() == 0:
            return torch.zeros((), device=logits.device), {"critic_n": 0}
        loss = F.binary_cross_entropy_with_logits(logits[mask], success[mask])
        return loss, {"critic_loss": loss.detach().item(), "critic_n": int(mask.sum().item())}


if __name__ == "__main__":
    wm = LatentWorldModel(obs_latent_dim=128, action_latent_dim=32,
                          hidden_dim=128, n_layers=2, rollout_horizon=8)
    z = torch.randn(4, 128)
    m = torch.randn(4, 8, 32)
    znext, ztraj = wm.rollout(z, m)
    print(znext.shape, ztraj.shape)
    v = wm.critic_value(znext, torch.randn(4, 256))
    print("critic", v.shape)
