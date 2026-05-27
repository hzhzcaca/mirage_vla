"""Latent Action Manifold (LAM).

Contribution C1 of the paper. Given an *action chunk* a ∈ R^{T×A} that has been
lifted into a common 10-dim 6D-rotation representation by the per-embodiment
encoder, the LAM maps it to a fixed-dim latent z ∈ R^d on a learned manifold M.

The manifold is trained by **flow matching** (Lipman et al., 2023):
    z_t = (1 - t) * z_0 + t * z_1
    target velocity: v* = z_1 - z_0
    loss: || v_θ(z_t, t, context) - v* ||^2

Additionally, we enforce **SE(3) equivariance** as a soft regularizer so the
learned manifold is embodiment-invariant in the geometric sense:
    For any g = (R, τ) ∈ SE(3),
        z(g · a)  ≈  g̃ · z(a)
    where g̃ is the induced action of SE(3) on the latent. Since we don't have
    a closed-form action on z, we enforce the weaker condition that decoding
    z(g · a) is close to g · decode(z(a)).
"""
from __future__ import annotations
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# Sinusoidal time embedding for the flow-matching velocity field
# ---------------------------------------------------------------------------
class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) float in [0, 1]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000) * torch.arange(half, device=t.device) / max(1, half - 1)
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


# ---------------------------------------------------------------------------
# Action chunk encoder/decoder (operating on common 10-dim per-step)
# ---------------------------------------------------------------------------
class ActionChunkEncoder(nn.Module):
    """Map (B, T, A_common=10) -> (B, latent_dim) via a small transformer."""

    def __init__(self, chunk_len: int, action_dim_common: int = 10,
                 latent_dim: int = 64, hidden_dim: int = 512,
                 n_layers: int = 4, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.chunk_len = chunk_len
        self.input_proj = nn.Linear(action_dim_common, hidden_dim)
        self.pos = nn.Parameter(torch.randn(1, chunk_len, hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cls = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.to_latent = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, action_chunk_common: torch.Tensor) -> torch.Tensor:
        B, T, A = action_chunk_common.shape
        x = self.input_proj(action_chunk_common) + self.pos[:, :T]
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        h = self.transformer(x)
        return self.to_latent(h[:, 0])                    # (B, latent_dim)


class ActionChunkDecoder(nn.Module):
    """Map (B, latent_dim) -> (B, T, A_common=10). Same backbone in reverse."""

    def __init__(self, chunk_len: int, action_dim_common: int = 10,
                 latent_dim: int = 64, hidden_dim: int = 512,
                 n_layers: int = 4, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.chunk_len = chunk_len
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.pos = nn.Parameter(torch.randn(1, chunk_len, hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(hidden_dim, action_dim_common)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        T = self.chunk_len
        seed = self.from_latent(z).unsqueeze(1).expand(-1, T, -1)
        x = seed + self.pos
        h = self.transformer(x)
        return self.head(h)


# ---------------------------------------------------------------------------
# Velocity field for flow matching
# ---------------------------------------------------------------------------
class VelocityField(nn.Module):
    """vθ(z_t, t, ctx) → ż. Conditioned on optional context vector (e.g. obs)."""

    def __init__(self, latent_dim: int, ctx_dim: int = 0, hidden_dim: int = 512,
                 n_layers: int = 4):
        super().__init__()
        self.latent_dim = latent_dim
        self.ctx_dim = ctx_dim
        in_dim = latent_dim + hidden_dim + (ctx_dim if ctx_dim > 0 else 0)
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbed(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        layers = []
        d = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden_dim), nn.SiLU()]
            d = hidden_dim
        layers += [nn.Linear(d, latent_dim)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor,
                ctx: Optional[torch.Tensor] = None) -> torch.Tensor:
        te = self.time_embed(t)
        h = [z_t, te]
        if ctx is not None and self.ctx_dim > 0:
            h.append(ctx)
        return self.mlp(torch.cat(h, dim=-1))


# ---------------------------------------------------------------------------
# Top-level Latent Action Manifold
# ---------------------------------------------------------------------------
class LatentActionManifold(nn.Module):
    """Encoder + Decoder + velocity field. The whole manifold lives here.

    The manifold has three operating modes:

    (a) ``encode(a)``           — used in pretraining: gives the target z_1.
    (b) ``decode(z)``           — used everywhere downstream.
    (c) ``sample(ctx)``         — Euler-integrate the velocity field from N(0,I)
                                  to obtain a z conditioned on context.
    (d) ``flow_matching_loss``  — training-time objective.

    Args:
        chunk_len: T
        action_dim_common: A_common (=10 by default: 3 trans + 6 rot + 1 gripper)
        latent_dim: d
        ctx_dim: dim of context fed to the velocity field. 0 for unconditional
                 (Stage-1) and >0 in Stage-2 when conditioning on observation.
    """

    def __init__(
        self,
        chunk_len: int = 16,
        action_dim_common: int = 10,
        latent_dim: int = 64,
        hidden_dim: int = 512,
        n_layers: int = 4,
        n_heads: int = 8,
        ctx_dim: int = 0,
        flow_n_steps: int = 10,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.flow_n_steps = flow_n_steps
        self.chunk_len = chunk_len
        self.action_dim_common = action_dim_common

        self.encoder = ActionChunkEncoder(
            chunk_len, action_dim_common, latent_dim, hidden_dim,
            n_layers, n_heads, dropout
        )
        self.decoder = ActionChunkDecoder(
            chunk_len, action_dim_common, latent_dim, hidden_dim,
            n_layers, n_heads, dropout
        )
        self.velocity = VelocityField(
            latent_dim=latent_dim, ctx_dim=ctx_dim,
            hidden_dim=hidden_dim, n_layers=n_layers
        )

    # ----- API -----
    def encode(self, a: torch.Tensor) -> torch.Tensor:
        return self.encoder(a)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    @torch.no_grad()
    def sample(self, n: int = 1, ctx: Optional[torch.Tensor] = None,
               n_steps: Optional[int] = None, device=None) -> torch.Tensor:
        """Euler integration of dz/dt = vθ(z, t, ctx) from t=0 to t=1."""
        n_steps = n_steps or self.flow_n_steps
        device = device or next(self.parameters()).device
        z = torch.randn(n, self.latent_dim, device=device)
        dt = 1.0 / n_steps
        for k in range(n_steps):
            t = torch.full((n,), k * dt, device=device)
            z = z + dt * self.velocity(z, t, ctx)
        return z

    def flow_matching_loss(
        self,
        a: torch.Tensor,
        ctx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """L = E[|| v(z_t, t, ctx) - (z_1 - z_0) ||^2]

        Args:
            a: (B, T, A_common)
            ctx: (B, ctx_dim) or None
        """
        B = a.size(0)
        device = a.device
        z1 = self.encode(a)                                # target endpoint
        z0 = torch.randn_like(z1)
        t = torch.rand(B, device=device)
        z_t = (1 - t)[:, None] * z0 + t[:, None] * z1
        v_target = z1 - z0
        v_pred = self.velocity(z_t, t, ctx)
        loss = F.mse_loss(v_pred, v_target)
        # Auxiliary reconstruction term so the decoder stays calibrated.
        a_rec = self.decode(z1)
        rec_loss = F.mse_loss(a_rec, a)
        info = {
            "fm_loss": loss.detach().item(),
            "rec_loss": rec_loss.detach().item(),
        }
        return loss + 0.1 * rec_loss, info

    # ----- Soft SE(3) equivariance regularizer -----
    def equivariance_loss(
        self,
        a: torch.Tensor,
        a_g: torch.Tensor,
        R: torch.Tensor,
        t_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Enforce decode(encode(g·a)) ≈ g · decode(encode(a)).

        Args:
            a:    (B, T, A_common) original chunk
            a_g:  (B, T, A_common) chunk after applying SE(3) g = (R, t_vec)
            R, t_vec: SE(3) used to produce a_g (kept for diagnostics)
        """
        from ..utils.se3 import apply_se3_to_action_chunk
        z = self.encode(a)
        z_g = self.encode(a_g)

        a_dec = self.decode(z)
        a_dec_g = apply_se3_to_action_chunk(a_dec, R, t_vec, rot_dim=6)
        a_g_dec = self.decode(z_g)
        loss = F.mse_loss(a_dec_g, a_g_dec)
        # Also encourage the latent itself to move predictably (proxy: small
        # change in non-translation-sensitive directions).
        latent_drift = (z - z_g).pow(2).mean()
        info = {
            "equiv_recon_loss": loss.detach().item(),
            "latent_drift": latent_drift.detach().item(),
        }
        return loss, info


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    lam = LatentActionManifold(chunk_len=8, action_dim_common=10, latent_dim=32,
                               hidden_dim=128, n_layers=2)
    a = torch.randn(4, 8, 10)
    loss, info = lam.flow_matching_loss(a)
    print("FM loss", loss.item(), info)
    z = lam.sample(n=4)
    a_rec = lam.decode(z)
    print("sample->decode", a_rec.shape)
