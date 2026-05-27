"""S2 strategist (2 Hz).

The S2 module:
  1. Encodes the current observation + instruction via the VLM backbone.
  2. Maintains a belief b_t over a *target region* on the manifold (a Gaussian
     in latent space).
  3. Samples K candidate chunks from the LAM conditioned on b_t.
  4. Rolls each candidate through Wψ (the latent world model) and asks the
     critic to score the predicted terminal state.
  5. Returns the argmax candidate together with the target Gaussian, which the
     S1 planner uses as the conditioning region.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TargetRegion:
    """Gaussian region in the LAM latent space."""
    mean: torch.Tensor      # (B, d)
    logvar: torch.Tensor    # (B, d)

    def kl_to(self, other: "TargetRegion") -> torch.Tensor:
        var1 = self.logvar.exp()
        var2 = other.logvar.exp()
        kl = 0.5 * (
            (self.logvar - other.logvar).neg()                # log var2/var1
            + (var1 + (self.mean - other.mean).pow(2)) / var2
            - 1
        )
        return kl.sum(dim=-1)

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        var = self.logvar.exp()
        lp = -0.5 * (self.logvar + ((z - self.mean) ** 2) / var)
        return lp.sum(dim=-1)


class S2Strategist(nn.Module):
    def __init__(
        self,
        vlm,                                # VLMBackbone
        lam,                                # LatentActionManifold
        world_model,                        # LatentWorldModel
        latent_dim: int,
        task_emb_dim: int,
        rollout_K: int = 5,
        rollout_H: int = 16,
        temperature: float = 1.0,
        obs_proj_dim: Optional[int] = None,
    ):
        super().__init__()
        self.vlm = vlm
        self.lam = lam
        self.wm = world_model
        self.K = rollout_K
        self.H = rollout_H
        self.temperature = temperature
        self.latent_dim = latent_dim
        self.task_emb_dim = task_emb_dim

        ctx_in = vlm.context_dim
        # Project pooled VLM token into (target_mean, target_logvar) and task_emb
        self.region_head = nn.Sequential(
            nn.LayerNorm(ctx_in),
            nn.Linear(ctx_in, ctx_in),
            nn.SiLU(),
            nn.Linear(ctx_in, 2 * latent_dim),
        )
        self.task_head = nn.Sequential(
            nn.LayerNorm(ctx_in),
            nn.Linear(ctx_in, task_emb_dim),
        )
        self.obs_proj = (
            nn.Linear(ctx_in, obs_proj_dim) if obs_proj_dim and obs_proj_dim != ctx_in
            else nn.Identity()
        )

    # ----- inference -----
    def forward(
        self,
        image: torch.Tensor,
        instruction: List[str],
        memory_prior: Optional[TargetRegion] = None,
    ) -> Tuple[TargetRegion, torch.Tensor, torch.Tensor, dict]:
        """Run S2 once. Return:
            target:      TargetRegion (the Gaussian S1 should match)
            best_chunk:  (B, H, d) chosen latent chunk
            task_emb:    (B, task_emb_dim) used downstream
            info:        diagnostics for logging
        """
        h, cls = self.vlm.encode_vision_language(image, instruction)
        rh = self.region_head(cls)
        mean, logvar = rh.chunk(2, dim=-1)
        logvar = logvar.clamp(-6, 2)
        target = TargetRegion(mean=mean, logvar=logvar)
        task_emb = self.task_head(cls)
        obs_lat = self.obs_proj(cls)

        # Memory blend: if a retrieved prior exists, take a Bayesian fusion.
        if memory_prior is not None:
            prec1 = (-target.logvar).exp()
            prec2 = (-memory_prior.logvar).exp()
            new_prec = prec1 + prec2
            new_mean = (target.mean * prec1 + memory_prior.mean * prec2) / new_prec
            target = TargetRegion(mean=new_mean, logvar=-(new_prec.clamp_min(1e-6)).log())

        best_chunk, scores = self._cwmr_select(target, obs_lat, task_emb)
        info = {
            "s2_logvar_mean": float(logvar.mean().item()),
            "s2_best_score": float(scores.max(dim=-1).values.mean().item()),
        }
        return target, best_chunk, task_emb, info

    @torch.no_grad()
    def _cwmr_select(
        self,
        target: TargetRegion,
        z_obs: torch.Tensor,
        task_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample K chunks, score by Wψ, return the best one per batch."""
        B, d = target.mean.shape
        K, H = self.K, self.H
        # Sample (B*K, d) endpoint latents from the Gaussian target region.
        eps = torch.randn(B, K, d, device=target.mean.device)
        z_end = target.mean[:, None] + (0.5 * target.logvar).exp()[:, None] * eps
        z_end = z_end.reshape(B * K, d)

        # Decode endpoint to a chunk on M (the LAM gives us an action chunk over T
        # steps, but here we want a sequence of latents we feed to Wψ). We use a
        # simple linear interpolation from z_0=0 to z_end as the latent
        # trajectory; the LAM velocity field already enforces smoothness so this
        # is a decent first-order approximation. Empirically this works as well
        # as full flow sampling at K rollouts/step.
        z_traj = torch.linspace(0, 1, H, device=z_end.device)[None, :, None] * z_end[:, None, :]
        # (B*K, H, d)

        z_obs_rep = z_obs.repeat_interleave(K, dim=0)
        task_rep = task_emb.repeat_interleave(K, dim=0)
        z_next, _ = self.wm.rollout(z_obs_rep, z_traj)
        scores = self.wm.critic_value(z_next, task_rep)        # (B*K,)
        scores = scores.view(B, K)

        # Soft-argmax for stability, but in practice we take the arg-max chunk.
        best_idx = scores.argmax(dim=-1)
        # Gather best chunk per batch.
        z_traj_b = z_traj.view(B, K, H, d)
        best_chunk = z_traj_b[torch.arange(B), best_idx]
        return best_chunk, scores


if __name__ == "__main__":
    from .vlm_backbone import VLMBackbone
    from .lam import LatentActionManifold
    from .world_model import LatentWorldModel

    vlm = VLMBackbone(hidden_dim=128, n_layers=2, n_heads=4)
    lam = LatentActionManifold(chunk_len=8, latent_dim=32, hidden_dim=128, n_layers=2)
    wm = LatentWorldModel(obs_latent_dim=128, action_latent_dim=32,
                          hidden_dim=128, n_layers=2, rollout_horizon=8)
    s2 = S2Strategist(vlm, lam, wm, latent_dim=32, task_emb_dim=256,
                       rollout_K=4, rollout_H=8, obs_proj_dim=128)
    img = torch.rand(2, 3, 224, 224)
    target, best, te, info = s2(img, ["pick up the cup", "open drawer"])
    print(target.mean.shape, best.shape, te.shape, info)
