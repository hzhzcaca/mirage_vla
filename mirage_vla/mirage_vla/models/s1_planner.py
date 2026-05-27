"""S1 planner (20 Hz).

Wraps the LAM's velocity field with classifier-free guidance toward the
TargetRegion produced by S2. The output of this module is the H-step latent
chunk that the embodiment decoder will turn into native actions.

We expose `propose(...)` returning both samples and a disagreement score
against the S2 region; this score drives the replan trigger.
"""
from __future__ import annotations
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .s2_strategist import TargetRegion


class S1Planner(nn.Module):
    def __init__(
        self,
        lam,                                # LatentActionManifold
        guidance_scale: float = 2.0,
        noise_floor: float = 0.05,
        n_steps: Optional[int] = None,
    ):
        super().__init__()
        self.lam = lam
        self.guidance_scale = guidance_scale
        self.noise_floor = noise_floor
        self.n_steps = n_steps or lam.flow_n_steps

    @torch.no_grad()
    def propose(
        self,
        target: TargetRegion,
        ctx: Optional[torch.Tensor] = None,
        n_samples: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """Sample a chunk endpoint z_1 that is biased toward `target`.

        Implementation: Euler integration of the LAM velocity field, with an
        extra drift term pulling toward target.mean weighted by guidance_scale.
        The integration shape is identical to vanilla flow matching except that
        we add g · (target.mean - z_t) to the velocity.
        """
        B, d = target.mean.shape
        device = target.mean.device
        Z = torch.randn(B * n_samples, d, device=device)
        mean_rep = target.mean.repeat_interleave(n_samples, dim=0)
        if ctx is not None:
            ctx = ctx.repeat_interleave(n_samples, dim=0) if ctx.shape[0] != Z.shape[0] else ctx

        n_steps = self.n_steps
        dt = 1.0 / n_steps
        for k in range(n_steps):
            t = torch.full((Z.size(0),), k * dt, device=device)
            v = self.lam.velocity(Z, t, ctx)
            v = v + self.guidance_scale * (mean_rep - Z)
            Z = Z + dt * v
            if k < n_steps - 1:
                Z = Z + self.noise_floor * dt ** 0.5 * torch.randn_like(Z)

        Z = Z.view(B, n_samples, d)
        # Disagreement = KL between empirical S1 distribution (treated as
        # Gaussian with sample-mean / sample-cov) and the S2 target Gaussian.
        s1_mean = Z.mean(dim=1)
        s1_logvar = (Z.var(dim=1, unbiased=False) + 1e-4).log()
        s1_dist = TargetRegion(mean=s1_mean, logvar=s1_logvar)
        kl = s1_dist.kl_to(target)                           # (B,)

        info = {
            "s1_kl_to_s2": float(kl.mean().item()),
            "s1_sample_std_mean": float(Z.std(dim=1).mean().item()),
        }
        return Z, kl, info

    @torch.no_grad()
    def latent_trajectory(
        self,
        target: TargetRegion,
        ctx: Optional[torch.Tensor] = None,
        H: int = 16,
    ) -> torch.Tensor:
        """Return a length-H latent trajectory ending at a single sample from
        the guided flow. This is the latent sequence the WM and the embodiment
        decoder consume.
        """
        Z, _, _ = self.propose(target, ctx, n_samples=1)
        z_end = Z[:, 0]                                      # (B, d)
        # Linear ramp on M (LAM smoothness guarantees this is a valid path).
        traj = torch.linspace(0, 1, H, device=z_end.device)
        return traj[None, :, None] * z_end[:, None, :]       # (B, H, d)


if __name__ == "__main__":
    from .lam import LatentActionManifold
    lam = LatentActionManifold(chunk_len=8, latent_dim=32, hidden_dim=128, n_layers=2)
    s1 = S1Planner(lam, guidance_scale=2.0)
    target = TargetRegion(mean=torch.randn(2, 32), logvar=torch.zeros(2, 32))
    Z, kl, info = s1.propose(target, n_samples=3)
    print(Z.shape, kl, info)
    traj = s1.latent_trajectory(target, H=8)
    print("traj", traj.shape)
