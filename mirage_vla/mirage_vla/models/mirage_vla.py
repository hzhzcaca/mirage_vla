"""Top-level MIRAGE-VLA module.

Composes:
  - VLM backbone
  - Latent Action Manifold (LAM)
  - Latent World Model (Wψ)
  - Per-embodiment decoder bank
  - S0/S1/S2 systems
  - Manifold-indexed memory

This module exposes a simple `step(observation, instruction)` entry point used
by the inference loop, and intermediate methods used by the training stages.
"""
from __future__ import annotations
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig

from .vlm_backbone import VLMBackbone
from .lam import LatentActionManifold
from .world_model import LatentWorldModel
from .decoders import EmbodimentDecoderBank
from .s0_reactor import ResidualReactor
from .s1_planner import S1Planner
from .s2_strategist import S2Strategist, TargetRegion
from .memory import ManifoldMemory


class MirageVLA(nn.Module):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

        # ---- VLM (Stage 2 onward; Stage 1 keeps it cold) ----
        vlm_cfg = cfg.get("vlm", None)
        if vlm_cfg is not None:
            from .paligemma_backbone import build_vlm_backbone
            self.vlm = build_vlm_backbone(cfg)
        else:
            # Stage-1 only — small dummy VLM so the LAM context conditioning works.
            self.vlm = VLMBackbone(hidden_dim=256, n_layers=2, n_heads=4)

        ctx_dim = self.vlm.context_dim

        # ---- LAM ----
        lam_cfg = cfg.lam
        self.lam = LatentActionManifold(
            chunk_len=lam_cfg.chunk_len,
            action_dim_common=10,
            latent_dim=lam_cfg.latent_dim,
            hidden_dim=lam_cfg.hidden_dim,
            n_layers=lam_cfg.n_layers,
            n_heads=lam_cfg.n_heads,
            ctx_dim=ctx_dim,
            flow_n_steps=lam_cfg.flow_n_steps,
            dropout=lam_cfg.dropout,
        )

        # ---- World Model ----
        wm_cfg = cfg.world_model
        self.world_model = LatentWorldModel(
            obs_latent_dim=ctx_dim,
            action_latent_dim=lam_cfg.latent_dim,
            hidden_dim=wm_cfg.hidden_dim,
            n_layers=wm_cfg.n_layers,
            rollout_horizon=wm_cfg.rollout_horizon,
            critic_hidden=wm_cfg.critic_hidden,
        )

        # ---- Embodiment decoders ----
        self.embodiment_bank = EmbodimentDecoderBank(
            embodiments=list(cfg.decoders.embodiments), common_dim=10
        )

        # ---- Tri-system ----
        s2_cfg = cfg.get("s2", None)
        if s2_cfg is not None:
            self.s2 = S2Strategist(
                vlm=self.vlm, lam=self.lam, world_model=self.world_model,
                latent_dim=lam_cfg.latent_dim,
                task_emb_dim=s2_cfg.target_region_dim,
                rollout_K=s2_cfg.rollout_K, rollout_H=s2_cfg.rollout_H,
                temperature=s2_cfg.temperature,
            )
        else:
            self.s2 = None

        s1_cfg = cfg.get("s1", None)
        if s1_cfg is not None:
            self.s1 = S1Planner(
                self.lam, guidance_scale=s1_cfg.guidance_scale,
                noise_floor=s1_cfg.noise_floor,
            )
        else:
            self.s1 = None

        s0_cfg = cfg.get("s0", None)
        # S0 is built per-embodiment at inference time since action_dim varies.
        self.s0_template_cfg = s0_cfg

        # ---- Memory ----
        self.memory = ManifoldMemory(manifold_dim=lam_cfg.latent_dim)

    # -----------------------------------------------------------
    # Public API used by inference loop
    # -----------------------------------------------------------
    @torch.no_grad()
    def plan(
        self,
        image: torch.Tensor,
        instruction: List[str],
        use_memory: bool = True,
    ) -> dict:
        """Run S2 → S1 → embodiment decoder to produce a chunk of native actions.

        Returns dict with:
            target (TargetRegion), best_chunk (B,H,d), kl_disagreement (B,)
            latent_traj (B,H,d), task_emb (B,task_dim), info (dict)
        """
        assert self.s2 is not None and self.s1 is not None, "Build with stage2 config"
        # Memory retrieval — query with current S2 mean as a quick proxy.
        memory_prior: Optional[TargetRegion] = None
        if use_memory and len(self.memory) > 0:
            # Need a coarse query; run S2 once without prior to get one.
            target0, _, _, _ = self.s2(image, instruction, memory_prior=None)
            mp = self.memory.aggregate_prior(target0.mean, k=3)
            if mp is not None:
                memory_prior = TargetRegion(mean=mp[0], logvar=mp[1])

        target, best_chunk, task_emb, info_s2 = self.s2(
            image, instruction, memory_prior=memory_prior
        )
        latent_traj = self.s1.latent_trajectory(target, H=best_chunk.size(1))
        s1_samples, kl, info_s1 = self.s1.propose(target, n_samples=4)
        info = {**info_s2, **info_s1}
        return {
            "target": target,
            "best_chunk": best_chunk,
            "kl_disagreement": kl,
            "latent_traj": latent_traj,
            "task_emb": task_emb,
            "info": info,
        }

    def decode_chunk(
        self,
        latent_traj: torch.Tensor,
        embodiment_ids: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Map (B, H, d) latents -> per-row native action chunks of varying dim.

        Internally calls the LAM decoder to get (B, H, 10), then the embodiment
        bank to project to native dims.
        """
        B, H, _ = latent_traj.shape
        # LAM decoder operates on chunk-level: pass each timestep latent through
        # it independently is wrong (it expects to decode an entire chunk from
        # one z). Here we reshape and treat each step's latent as a one-step
        # chunk. In Stage 2 we instead train LAM with chunk_len=1 sub-mode.
        # For simplicity we decode the *endpoint* latent into a chunk_len-step
        # action chunk and slice the first H steps.
        endpoint = latent_traj[:, -1]                       # (B, d)
        a_common = self.lam.decode(endpoint)                # (B, T_LAM, 10)
        a_common = a_common[:, :H]                          # truncate/extend
        decoded = self.embodiment_bank.decode_batch(a_common, embodiment_ids)
        return decoded


if __name__ == "__main__":
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({
        "lam": {"chunk_len": 8, "latent_dim": 32, "hidden_dim": 128, "n_layers": 2,
                "n_heads": 4, "flow_n_steps": 5, "dropout": 0.0},
        "world_model": {"hidden_dim": 128, "n_layers": 2, "rollout_horizon": 8,
                         "critic_hidden": 64, "obs_latent_dim": 256, "action_latent_dim": 32},
        "decoders": {"embodiments": [
            {"name": "franka_7dof", "action_dim": 7},
            {"name": "aloha_14dof", "action_dim": 14},
        ]},
        "vlm": {"hidden_dim": 128, "n_layers": 2, "n_heads": 4, "frozen_layers": 0},
        "s2": {"rollout_K": 3, "rollout_H": 8, "target_region_dim": 64, "temperature": 1.0},
        "s1": {"guidance_scale": 2.0, "noise_floor": 0.05},
        "s0": {"residual_scale": 0.1, "hidden_dim": 128},
    })
    m = MirageVLA(cfg)
    img = torch.rand(2, 3, 224, 224)
    out = m.plan(img, ["pick up the cup", "open the drawer"])
    print({k: (v.shape if isinstance(v, torch.Tensor) else type(v).__name__) for k, v in out.items()})
