"""Loss functions used across the three training stages.

Stage 1 (pretrain LAM + Wψ):
  - flow matching                   (provided by lam.flow_matching_loss)
  - SE(3) equivariance              (provided by lam.equivariance_loss)
  - cross-embodiment contrast       (defined below)
  - world-model prediction          (provided by wm.prediction_loss)
  - world-model critic              (provided by wm.critic_loss)

Stage 2 (imitation):
  - per-step action NLL on native action chunks
  - CoT-alignment: subgoal embedding should be close to the LAM endpoint
  - critic auxiliary loss

Stage 3 (RL): standard PPO with the CWMR advantage modification — see
training/stage3.py.
"""
from __future__ import annotations
from typing import Tuple, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Cross-embodiment contrast
# ---------------------------------------------------------------------------
def cross_embodiment_contrast(
    z: torch.Tensor,
    embodiment_ids: torch.Tensor,
    task_strs: List[str],
    tau: float = 0.1,
) -> Tuple[torch.Tensor, dict]:
    """InfoNCE-style contrast across embodiments.

    Two trajectories with the same task language but different embodiment ids
    should map to close latents. Two trajectories with different tasks (even
    same embodiment) should be far.

    Args:
        z: (B, d) manifold latents (one per chunk).
        embodiment_ids: (B,) integers.
        task_strs: list of B strings — used to build the positive mask.
        tau: temperature.
    """
    B = z.size(0)
    device = z.device
    z = F.normalize(z, dim=-1)
    sim = z @ z.t() / tau                                    # (B, B)
    # positive iff different embodiment but identical task string.
    task_eq = torch.zeros(B, B, dtype=torch.bool, device=device)
    for i in range(B):
        for j in range(B):
            if i == j:
                continue
            if task_strs[i] == task_strs[j] and embodiment_ids[i] != embodiment_ids[j]:
                task_eq[i, j] = True

    n_pos = task_eq.sum().item()
    if n_pos == 0:
        return torch.zeros((), device=device), {"contrast_pairs": 0}

    # Symmetric NCE loss.
    # log_softmax over the rows, masking out self.
    self_mask = torch.eye(B, dtype=torch.bool, device=device)
    sim = sim.masked_fill(self_mask, -1e9)
    log_p = F.log_softmax(sim, dim=-1)
    loss = -(log_p * task_eq.float()).sum() / max(1, task_eq.sum())
    return loss, {"contrast_loss": float(loss.detach().item()), "contrast_pairs": int(n_pos)}


# ---------------------------------------------------------------------------
# Stage 1 aggregator
# ---------------------------------------------------------------------------
def aggregate_stage1_loss(
    losses: Dict[str, torch.Tensor],
    weights: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = sum(weights.get(k, 1.0) * v for k, v in losses.items())
    return total, {f"loss/{k}": float(v.detach().item()) for k, v in losses.items()}


# ---------------------------------------------------------------------------
# Stage 2 imitation loss
# ---------------------------------------------------------------------------
def imitation_loss(
    pred_actions_common: torch.Tensor,                       # (B, T, 10)
    target_actions_common: torch.Tensor,                     # (B, T, 10)
    mask: torch.Tensor,                                      # (B, T)
) -> Tuple[torch.Tensor, dict]:
    """L1 between predicted and target common-form actions (Huber-like).

    L1 is the empirical winner for action regression — used by OpenVLA-OFT and
    π0. We mask out padding steps.
    """
    diff = (pred_actions_common - target_actions_common).abs()
    mask = mask.unsqueeze(-1).float()
    loss = (diff * mask).sum() / mask.sum().clamp_min(1) / diff.size(-1)
    return loss, {"imitation_l1": float(loss.detach().item())}


def cot_alignment_loss(
    target_mean: torch.Tensor,                               # (B, d) S2 region mean
    target_z: torch.Tensor,                                  # (B, d) LAM-encoded ground truth chunk
) -> Tuple[torch.Tensor, dict]:
    """Encourage the S2 TargetRegion mean to be close to the LAM encoding of
    the ground-truth action chunk. This is the chain-of-thought ↔ action link.
    """
    loss = F.mse_loss(target_mean, target_z.detach())
    return loss, {"cot_alignment": float(loss.detach().item())}
