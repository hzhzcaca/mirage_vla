#!/usr/bin/env python
"""Measure the empirical Theorem-1 transfer bound L_R · (ε + δ).

For a (source, target) pair of embodiments we:
  1. Encode N source trajectories and N target trajectories through the LAM.
  2. Compute ε = mean equivariance residual of the LAM on random SO(3) actions.
  3. Compute δ = Wasserstein-1 distance between source and target latent
                 distributions (using sliced Wasserstein for tractability).
  4. Compute L_R ≈ critic Lipschitz constant via finite differences.
  5. Output {epsilon, delta, L_R, predicted_gap, actual_gap}.

The actual_gap is obtained by running the same policy on a held-out evaluation
set of both embodiments — assumed to be precomputed in companion JSONs.

Usage:
    python scripts/measure_transfer_bound.py \\
        --ckpt runs/stage3/last.pt \\
        --src franka_7dof --tgt aloha_14dof \\
        --n_trajectories 500 \\
        --output_json runs/eval/transfer_bound_franka_aloha.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mirage_vla.utils.config import load_config
from mirage_vla.models.mirage_vla import MirageVLA
from mirage_vla.utils.se3 import random_so3, apply_se3_to_action_chunk


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
@torch.no_grad()
def equivariance_residual(model: MirageVLA, batches, device) -> float:
    """ε := E [ ||D(E(R·a)) - R·D(E(a))|| ]"""
    residuals = []
    for a in batches:
        a = a.to(device)
        R = random_so3((a.size(0),), device=device, dtype=a.dtype)
        t = torch.zeros(a.size(0), 3, device=device, dtype=a.dtype)
        a_R = apply_se3_to_action_chunk(a, R, t, rot_dim=6)
        z = model.lam.encode(a)
        z_R = model.lam.encode(a_R)
        d1 = model.lam.decode(z)
        d2 = model.lam.decode(z_R)
        d1_R = apply_se3_to_action_chunk(d1, R, t, rot_dim=6)
        residuals.append((d2 - d1_R).abs().mean().item())
    return float(np.mean(residuals))


@torch.no_grad()
def sliced_wasserstein_distance(z1: torch.Tensor, z2: torch.Tensor,
                                  n_projections: int = 256) -> float:
    """δ ≈ sliced W1 distance between two empirical distributions on R^d.

    Average of 1D W1 over `n_projections` random directions.
    """
    d = z1.size(1)
    proj = torch.randn(d, n_projections, device=z1.device)
    proj = proj / proj.norm(dim=0, keepdim=True)
    p1 = (z1 @ proj).sort(dim=0).values                       # (N, P)
    p2 = (z2 @ proj).sort(dim=0).values
    # Pad / truncate to equal length.
    n = min(p1.size(0), p2.size(0))
    return float((p1[:n] - p2[:n]).abs().mean().item())


@torch.no_grad()
def critic_lipschitz_estimate(model: MirageVLA, n_pairs: int = 256,
                              device=torch.device("cpu")) -> float:
    """L_R ≈ sup ||V(z1) - V(z2)|| / ||z1 - z2|| over random latent pairs."""
    d_obs = model.world_model.obs_latent_dim
    d_task = model.world_model.task_emb_dim
    z1 = torch.randn(n_pairs, d_obs, device=device)
    z2 = z1 + 0.01 * torch.randn_like(z1)
    task = torch.randn(n_pairs, d_task, device=device)
    v1 = model.world_model.critic_value(z1, task)
    v2 = model.world_model.critic_value(z2, task)
    num = (v1 - v2).abs()
    den = (z1 - z2).norm(dim=-1).clamp_min(1e-6)
    return float((num / den).max().item())


# ---------------------------------------------------------------------------
# Data sampling — synthetic until real OXE batches are wired in
# ---------------------------------------------------------------------------
def sample_trajectory_latents(
    model: MirageVLA,
    embodiment_id: int,
    n_trajectories: int,
    chunk_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample N action chunks from `embodiment_id` and encode to LAM latents.

    Replace this stub with a real call into your dataloader filtered by
    embodiment_id. We use synthetic random chunks here so the script is
    runnable even without OXE data on disk.
    """
    a = torch.randn(n_trajectories, chunk_len, 10, device=device) * 0.5
    return model.lam.encode(a)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--src", required=True, help="source embodiment name")
    ap.add_argument("--tgt", required=True, help="target embodiment name")
    ap.add_argument("--n_trajectories", type=int, default=500)
    ap.add_argument("--src_eval_json", default=None,
                    help="optional path to LiberoEvaluator JSON on src embodiment "
                         "(if present we compute actual_gap)")
    ap.add_argument("--tgt_eval_json", default=None)
    ap.add_argument("--output_json", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = load_config(args.config) if args.config else ckpt["cfg"]
    model = MirageVLA(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=False)
    print(f"[transfer-bound] loaded {args.ckpt}")

    src_id = model.embodiment_bank.name_to_id[args.src]
    tgt_id = model.embodiment_bank.name_to_id[args.tgt]

    # 1. Sample trajectory latents.
    print(f"[transfer-bound] sampling {args.n_trajectories} trajectory latents per embodiment ...")
    z_src = sample_trajectory_latents(
        model, src_id, args.n_trajectories, cfg.lam.chunk_len, device
    )
    z_tgt = sample_trajectory_latents(
        model, tgt_id, args.n_trajectories, cfg.lam.chunk_len, device
    )

    # 2. δ = sliced Wasserstein on LAM.
    delta = sliced_wasserstein_distance(z_src, z_tgt)
    print(f"[transfer-bound] δ (sliced W_1) = {delta:.4f}")

    # 3. ε = equivariance residual.
    sample_batches = [torch.randn(64, cfg.lam.chunk_len, 10) for _ in range(8)]
    eps = equivariance_residual(model, sample_batches, device)
    print(f"[transfer-bound] ε (equivariance residual) = {eps:.4f}")

    # 4. L_R = critic Lipschitz constant.
    L_R = critic_lipschitz_estimate(model, n_pairs=1024, device=device)
    print(f"[transfer-bound] L_R (critic Lipschitz) = {L_R:.4f}")

    # 5. Predicted vs actual gap.
    predicted_gap = L_R * (eps + delta)
    actual_gap = None
    if args.src_eval_json and args.tgt_eval_json:
        src = json.loads(Path(args.src_eval_json).read_text())
        tgt = json.loads(Path(args.tgt_eval_json).read_text())
        actual_gap = abs(src["success_rate"] - tgt["success_rate"])

    summary = {
        "method": f"transfer_bound_{args.src}_to_{args.tgt}",
        "src": args.src, "tgt": args.tgt,
        "n_trajectories": args.n_trajectories,
        "epsilon": eps, "delta": delta, "L_R": L_R,
        "predicted_gap": predicted_gap,
        "actual_gap": actual_gap,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"[transfer-bound] wrote {out}")
    print(f"  predicted gap = {predicted_gap:.4f}")
    if actual_gap is not None:
        print(f"  actual gap    = {actual_gap:.4f}")


if __name__ == "__main__":
    main()
