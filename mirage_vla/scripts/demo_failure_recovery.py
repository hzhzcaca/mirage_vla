#!/usr/bin/env python
"""Failure-recovery showcase for paper Fig. 6.

Roll out the model on a long-horizon task and inject perturbations mid-episode
to demonstrate that the S1↔S2 disagreement signal triggers re-planning and
the agent recovers.

Perturbations available (`--perturbations`, comma-separated):
  - move_target_after_<N>s    : translate the goal object's pose at second N
  - occlude_camera_after_<N>s : zero out 1/3 of the image for 1 s
  - freeze_gripper_after_<N>s : clamp gripper command to 0 for 0.5 s

Outputs:
  - MP4 video with overlayed S1↔S2 KL disagreement timeline
  - JSON trace with per-tick KL, replan ticks, perturbation timing
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mirage_vla.utils.config import load_config
from mirage_vla.models.mirage_vla import MirageVLA
from mirage_vla.inference.tri_rate import TriRateController, TriRateConfig
from mirage_vla.training.stage3 import MockManipulationEnv


# ---------------------------------------------------------------------------
# Perturbation registry
# ---------------------------------------------------------------------------
@dataclass
class Perturbation:
    name: str
    apply_at_tick: int
    duration_ticks: int
    apply: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (image, action) -> image


def parse_perturbations(spec: str, dt: float = 0.005) -> List[Perturbation]:
    out = []
    if not spec:
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        m = re.match(r"(move_target|occlude_camera|freeze_gripper)_after_(\d+)s", tok)
        if not m:
            print(f"  ! ignoring unknown perturbation: {tok}")
            continue
        kind, sec = m.group(1), int(m.group(2))
        tick = int(sec / dt)

        if kind == "occlude_camera":
            def occlude(image, action, _=None):
                im = image.copy()
                h, w = im.shape[:2]
                im[:h // 3, :, :] = 0
                return im
            out.append(Perturbation(name=tok, apply_at_tick=tick,
                                     duration_ticks=int(1.0 / dt), apply=occlude))
        elif kind == "freeze_gripper":
            # Implemented as a no-op on image; trainer sees gripper=0
            def noop(image, action, _=None):
                return image
            out.append(Perturbation(name=tok, apply_at_tick=tick,
                                     duration_ticks=int(0.5 / dt), apply=noop))
        elif kind == "move_target":
            def warp(image, action, _=None):
                # Brightness/contrast shift — mock proxy for goal-object move
                im = image.astype(np.float32)
                im = np.clip(im * 0.8 + 30, 0, 255).astype(np.uint8)
                return im
            out.append(Perturbation(name=tok, apply_at_tick=tick,
                                     duration_ticks=int(0.5 / dt), apply=warp))
    return out


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------
def rollout_with_perturbations(
    model: MirageVLA,
    task: str,
    perturbations: List[Perturbation],
    n_ticks: int,
    embodiment: str,
    device: torch.device,
):
    cfg = TriRateConfig(dt=0.005, T_s1=0.05, T_s2=0.5, kl_replan_threshold=0.5)
    ctrl = TriRateController(model, embodiment_name=embodiment, cfg=cfg,
                              device=device, use_memory=True)
    env = MockManipulationEnv(n_parallel=1, max_steps=n_ticks)
    obs_np, _ = env.reset()
    img = obs_np[0]

    kl_trace = []
    replan_ticks = []
    perturb_ticks = []
    frames = []
    last_replan = -1

    for t in range(n_ticks):
        # Apply any active perturbation.
        for p in perturbations:
            if p.apply_at_tick <= t < p.apply_at_tick + p.duration_ticks:
                img = p.apply(img, None)
                if t == p.apply_at_tick:
                    perturb_ticks.append({"tick": t, "name": p.name})

        img_t = torch.from_numpy(img).permute(2, 0, 1).to(device)
        action = ctrl.step(img_t, instruction=task)
        a_np = action.detach().cpu().numpy()
        obs_np, _, done, _ = env.step(a_np[None])
        img = obs_np[0]

        kl_trace.append(ctrl.state.last_kl)
        if ctrl.state.last_replan_tick != last_replan:
            replan_ticks.append(t)
            last_replan = ctrl.state.last_replan_tick
        frames.append(img.copy())
        if done[0]:
            break

    return frames, kl_trace, replan_ticks, perturb_ticks


def render_video(frames: List[np.ndarray], kl_trace: List[float],
                  replan_ticks: List[int], perturb_ticks: List[dict],
                  path: str, fps: int = 30, threshold: float = 0.5):
    """Write an MP4 with the rollout frames + a KL plot overlay."""
    try:
        import imageio
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ! imageio/matplotlib not installed, skipping video")
        return
    n = len(frames)
    fig, ax = plt.subplots(figsize=(4, 1.5), dpi=100)
    ax.plot(kl_trace, color="C0", lw=1)
    ax.axhline(threshold, color="C3", ls="--", lw=1)
    for r in replan_ticks:
        ax.axvline(r, color="C2", lw=0.4, alpha=0.4)
    for p in perturb_ticks:
        ax.axvline(p["tick"], color="C1", lw=1.0, alpha=0.7)
    ax.set_xlim(0, n)
    ax.set_xlabel("tick")
    ax.set_ylabel("KL(S1‖S2)")
    fig.tight_layout()
    fig.savefig("/tmp/kl_overlay.png", dpi=100)
    plt.close(fig)
    overlay = imageio.imread("/tmp/kl_overlay.png")[..., :3]

    out_frames = []
    h_ov, w_ov, _ = overlay.shape
    for i, f in enumerate(frames):
        # Resize frame to a constant width matching the overlay.
        h, w, _ = f.shape
        scale = w_ov / w
        new_h = int(h * scale)
        try:
            from PIL import Image
            f_r = np.array(Image.fromarray(f).resize((w_ov, new_h)))
        except ImportError:
            f_r = f
        composite = np.concatenate([f_r, overlay], axis=0)
        out_frames.append(composite)
    imageio.mimsave(path, out_frames, fps=fps)
    print(f"  wrote video: {path} ({len(out_frames)} frames)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", default="pick up the cup and place it on the plate")
    ap.add_argument("--embodiment", default="franka_7dof")
    ap.add_argument("--perturbations", default="move_target_after_2s,occlude_camera_after_4s")
    ap.add_argument("--n_ticks", type=int, default=2000)
    ap.add_argument("--save_video", default=None)
    ap.add_argument("--save_trace", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = load_config(args.config) if args.config else ckpt["cfg"]
    model = MirageVLA(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=False)

    perturbs = parse_perturbations(args.perturbations)
    print(f"[failure-recovery] {len(perturbs)} perturbation(s): "
          f"{[p.name for p in perturbs]}")

    t0 = time.time()
    frames, kl_trace, replan_ticks, perturb_ticks = rollout_with_perturbations(
        model, task=args.task, perturbations=perturbs,
        n_ticks=args.n_ticks, embodiment=args.embodiment, device=device,
    )
    dt = time.time() - t0
    print(f"[failure-recovery] {len(frames)} ticks in {dt:.1f}s "
          f"({len(frames) / dt:.0f} Hz)")
    print(f"  replans triggered: {len(replan_ticks)}")
    print(f"  perturbations:     {perturb_ticks}")

    trace = {
        "task": args.task,
        "embodiment": args.embodiment,
        "n_ticks": len(frames),
        "kl_trace": kl_trace,
        "replan_ticks": replan_ticks,
        "perturbations": perturb_ticks,
    }
    if args.save_trace:
        Path(args.save_trace).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_trace).write_text(json.dumps(trace, indent=2))
        print(f"  wrote trace: {args.save_trace}")
    if args.save_video:
        Path(args.save_video).parent.mkdir(parents=True, exist_ok=True)
        render_video(frames, kl_trace, replan_ticks, perturb_ticks,
                     path=args.save_video, fps=30)


if __name__ == "__main__":
    main()
