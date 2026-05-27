#!/usr/bin/env python
"""Standalone inference demo.

Loads a stage-3 checkpoint and rolls the tri-rate controller forward against a
mock environment, printing the action, S2 replan events, and the
disagreement signal. Useful to debug the full inference pipeline end-to-end
without spinning up a real robot or LIBERO.

Usage:
    python scripts/demo_inference.py --ckpt runs/stage3/last.pt \\
        --task "pick up the red apple" --steps 100
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mirage_vla.utils.config import load_config
from mirage_vla.models.mirage_vla import MirageVLA
from mirage_vla.inference.tri_rate import TriRateController, TriRateConfig
from mirage_vla.training.stage3 import MockManipulationEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional. If absent we use a freshly initialized model.")
    parser.add_argument("--config", type=str, default="configs/stage2.yaml")
    parser.add_argument("--task", type=str, default="pick up the red apple")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--embodiment", type=str, default="franka_7dof")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve config.
    if args.ckpt and os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device)
        cfg = ckpt.get("cfg") or load_config(args.config)
    else:
        cfg = load_config(args.config)
        ckpt = None

    model = MirageVLA(cfg).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"], strict=False)
        print(f"[demo] loaded ckpt from {args.ckpt}")
    else:
        print("[demo] running with randomly initialized weights (no ckpt provided)")
    model.eval()

    ctrl = TriRateController(
        model, embodiment_name=args.embodiment, cfg=TriRateConfig(), device=device,
    )

    env = MockManipulationEnv(n_parallel=1, max_steps=args.steps)
    obs, _ = env.reset()
    obs_t = torch.from_numpy(obs[0]).to(device)

    print(f"[demo] task: {args.task}")
    print(f"[demo] embodiment: {args.embodiment}")
    print(f"[demo] running {args.steps} ticks at 200 Hz nominal\n")

    t0 = time.time()
    n_s2_runs = 0
    last_replan_tick = -1
    for step in range(args.steps):
        action = ctrl.step(obs_t, instruction=args.task)
        a_np = action.detach().cpu().numpy()
        obs, reward, done, info = env.step(a_np[None])
        obs_t = torch.from_numpy(obs[0]).to(device)
        if ctrl.state.last_replan_tick != last_replan_tick:
            n_s2_runs += 1
            last_replan_tick = ctrl.state.last_replan_tick
        if args.verbose and step % 5 == 0:
            print(f"step {step:04d} a={np.array2string(a_np, precision=3)} "
                  f"reward={reward[0]:.3f} kl={ctrl.state.last_kl:.3f}")
        if done[0]:
            break
    dt = time.time() - t0
    print(f"\n[demo] {step + 1} ticks in {dt:.2f}s ({(step + 1) / dt:.1f} Hz)")
    print(f"[demo] S2 replans triggered: {n_s2_runs}")
    print(f"[demo] memory entries after run: {len(model.memory)}")
    ctrl.end_episode(task_str=args.task, success=float(reward[0] > 0.05))


if __name__ == "__main__":
    main()
