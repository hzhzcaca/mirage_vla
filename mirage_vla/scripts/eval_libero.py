#!/usr/bin/env python
"""LIBERO evaluation entry point.

Usage:
    python scripts/eval_libero.py --ckpt runs/stage3/last.pt \\
        --suite libero_long --n_episodes 20
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mirage_vla.utils.config import load_config
from mirage_vla.models.mirage_vla import MirageVLA
from mirage_vla.eval.libero_eval import LiberoEvaluator, LiberoEvalConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default=None,
                        help="If None, the config saved in the ckpt is used.")
    parser.add_argument("--suite", type=str, default="libero_long",
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_long"])
    parser.add_argument("--n_episodes", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--embodiment", type=str, default="franka_7dof")
    parser.add_argument("--no_memory", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--real", action="store_true",
                        help="Use the real LIBERO env instead of the mock.")
    parser.add_argument("--render_dir", type=str, default=None,
                        help="If --real, save MP4s of every rollout here.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = load_config(args.config) if args.config else ckpt["cfg"]

    model = MirageVLA(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    print(f"[eval] loaded ckpt from {args.ckpt}")

    if args.real:
        from mirage_vla.eval.libero_env import LiberoRealEvaluator, LiberoRealEvalConfig
        eval_cfg = LiberoRealEvalConfig(
            suite=args.suite,
            n_init_per_task=args.n_episodes,
            max_steps_per_episode=args.max_steps,
            embodiment=args.embodiment,
            use_memory=not args.no_memory,
            seed=args.seed,
            render_save_dir=args.render_dir,
        )
        evaluator = LiberoRealEvaluator(model, eval_cfg, device=device)
    else:
        eval_cfg = LiberoEvalConfig(
            suite=args.suite,
            n_episodes_per_task=args.n_episodes,
            max_steps_per_episode=args.max_steps,
            embodiment=args.embodiment,
            use_memory=not args.no_memory,
            seed=args.seed,
        )
        evaluator = LiberoEvaluator(model, eval_cfg, device=device)
    metrics = evaluator.evaluate()
    print(metrics.pretty_print())

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(metrics.summarize(), f, indent=2)
        print(f"[eval] wrote summary to {args.output_json}")


if __name__ == "__main__":
    main()
