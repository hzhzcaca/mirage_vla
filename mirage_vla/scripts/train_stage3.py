#!/usr/bin/env python
"""Stage 3 RL training entry point.

Usage:
    python scripts/train_stage3.py --config configs/stage3.yaml \\
        --stage2_ckpt runs/stage2/last.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mirage_vla.utils.config import load_config, save_config
from mirage_vla.training import stage3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--stage2_ckpt", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.stage2_ckpt:
        cfg.stage2_ckpt = args.stage2_ckpt
    if args.output_dir:
        cfg.output_dir = args.output_dir
    os.makedirs(cfg.output_dir, exist_ok=True)
    save_config(cfg, os.path.join(cfg.output_dir, "config.yaml"))

    stage3.train(cfg)


if __name__ == "__main__":
    main()
