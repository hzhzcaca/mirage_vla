#!/usr/bin/env python
"""Stage 2 (PaliGemma + LoRA) training entry point.

Usage:
    python scripts/train_stage2_paligemma.py \\
        --config configs/stage2_paligemma.yaml \\
        --stage1_ckpt runs/stage1/last.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mirage_vla.utils.config import load_config, save_config
from mirage_vla.training import stage2_paligemma


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--stage1_ckpt", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.stage1_ckpt:
        cfg.stage1_ckpt = args.stage1_ckpt
    if args.output_dir:
        cfg.output_dir = args.output_dir
    os.makedirs(cfg.output_dir, exist_ok=True)
    save_config(cfg, os.path.join(cfg.output_dir, "config.yaml"))
    stage2_paligemma.train(cfg)


if __name__ == "__main__":
    main()
