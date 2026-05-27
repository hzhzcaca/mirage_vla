#!/usr/bin/env python
"""Stage 1 training entry point.

Usage:
    python scripts/train_stage1.py --config configs/stage1.yaml
    torchrun --nproc_per_node=8 scripts/train_stage1.py --config configs/stage1.yaml
"""
import argparse
import os
import sys

# Ensure the package is importable when running from a checkout root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mirage_vla.utils.config import load_config, save_config
from mirage_vla.training import stage1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override cfg.output_dir from the YAML.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Optional checkpoint path to resume from.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    os.makedirs(cfg.output_dir, exist_ok=True)
    save_config(cfg, os.path.join(cfg.output_dir, "config.yaml"))

    if args.resume:
        cfg.resume = args.resume

    stage1.train(cfg)


if __name__ == "__main__":
    main()
