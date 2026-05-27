"""Unified training logger.

Wraps:
  - Weights & Biases (online dashboards, sharing, hyperparam sweeps)
  - TensorBoard (local viewer, free, runs without network)

Both can be enabled simultaneously. The interface intentionally mimics
``SummaryWriter`` so existing tutorials apply:

    logger = Logger(cfg, out_dir="runs/stage1")
    logger.log_scalars({"loss/fm": 0.3, "loss/equiv": 0.1}, step=42)
    logger.log_image("samples/decoded_chunk", img_tensor, step=42)
    logger.log_histogram("z/manifold_latent", z_batch.flatten(), step=42)
    logger.log_figure("viz/manifold_tsne", matplotlib_fig, step=42)
    logger.log_video("rollouts/episode_3", frames, step=42, fps=30)
    logger.close()

It also exposes ``logger.run_dir`` so trainers can write checkpoints alongside
the TB logs.
"""
from __future__ import annotations
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import torch


class Logger:
    def __init__(
        self,
        cfg,
        out_dir: Optional[str] = None,
        run_name: Optional[str] = None,
    ):
        self.cfg = cfg
        self.run_dir = Path(out_dir or getattr(cfg, "output_dir", "./runs/exp"))
        self.run_dir.mkdir(parents=True, exist_ok=True)

        log_cfg = getattr(cfg, "logging", None) or {}
        self.use_wandb = bool(getattr(log_cfg, "use_wandb", False))
        self.use_tb = bool(getattr(log_cfg, "use_tensorboard", True))
        self.image_log_every = int(getattr(log_cfg, "image_log_every", 1000))
        self.run_name = run_name or getattr(log_cfg, "run_name",
                                            f"run-{int(time.time())}")
        self._tb = None
        self._wandb = None

        if self.use_tb:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb = SummaryWriter(log_dir=str(self.run_dir / "tb"))
                print(f"[logger] TensorBoard: {self.run_dir / 'tb'}")
            except ImportError:
                print("[logger] tensorboard not available; skipping")
                self.use_tb = False

        if self.use_wandb:
            try:
                import wandb
                self._wandb = wandb
                wandb.init(
                    project=getattr(log_cfg, "project", "mirage-vla"),
                    name=self.run_name,
                    config=_to_plain(cfg),
                    dir=str(self.run_dir),
                    resume="allow",
                )
                print(f"[logger] W&B: project={wandb.run.project} name={wandb.run.name}")
            except ImportError:
                print("[logger] wandb not available; skipping")
                self.use_wandb = False

    # ----- scalars -----
    def log_scalars(self, scalars: Dict[str, float], step: int) -> None:
        for k, v in scalars.items():
            if isinstance(v, torch.Tensor):
                v = v.detach().float().mean().item()
            if isinstance(v, (np.floating, np.integer)):
                v = float(v)
            if self._tb is not None:
                self._tb.add_scalar(k, v, step)
        if self._wandb is not None:
            self._wandb.log({k: (v.item() if isinstance(v, torch.Tensor) else v)
                             for k, v in scalars.items()}, step=step)

    def log_scalar(self, key: str, value: Any, step: int) -> None:
        self.log_scalars({key: value}, step)

    # ----- histograms -----
    def log_histogram(self, key: str, values: Union[torch.Tensor, np.ndarray],
                      step: int) -> None:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        if self._tb is not None:
            self._tb.add_histogram(key, values, step)
        if self._wandb is not None:
            self._wandb.log({key: self._wandb.Histogram(values)}, step=step)

    # ----- images -----
    def log_image(self, key: str, img: Union[torch.Tensor, np.ndarray],
                  step: int) -> None:
        """img: (3, H, W) or (H, W, 3) uint8 or float."""
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu()
            if img.ndim == 3 and img.shape[0] == 3:
                pass
            elif img.ndim == 3 and img.shape[-1] == 3:
                img = img.permute(2, 0, 1)
            img_np = img.numpy()
        else:
            img_np = img if img.ndim == 3 and img.shape[0] == 3 else img.transpose(2, 0, 1)
        if img_np.dtype != np.uint8 and img_np.max() <= 1.5:
            img_np = (img_np * 255.0).clip(0, 255).astype(np.uint8)
        if self._tb is not None:
            self._tb.add_image(key, img_np, step)
        if self._wandb is not None:
            self._wandb.log({key: self._wandb.Image(img_np.transpose(1, 2, 0))}, step=step)

    def log_figure(self, key: str, fig, step: int) -> None:
        """Log a matplotlib Figure."""
        if self._tb is not None:
            self._tb.add_figure(key, fig, step)
        if self._wandb is not None:
            self._wandb.log({key: self._wandb.Image(fig)}, step=step)

    def log_video(self, key: str, frames: Union[np.ndarray, Sequence[np.ndarray]],
                  step: int, fps: int = 30) -> None:
        """frames: (T, H, W, 3) uint8 array OR list of such frames."""
        if isinstance(frames, list):
            frames = np.stack(frames)
        if frames.dtype != np.uint8:
            frames = (frames * 255.0).clip(0, 255).astype(np.uint8)
        if self._tb is not None:
            # TB expects (N, T, C, H, W) in [0,1]
            v = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0).float() / 255.0
            self._tb.add_video(key, v, global_step=step, fps=fps)
        if self._wandb is not None:
            # wandb.Video expects (T, C, H, W)
            v = np.transpose(frames, (0, 3, 1, 2))
            self._wandb.log({key: self._wandb.Video(v, fps=fps)}, step=step)

    # ----- lifecycle -----
    def close(self):
        if self._tb is not None:
            self._tb.close()
        if self._wandb is not None:
            self._wandb.finish()


def _to_plain(cfg) -> dict:
    try:
        from omegaconf import OmegaConf
        return OmegaConf.to_container(cfg, resolve=True)
    except Exception:
        return dict(cfg) if hasattr(cfg, "items") else {}
