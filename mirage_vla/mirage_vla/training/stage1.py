"""Stage 1 — pretrain LAM and Wψ on OXE + human videos.

Losses:
    L = w_fm * L_FM
      + w_equiv * L_equiv
      + w_contrast * L_contrast
      + w_wm_pred * L_WM_pred
      + w_wm_critic * L_WM_critic

The VLM is frozen / cold-initialized in this stage. We only run a tiny vision
encoder to provide a 'context' to the LAM velocity field — this gives a coarse
observation conditioning that helps the manifold learn task-relevant geometry
without requiring full VLM training.

This trainer is single-process, single-GPU. For multi-GPU we recommend
torchrun with DDP — see scripts/train_stage1.py for the wrapper.
"""
from __future__ import annotations
import os
import time
import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from omegaconf import DictConfig

from ..data.oxe_dataset import OXEDataset, MultiEmbodimentBatchSampler, collate_oxe
from ..models.mirage_vla import MirageVLA
from ..utils.se3 import random_se3, apply_se3_to_action_chunk
from ..utils.logger import Logger
from ..utils.visualization import manifold_tsne, plot_action_chunk
from ..utils import distributed as dist_utils
from .losses import cross_embodiment_contrast, aggregate_stage1_loss


def build_optimizer(model: MirageVLA, cfg: DictConfig) -> torch.optim.Optimizer:
    """Group params: VLM at low LR (frozen-ish), the rest at high LR."""
    no_decay = ("bias", "LayerNorm.weight", "norm.weight", "pos")
    decay_params, nodecay_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (nodecay_params if any(k in n for k in no_decay) else decay_params).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.train.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        betas=(0.9, 0.95),
    )
    return opt


def build_dataloader(cfg) -> DataLoader:
    """Build the Stage-1 dataloader.

    Two data sources supported:
      - `cfg.data.source == "oxe_rlds"`: stream from TFDS using OXEMixedDataset.
      - default                       : the lightweight parquet OXEDataset.
    """
    source = getattr(cfg.data, "source", "parquet")
    if source == "oxe_rlds":
        from ..data.oxe_rlds import (
            OXEMixedDataset, OXEMixSpec, default_pretraining_mix,
        )
        if getattr(cfg.data, "mix", "default") == "default":
            mix = default_pretraining_mix()
        else:
            mix = [OXEMixSpec(name=m.name, weight=m.weight)
                    for m in cfg.data.mix]
        ds = OXEMixedDataset(
            mix=mix,
            data_dir=cfg.data.shards_dir,
            chunk_len=cfg.lam.chunk_len,
            rollout_horizon=cfg.world_model.rollout_horizon,
            image_size=cfg.data.image_size,
        )
        # IterableDataset: don't use a custom batch sampler.
        return DataLoader(
            ds, batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            collate_fn=collate_oxe, pin_memory=True,
        )

    # Default parquet path.
    ds = OXEDataset(
        shards_dir=cfg.data.shards_dir,
        chunk_len=cfg.lam.chunk_len,
        image_size=cfg.data.image_size,
        rollout_horizon=cfg.world_model.rollout_horizon,
    )
    sampler = MultiEmbodimentBatchSampler(
        ds, batch_size=cfg.data.batch_size, min_embodiments_per_batch=2
    )
    return DataLoader(
        ds, batch_sampler=sampler, num_workers=cfg.data.num_workers,
        collate_fn=collate_oxe, pin_memory=True,
    )


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return float(step) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))


@torch.no_grad()
def encode_observation(model: MirageVLA, image: torch.Tensor, text):
    """Run the (frozen) VLM once to get an observation context vector."""
    _, cls = model.vlm.encode_vision_language(image, text)
    return cls


def stage1_step(
    model: MirageVLA,
    batch: dict,
    cfg: DictConfig,
    device: torch.device,
) -> tuple:
    image = batch["image"].to(device, non_blocking=True)
    image_next = batch["image_next"].to(device, non_blocking=True)
    a_native = batch["action_chunk"].to(device, non_blocking=True)
    a_dim = batch["action_dim"].to(device, non_blocking=True)
    e_ids = batch["embodiment_id"].to(device, non_blocking=True)
    e_names = batch["embodiment_name"]
    lang = batch["language"]
    success = batch["task_success"].to(device, non_blocking=True)

    # 1) Lift to common 10-dim via the embodiment encoders.
    a_common = model.embodiment_bank.encode_batch(a_native, a_dim, e_ids)

    # 2) Observation context (frozen VLM forward, no grad backprop into it).
    with torch.no_grad():
        ctx = encode_observation(model, image, lang)

    # 3) Flow-matching loss for the LAM.
    fm_loss, fm_info = model.lam.flow_matching_loss(a_common, ctx=ctx)

    # 4) SE(3) equivariance: sample a random SE(3) and re-encode.
    R, tau = random_se3(batch_shape=(a_common.size(0),), t_scale=0.05,
                        device=device, dtype=a_common.dtype)
    a_g = apply_se3_to_action_chunk(a_common, R, tau, rot_dim=6)
    equiv_loss, equiv_info = model.lam.equivariance_loss(a_common, a_g, R, tau)

    # 5) Cross-embodiment contrast: cluster LAM latents by task-string across
    #    embodiments.
    z = model.lam.encode(a_common)
    contrast_loss, contrast_info = cross_embodiment_contrast(z, e_ids, lang)

    # 6) World model: predict z_obs_{t+H} from z_obs_t and z-trajectory.
    with torch.no_grad():
        ctx_next = encode_observation(model, image_next, lang)
    # We treat z as the LAM endpoint and synthesize a length-H latent path.
    H = model.world_model.H
    z_traj = torch.linspace(0, 1, H, device=device)[None, :, None] * z[:, None, :]
    wm_pred_loss, wm_info = model.world_model.prediction_loss(ctx, z_traj, ctx_next)

    # 7) Critic loss (uses task language as a task-embedding proxy).
    task_emb = ctx                                            # use VLM cls as task_emb
    wm_critic_loss, wm_critic_info = model.world_model.critic_loss(
        ctx_next, task_emb[:, : model.world_model.task_emb_dim], success
    )

    losses = {
        "fm": fm_loss,
        "equiv": equiv_loss,
        "contrast": contrast_loss,
        "wm_pred": wm_pred_loss,
        "wm_critic": wm_critic_loss,
    }
    total, log = aggregate_stage1_loss(
        losses,
        weights={
            "fm": cfg.loss.fm,
            "equiv": cfg.loss.equiv,
            "contrast": cfg.loss.contrast,
            "wm_pred": cfg.loss.wm_pred,
            "wm_critic": cfg.loss.wm_critic,
        },
    )
    log.update({**fm_info, **equiv_info, **contrast_info, **wm_info, **wm_critic_info})
    return total, log


def train(cfg: DictConfig):
    # ---- distributed init (no-op if launched without torchrun) ----
    dist_utils.init_distributed(
        backend=getattr(getattr(cfg, "distributed", {}), "backend", "nccl"),
    )
    is_main = dist_utils.is_main_process()
    if is_main:
        print(f"[Stage1] {dist_utils.hostname_info()}  "
              f"world_size={dist_utils.world_size()}")

    device = torch.device(f"cuda:{dist_utils.local_rank()}"
                          if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed + dist_utils.rank())

    model = MirageVLA(cfg).to(device)
    if is_main:
        print(f"[Stage1] params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    # Wrap with DDP if multi-process.
    if dist_utils.is_distributed():
        model = dist_utils.wrap_ddp(model, device, find_unused_parameters=False)
        core = model.module
    else:
        core = model

    dl = build_dataloader(cfg)
    opt = build_optimizer(core, cfg)
    scaler = GradScaler(enabled=cfg.train.amp)

    # Logger lives on rank 0 only.
    logger = Logger(cfg, out_dir=cfg.output_dir) if is_main else None
    out = Path(cfg.output_dir)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)

    step = 0
    # For iterable datasets we don't know len(dl); use a heuristic for the schedule.
    total_steps_estimate = getattr(cfg.train, "total_steps", 200_000)
    for epoch in range(cfg.train.epochs):
        t0 = time.time()
        for batch in dl:
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=cfg.train.amp, dtype=torch.bfloat16):
                loss, log = stage1_step(core, batch, cfg, device)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            cur_lr = cfg.train.lr * lr_lambda(step, cfg.train.warmup_steps, total_steps_estimate)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            scaler.step(opt)
            scaler.update()

            # Average loss across ranks for clean logs.
            mean_loss = dist_utils.all_reduce_mean(float(loss.detach().item()), device=device)
            if step % cfg.train.log_every == 0 and is_main:
                logger.log_scalars({"loss/total": mean_loss, "lr": cur_lr, **log}, step)
                print(f"[s1][rank0][e{epoch:03d} step{step:07d}] loss={mean_loss:.4f}")

            if (
                is_main and logger is not None and step > 0
                and step % max(1000, cfg.train.log_every * 5) == 0
            ):
                core.eval()
                with torch.no_grad():
                    a_common = core.embodiment_bank.encode_batch(
                        batch["action_chunk"].to(device),
                        batch["action_dim"].to(device),
                        batch["embodiment_id"].to(device),
                    )
                    z = core.lam.encode(a_common).cpu().numpy()
                    fig = manifold_tsne(z, labels=batch["embodiment_name"],
                                        title=f"LAM @ step {step}")
                    logger.log_figure("viz/manifold_tsne_by_embodiment", fig, step)
                core.train()

            if is_main and step > 0 and step % cfg.train.save_every == 0:
                ckpt = {"model": core.state_dict(), "opt": opt.state_dict(),
                        "step": step, "cfg": cfg}
                torch.save(ckpt, out / f"step{step:08d}.pt")

            step += 1

        if is_main:
            torch.save({"model": core.state_dict(), "epoch": epoch, "cfg": cfg},
                       out / "last.pt")
            print(f"[Stage1] epoch {epoch} done in {time.time() - t0:.1f}s")

        # Synchronise epoch boundary across ranks.
        if dist_utils.is_distributed():
            torch.distributed.barrier()

    if logger is not None:
        logger.close()
    dist_utils.cleanup_distributed()
