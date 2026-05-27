"""Stage 2 — VLM adaptation + S1/S2 joint imitation.

Initialize from stage1.pt. We now:
  - Unfreeze LoRA adapters in the VLM.
  - Train the S2 region_head to align with the LAM encoding of ground-truth
    action chunks (CoT alignment loss).
  - Train the embodiment decoders end-to-end on imitation loss.
  - Keep LAM velocity field frozen — it stays exactly as Stage-1 left it.
"""
from __future__ import annotations
import math
import time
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
from .losses import imitation_loss, cot_alignment_loss


def freeze_lam_velocity(model: MirageVLA):
    for p in model.lam.velocity.parameters():
        p.requires_grad = False


def stage2_step(model: MirageVLA, batch: dict, cfg: DictConfig, device) -> tuple:
    image = batch["image"].to(device, non_blocking=True)
    a_native = batch["action_chunk"].to(device, non_blocking=True)
    a_dim = batch["action_dim"].to(device, non_blocking=True)
    e_ids = batch["embodiment_id"].to(device, non_blocking=True)
    mask = batch["action_mask"].to(device, non_blocking=True)
    lang = batch["language"]
    success = batch["task_success"].to(device, non_blocking=True)

    a_common = model.embodiment_bank.encode_batch(a_native, a_dim, e_ids)

    # Run S2 to get the target region.
    target, best_chunk, task_emb, info_s2 = model.s2(image, lang)

    # CoT alignment loss: S2 region mean should match LAM encoding of GT.
    with torch.no_grad():
        z_gt = model.lam.encode(a_common)
    cot_loss, cot_info = cot_alignment_loss(target.mean, z_gt)

    # Decode the *best* chunk endpoint via LAM decoder, then through embodiment
    # bank for imitation loss.
    z_pred = best_chunk[:, -1]
    a_pred_common = model.lam.decode(z_pred)
    im_loss, im_info = imitation_loss(a_pred_common, a_common, mask)

    # CWMR critic auxiliary loss against episode success label.
    with torch.no_grad():
        _, cls_next = model.vlm.encode_vision_language(image, lang)  # crude proxy
    crit_loss, crit_info = model.world_model.critic_loss(cls_next, task_emb, success)

    total = (
        cfg.loss.imitation * im_loss
        + cfg.loss.cot_alignment * cot_loss
        + cfg.loss.critic * crit_loss
    )
    log = {
        "loss/imitation": float(im_loss.item()),
        "loss/cot": float(cot_loss.item()),
        "loss/critic": float(crit_loss.item()),
        **info_s2, **cot_info, **im_info, **crit_info,
    }
    return total, log


def train(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    model = MirageVLA(cfg).to(device)
    # Load stage 1.
    ckpt = torch.load(cfg.stage1_ckpt, map_location=device)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"[Stage2] loaded stage1; missing={len(missing)} unexpected={len(unexpected)}")
    freeze_lam_velocity(model)

    ds = OXEDataset(shards_dir=cfg.data.episodes_dir, chunk_len=cfg.data.chunk_len)
    sampler = MultiEmbodimentBatchSampler(ds, batch_size=cfg.data.batch_size,
                                          min_embodiments_per_batch=1)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=cfg.data.num_workers,
                    collate_fn=collate_oxe, pin_memory=True)

    # Two param groups: VLM at low LR; everything else at standard LR.
    vlm_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (vlm_params if "vlm" in n else other_params).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": cfg.train.lr},
            {"params": vlm_params, "lr": cfg.train.lr_vlm},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    scaler = GradScaler(enabled=cfg.train.amp)

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    step = 0
    for epoch in range(cfg.train.epochs):
        model.train()
        t0 = time.time()
        for batch in dl:
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=cfg.train.amp, dtype=torch.bfloat16):
                loss, log = stage2_step(model, batch, cfg, device)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                           cfg.train.grad_clip)
            scaler.step(opt)
            scaler.update()
            if step % 20 == 0:
                print(f"[s2][e{epoch} step{step}] loss={loss.item():.4f}")
            step += 1
        torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg},
                   out / "last.pt")
        print(f"[Stage2] epoch {epoch} done in {time.time() - t0:.1f}s")
