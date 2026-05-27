"""Stage 2 — PaliGemma + LoRA fine-tuning.

Same losses and data path as ``training/stage2.py`` but:
  - Uses PEFT param groups (LoRA params at a lower LR than heads).
  - Saves only the LoRA delta + projector at checkpoint time (saves ~25 GB/disk).
  - Wires the unified Logger so W&B/TensorBoard work out of the box.
"""
from __future__ import annotations
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from omegaconf import DictConfig

from ..data.oxe_dataset import OXEDataset, MultiEmbodimentBatchSampler, collate_oxe
from ..models.mirage_vla import MirageVLA
from ..models.lora_utils import lora_param_groups, save_lora_checkpoint
from ..utils.logger import Logger
from ..utils import distributed as dist_utils
from .losses import imitation_loss, cot_alignment_loss
from .stage2 import freeze_lam_velocity, stage2_step


def train(cfg: DictConfig):
    dist_utils.init_distributed()
    is_main = dist_utils.is_main_process()
    device = torch.device(f"cuda:{dist_utils.local_rank()}"
                          if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed + dist_utils.rank())

    model = MirageVLA(cfg).to(device)
    if os.path.exists(cfg.stage1_ckpt):
        ckpt = torch.load(cfg.stage1_ckpt, map_location=device)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        if is_main:
            print(f"[Stage2/PG] loaded stage1; "
                  f"missing={len(missing)} unexpected={len(unexpected)}")

    freeze_lam_velocity(model)

    if is_main and hasattr(model.vlm, "print_trainable_summary"):
        model.vlm.print_trainable_summary()

    # Choose parallelism. For PaliGemma-3B we recommend FSDP.
    parallelism = getattr(getattr(cfg, "distributed", {}), "parallelism", "ddp")
    if dist_utils.is_distributed():
        if parallelism == "fsdp":
            model = dist_utils.wrap_fsdp_for_paligemma(
                model, device,
                sharding_strategy="FULL_SHARD",
                mixed_precision=True,
                cpu_offload=getattr(cfg.distributed, "cpu_offload", False),
            )
            core = model
        else:
            model = dist_utils.wrap_ddp(model, device, find_unused_parameters=True)
            core = model.module
    else:
        core = model

    ds = OXEDataset(shards_dir=cfg.data.episodes_dir, chunk_len=cfg.data.chunk_len)
    sampler = MultiEmbodimentBatchSampler(ds, batch_size=cfg.data.batch_size,
                                          min_embodiments_per_batch=1)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=cfg.data.num_workers,
                    collate_fn=collate_oxe, pin_memory=True)

    pg = lora_param_groups(
        core, lora_lr=getattr(cfg.train, "lr_lora", 5e-5),
        other_lr=cfg.train.lr, weight_decay=0.01,
    )
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.95))
    scaler = GradScaler(enabled=cfg.train.amp)

    logger = Logger(cfg, out_dir=cfg.output_dir) if is_main else None
    out = Path(cfg.output_dir)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)

    step = 0
    for epoch in range(cfg.train.epochs):
        t0 = time.time()
        for batch in dl:
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=cfg.train.amp, dtype=torch.bfloat16):
                loss, log = stage2_step(core, batch, cfg, device)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.train.grad_clip,
            )
            scaler.step(opt)
            scaler.update()

            if step % cfg.logging.log_every == 0:
                mean_loss = dist_utils.all_reduce_mean(float(loss.item()), device=device)
                if is_main:
                    logger.log_scalars({"loss/total": mean_loss, **log}, step)
            step += 1

        if is_main:
            ckpt_dir = out / f"epoch{epoch:03d}"
            ckpt_dir.mkdir(exist_ok=True)
            if hasattr(core, "vlm") and hasattr(core.vlm, "_lora_attached") and core.vlm._lora_attached:
                save_lora_checkpoint(core.vlm, str(ckpt_dir / "vlm_lora"))
            non_vlm = {k: v for k, v in core.state_dict().items()
                       if not k.startswith("vlm.")}
            torch.save({"model_non_vlm": non_vlm, "epoch": epoch, "cfg": cfg},
                       ckpt_dir / "non_vlm.pt")
            print(f"[Stage2/PG] epoch {epoch} done in {time.time() - t0:.1f}s")
        if dist_utils.is_distributed():
            torch.distributed.barrier()

    if logger is not None:
        logger.close()
    dist_utils.cleanup_distributed()
