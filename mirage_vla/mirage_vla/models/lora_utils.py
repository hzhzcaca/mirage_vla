"""LoRA helpers used by PaliGemma fine-tuning.

The PaliGemma wrapper attaches LoRA via PEFT, but downstream code (checkpoint
save/load, merging, target-module discovery) is centralized here so we can
swap PEFT for another adapter library without touching the model code.
"""
from __future__ import annotations
import os
import re
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Discovery: list all nn.Linear submodules whose qualified name matches one of
# the patterns. Useful when you want to inspect what LoRA will hit before
# attaching.
# ---------------------------------------------------------------------------
def find_lora_targets(model: nn.Module, patterns: Iterable[str]) -> List[str]:
    pats = [re.compile(rf"\b{re.escape(p)}\b") for p in patterns]
    matches: List[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(p.search(name) for p in pats):
            matches.append(name)
    return matches


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------
def save_lora_checkpoint(backbone, out_dir: str) -> None:
    """Save only the LoRA delta + the projector (small file; <100 MB)."""
    os.makedirs(out_dir, exist_ok=True)
    lm = backbone.model.language_model
    # PEFT-aware save
    if hasattr(lm, "save_pretrained"):
        lm.save_pretrained(out_dir)
    # Also save the multimodal projector if trainable
    proj_state = {
        k: v for k, v in backbone.model.state_dict().items()
        if "multi_modal_projector" in k
    }
    if proj_state:
        torch.save(proj_state, os.path.join(out_dir, "projector.pt"))


def load_lora_checkpoint(backbone, in_dir: str) -> None:
    """Inverse of `save_lora_checkpoint`."""
    from peft import PeftModel
    base_lm = backbone.model.language_model.base_model if hasattr(
        backbone.model.language_model, "base_model"
    ) else backbone.model.language_model
    backbone.model.language_model = PeftModel.from_pretrained(base_lm, in_dir)

    proj_pt = os.path.join(in_dir, "projector.pt")
    if os.path.exists(proj_pt):
        state = torch.load(proj_pt, map_location="cpu")
        backbone.model.load_state_dict(state, strict=False)


def merge_lora_into_base(backbone) -> None:
    """Merge the LoRA delta into the base weights (irreversible).

    Useful when exporting a deployable model that does not need PEFT at runtime.
    """
    lm = backbone.model.language_model
    if hasattr(lm, "merge_and_unload"):
        backbone.model.language_model = lm.merge_and_unload()


# ---------------------------------------------------------------------------
# Optimizer parameter group helper
# ---------------------------------------------------------------------------
def lora_param_groups(model: nn.Module, lora_lr: float, other_lr: float,
                      weight_decay: float = 0.01) -> List[dict]:
    """Two-group split: LoRA params at lora_lr, other trainable params at other_lr."""
    lora_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (lora_params if "lora_" in n else other_params).append(p)
    return [
        {"params": lora_params, "lr": lora_lr, "weight_decay": 0.0},
        {"params": other_params, "lr": other_lr, "weight_decay": weight_decay},
    ]
