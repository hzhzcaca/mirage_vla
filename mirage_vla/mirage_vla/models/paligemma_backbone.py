"""Production PaliGemma-3B vision-language backbone (correct HF processor flow).

Drop-in replacement for ``mirage_vla.models.vlm_backbone.VLMBackbone`` exposing
the same ``encode_vision_language(image, text) -> (joint_tokens, pooled)`` API.

Key fixes vs. the previous version
----------------------------------
1. The PaliGemma processor must receive **both** ``text`` AND ``images``
   simultaneously — it expands the right number of ``<image>`` tokens at the
   start of the text based on the vision tower's patch count. Calling it with
   ``images=None`` and then passing ``pixel_values`` separately is incorrect
   and yields wrong input-ids/attention-mask alignment.
2. We avoid the PIL round-trip by passing pre-normalized ``pixel_values`` and
   only using the tokenizer for text. We then build the input_ids with the
   right number of image-placeholder tokens ourselves.
3. The pooled feature now excludes the image-token positions, giving a clean
   text-pooled vector that the S2 strategist's region_head expects.
4. The hidden-state extraction now uses the same dtype as the model
   (bfloat16 by default) and casts to float32 only at the boundary.
"""
from __future__ import annotations
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# SigLIP normalization used by PaliGemma's vision tower.
PALIGEMMA_IMAGE_MEAN = (0.5, 0.5, 0.5)
PALIGEMMA_IMAGE_STD = (0.5, 0.5, 0.5)


class PaliGemmaBackbone(nn.Module):
    """Vision-language backbone built on PaliGemma-3B with optional LoRA."""

    DEFAULT_LORA_TARGETS = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    def __init__(
        self,
        model_name: str = "google/paligemma-3b-pt-224",
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_targets: Optional[Tuple[str, ...]] = None,
        freeze_vision: bool = True,
        freeze_text: bool = True,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: Optional[str] = None,
        max_text_len: int = 64,
    ):
        super().__init__()
        from transformers import (
            PaliGemmaForConditionalGeneration,
            PaliGemmaProcessor,
            BitsAndBytesConfig,
        )

        qconfig = None
        if load_in_4bit:
            qconfig = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
            )
        elif load_in_8bit:
            qconfig = BitsAndBytesConfig(load_in_8bit=True)

        self.processor = PaliGemmaProcessor.from_pretrained(model_name)
        self.model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            quantization_config=qconfig,
            device_map=device_map,
        )

        self._hidden_dim = int(self.model.config.text_config.hidden_size)
        self._image_token_id = self.model.config.image_token_index
        # number of image tokens prepended by the processor (e.g. 256 for 224 px)
        try:
            self._n_image_tokens = int(self.model.config.vision_config.num_image_tokens)
        except AttributeError:
            # Older transformers: derive from patch grid.
            patch_size = self.model.config.vision_config.patch_size
            img_size = self.model.config.vision_config.image_size
            self._n_image_tokens = (img_size // patch_size) ** 2
        self.max_text_len = max_text_len
        self.torch_dtype = torch_dtype
        self.tokenizer = self.processor.tokenizer

        if freeze_vision:
            for p in self.model.vision_tower.parameters():
                p.requires_grad = False
        if freeze_text:
            for p in self.model.language_model.parameters():
                p.requires_grad = False

        self._lora_attached = False
        if lora_rank > 0:
            self._attach_lora(
                rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout,
                targets=lora_targets or self.DEFAULT_LORA_TARGETS,
            )

    @property
    def context_dim(self) -> int:
        return self._hidden_dim

    @property
    def n_image_tokens(self) -> int:
        return self._n_image_tokens

    # ---- LoRA ----
    def _attach_lora(self, rank, alpha, dropout, targets):
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=dropout,
            target_modules=list(targets), bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        self.model.language_model = get_peft_model(self.model.language_model, cfg)
        self._lora_attached = True

    def trainable_parameters(self):
        for p in self.model.parameters():
            if p.requires_grad:
                yield p

    def print_trainable_summary(self) -> None:
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.trainable_parameters())
        print(
            f"[PaliGemma] total={total / 1e6:.1f}M  "
            f"trainable={trainable / 1e6:.2f}M  "
            f"({100.0 * trainable / max(1, total):.3f}%)"
        )

    # ---- Image preprocessing ----
    def _normalize_image(self, img: torch.Tensor) -> torch.Tensor:
        """Convert (B, 3, H, W) uint8 / float to PaliGemma-normalized float."""
        if img.dtype == torch.uint8:
            img = img.float() / 255.0
        mean = torch.tensor(PALIGEMMA_IMAGE_MEAN, device=img.device).view(1, 3, 1, 1)
        std = torch.tensor(PALIGEMMA_IMAGE_STD, device=img.device).view(1, 3, 1, 1)
        return (img - mean) / std

    # ---- Text encoding with manually-placed image-token slots ----
    def _build_inputs(
        self,
        text: List[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct input_ids / attention_mask / token_type_ids that match the
        sequence layout PaliGemma expects: ``[<image>] × n_img + text_tokens + <bos>``.

        We use the tokenizer's own behaviour by feeding it dummy image markers.
        For PaliGemma the processor prepends 256 image tokens and a sequence
        separator. We replicate this manually to avoid the PIL round-trip.
        """
        # Encode text bodies only.
        body = self.tokenizer(
            [t + "\n" for t in text],         # PaliGemma prompt ends with \n by convention
            add_special_tokens=False,
            padding="longest",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )
        body_ids = body["input_ids"].to(device)               # (B, T_text)
        body_mask = body["attention_mask"].to(device)
        B, T_text = body_ids.shape

        n_img = self._n_image_tokens
        # Prepend the image tokens. PaliGemma's processor uses the
        # configured `image_token_index` as the placeholder; the model's
        # vision adapter replaces those positions with vision features.
        img_ids = torch.full((B, n_img), self._image_token_id, dtype=body_ids.dtype, device=device)
        img_mask = torch.ones_like(img_ids)

        # bos_token at the start, eos at the end — PaliGemma uses bos=2.
        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id or self.tokenizer.pad_token_id
        bos = torch.full((B, 1), bos_id, dtype=body_ids.dtype, device=device)
        bos_mask = torch.ones_like(bos)

        input_ids = torch.cat([img_ids, bos, body_ids], dim=1)
        attention_mask = torch.cat([img_mask, bos_mask, body_mask], dim=1)

        # token_type_ids: 0 for image positions and bos, 1 for text body.
        # PaliGemma uses this to switch from full attention (image+prefix) to
        # causal attention (text body).
        type_img = torch.zeros_like(img_ids)
        type_bos = torch.zeros_like(bos)
        type_body = torch.ones_like(body_ids)
        token_type_ids = torch.cat([type_img, type_bos, type_body], dim=1)
        return input_ids, attention_mask, token_type_ids

    # ---- Forward ----
    def encode_vision_language(
        self,
        image: torch.Tensor,
        text: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (joint_tokens, pooled).

        Args:
            image: (B, 3, H, W) uint8 or float in [0, 1].
            text:  list of B strings.
        Returns:
            joint:  (B, L, hidden) last hidden states (float32).
            pooled: (B, hidden) mean over text-token positions only (float32).
        """
        device = next(self.model.parameters()).device
        pixel_values = self._normalize_image(image).to(device=device, dtype=self.torch_dtype)
        input_ids, attention_mask, token_type_ids = self._build_inputs(text, device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        joint = outputs.hidden_states[-1].to(torch.float32)        # (B, L, H)

        # Text mask = positions where token_type_ids == 1 AND attention_mask == 1.
        text_mask = ((token_type_ids == 1) & (attention_mask == 1)).to(joint.dtype)
        denom = text_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (joint * text_mask.unsqueeze(-1)).sum(dim=1) / denom
        return joint, pooled


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_vlm_backbone(cfg) -> nn.Module:
    """Build a VLM backbone given cfg.vlm.type."""
    vtype = getattr(cfg.vlm, "type", "mock")
    if vtype in ("mock", "paligemma_mock"):
        from .vlm_backbone import VLMBackbone
        return VLMBackbone(
            hidden_dim=getattr(cfg.vlm, "hidden_dim", 1024),
            n_layers=getattr(cfg.vlm, "n_layers", 12),
            n_heads=getattr(cfg.vlm, "n_heads", 16),
            frozen_layers=getattr(cfg.vlm, "frozen_layers", 0),
        )
    name = getattr(cfg.vlm, "model_name", "google/paligemma-3b-pt-224")
    return PaliGemmaBackbone(
        model_name=name,
        load_in_8bit=(vtype == "paligemma_8bit"),
        load_in_4bit=(vtype == "paligemma_4bit"),
        lora_rank=getattr(cfg.vlm, "lora_rank", 16),
        lora_alpha=getattr(cfg.vlm, "lora_alpha", 32),
        lora_dropout=getattr(cfg.vlm, "lora_dropout", 0.05),
        freeze_vision=getattr(cfg.vlm, "freeze_vision", True),
        freeze_text=getattr(cfg.vlm, "freeze_text", True),
        torch_dtype=torch.bfloat16,
    )
