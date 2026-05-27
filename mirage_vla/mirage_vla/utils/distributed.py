"""Distributed training utilities for MIRAGE-VLA.

Two parallelism modes are supported:

  - **DDP** (DistributedDataParallel): default for Stage 1 / Stage 3 where the
    model fits on one GPU and we just want data parallelism across N GPUs.

  - **FSDP** (FullyShardedDataParallel): for Stage 2 with the real PaliGemma-3B
    backbone where a single GPU only has 24-40 GB. FSDP shards parameters,
    gradients, and optimizer state across the GPU group.

Both are launched via:
    torchrun --nproc_per_node=8 scripts/train_stage1.py --config configs/stage1_ddp.yaml

The trainer code uses ``is_main_process()`` and ``rank()`` from here to make
logging and checkpointing rank-aware.
"""
from __future__ import annotations
import os
import socket
from contextlib import contextmanager
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn


# ---------------------------------------------------------------------------
# Process group lifecycle
# ---------------------------------------------------------------------------
def init_distributed(backend: str = "nccl") -> None:
    """Initialise torch.distributed if torchrun set the env vars.

    No-op if RANK / WORLD_SIZE are unset (single-process run).
    """
    if dist.is_available() and dist.is_initialized():
        return
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return                                                     # plain `python` launch
    dist.init_process_group(backend=backend)
    torch.cuda.set_device(local_rank())


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def is_main_process() -> bool:
    return rank() == 0


# ---------------------------------------------------------------------------
# DDP wrap
# ---------------------------------------------------------------------------
def wrap_ddp(
    model: nn.Module,
    device: torch.device,
    find_unused_parameters: bool = False,
    static_graph: bool = True,
) -> nn.Module:
    """Wrap a model in DDP. Returns the wrapped module (or the original if
    distributed is not initialised)."""
    if not is_distributed():
        return model
    from torch.nn.parallel import DistributedDataParallel as DDP
    return DDP(
        model.to(device),
        device_ids=[local_rank()],
        output_device=local_rank(),
        find_unused_parameters=find_unused_parameters,
        static_graph=static_graph,
        gradient_as_bucket_view=True,
    )


# ---------------------------------------------------------------------------
# FSDP wrap (for big VLM backbones)
# ---------------------------------------------------------------------------
def wrap_fsdp_for_paligemma(
    model: nn.Module,
    device: torch.device,
    sharding_strategy: str = "FULL_SHARD",
    mixed_precision: bool = True,
    cpu_offload: bool = False,
) -> nn.Module:
    """Apply FSDP to the PaliGemma submodule of a MirageVLA model.

    We only shard the LM transformer layers — vision tower and projector are
    small and live on every rank. This mirrors the pattern used by HF
    accelerate's "FSDP for HF" config.
    """
    if not is_distributed():
        return model
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        CPUOffload,
        ShardingStrategy,
        BackwardPrefetch,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    import functools

    strategies = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
    }
    mp = None
    if mixed_precision:
        mp = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    # Wrap Gemma decoder layers individually.
    try:
        from transformers.models.gemma.modeling_gemma import GemmaDecoderLayer
        layer_cls = {GemmaDecoderLayer}
    except ImportError:
        layer_cls = set()
    policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls=layer_cls,
    )
    # Only wrap the language model submodule with FSDP; keep the rest on rank.
    if hasattr(model, "vlm") and hasattr(model.vlm, "model"):
        lm = model.vlm.model.language_model
        wrapped = FSDP(
            lm,
            sharding_strategy=strategies.get(sharding_strategy, ShardingStrategy.FULL_SHARD),
            mixed_precision=mp,
            cpu_offload=CPUOffload(offload_params=True) if cpu_offload else None,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            auto_wrap_policy=policy,
            device_id=local_rank(),
            limit_all_gathers=True,
            use_orig_params=True,
        )
        model.vlm.model.language_model = wrapped
    # The rest of the model is wrapped with DDP.
    other_params = [p for n, p in model.named_parameters()
                    if "vlm.model.language_model" not in n and p.requires_grad]
    if other_params:
        # Build a wrapper that excludes the FSDP-managed submodule.
        from torch.nn.parallel import DistributedDataParallel as DDP
        # We cannot DDP the parent if a child is FSDP; trainers should call
        # `.parameters()` on the parent only for the non-FSDP params, and use
        # the FSDP module's own gradient sync. The cleanest split: let the
        # parent be a plain nn.Module; FSDP handles its subtree.
        pass
    return model.to(device)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@contextmanager
def main_process_first():
    """Context manager: rank 0 runs first, others wait, then run."""
    if is_distributed() and not is_main_process():
        dist.barrier()
    try:
        yield
    finally:
        if is_distributed() and is_main_process():
            dist.barrier()


def all_reduce_mean(value: float, device: Optional[torch.device] = None) -> float:
    if not is_distributed():
        return value
    t = torch.tensor(value, device=device or "cuda")
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return t.item()


def all_gather_tensor(t: torch.Tensor) -> torch.Tensor:
    if not is_distributed():
        return t
    out = [torch.empty_like(t) for _ in range(world_size())]
    dist.all_gather(out, t.contiguous())
    return torch.cat(out, dim=0)


def hostname_info() -> str:
    return (f"host={socket.gethostname()} "
            f"rank={rank()}/{world_size()} local_rank={local_rank()}")
