# MIRAGE-VLA

**Manifold Imagination & Reflective Action Generation for Embodied agents.**

A tri-rate asynchronous Vision-Language-Action model with:
1. A shared **Latent Action Manifold (LAM)** trained by SE(3)-equivariant flow matching.
2. A lightweight **Counterfactual World Model (CWMR)** that verifies action chunks on the manifold before commit.
3. **Tri-rate control** (S0 @ 200 Hz, S1 @ 20 Hz, S2 @ 2 Hz) with disagreement-triggered replan.
4. **Manifold-indexed skill memory** for test-time retrieval.

This repository is the official PyTorch implementation. The codebase targets reproducibility on a single 8×A100 node (Stage-1 pretrain) and runs inference on a single RTX 4090.

---

## 1. Repository layout

```
mirage_vla/
├── configs/                  Hydra/YAML configs
├── mirage_vla/
│   ├── data/                 OXE / LeRobot dataloaders
│   ├── models/
│   │   ├── lam.py            Latent Action Manifold (flow matching)
│   │   ├── world_model.py    CWMR latent-space world model
│   │   ├── decoders.py       Per-embodiment action decoders D_e
│   │   ├── s0_reactor.py     200 Hz residual policy
│   │   ├── s1_planner.py     20 Hz manifold flow planner
│   │   ├── s2_strategist.py  2 Hz VLM + CWMR strategist
│   │   ├── vlm_backbone.py   Mock PaliGemma-style backbone
│   │   ├── memory.py         FAISS-indexed manifold memory
│   │   └── mirage_vla.py     Top-level module
│   ├── training/
│   │   ├── losses.py         FM, equivariance, contrast, CWMR losses
│   │   ├── stage1.py         Self-supervised LAM + Wψ pretrain
│   │   ├── stage2.py         VLM adaptation + S1/S2 imitation
│   │   └── stage3.py         RL post-training via CWMR
│   ├── inference/
│   │   └── tri_rate.py       Async tri-rate execution loop
│   ├── eval/
│   │   ├── libero_eval.py    LIBERO benchmark harness
│   │   └── metrics.py
│   └── utils/
│       ├── se3.py            SE(3) group ops
│       └── config.py
├── scripts/
│   ├── train_stage1.py
│   ├── train_stage2.py
│   ├── train_stage3.py
│   ├── eval_libero.py
│   └── demo_inference.py
└── tests/
```

## 2. Install

See **`ENVIRONMENT.md`** for complete `uv` / `conda` / `pip` setup. Quick path:

```bash
# uv (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.10 && source .venv/bin/activate
uv pip install -e ".[oxe,quant,libero,dev]"
uv pip install "git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master"
```

## 3. Download data and models

See **`DATA.md`** for the full inventory (PaliGemma, LIBERO, Open X-Embodiment,
DROID, CALVIN, SimplerEnv) with exact download paths and disk-size estimates.

Three preset profiles via `scripts/download_data.sh`:

```bash
# Quick sanity (~30 GB) — PaliGemma + LIBERO + DROID-100 + viola
scripts/download_data.sh minimal

# Paper-grade (~2.2 TB) — + Bridge + Fractal + TacoPlay + UR5 + Hydra + Jaco
scripts/download_data.sh paper

# Full OpenVLA-style corpus (~5 TB)
scripts/download_data.sh full

# Or individual components
scripts/download_data.sh paligemma
scripts/download_data.sh oxe-bridge_dataset
scripts/download_data.sh libero
```

After download, set in your shell rc:
```bash
export HF_HOME=/data/hf-cache
export TFDS_DATA_DIR=/data/oxe
export LIBERO_DATA_DIR=/data/libero
export MUJOCO_GL=egl                   # headless MuJoCo for LIBERO eval
```

## 4. Quickstart

```bash
# Stage 1 — pretrain LAM + Wψ on OXE + human videos (self-supervised)
python scripts/train_stage1.py --config configs/stage1.yaml

# Stage 2 — VLM adaptation + S1/S2 joint imitation
# (a) with mock VLM (fast, for dev)
python scripts/train_stage2.py --config configs/stage2.yaml \
    --stage1_ckpt runs/stage1/last.pt
# (b) with real PaliGemma-3B + LoRA
python scripts/train_stage2_paligemma.py --config configs/stage2_paligemma.yaml \
    --stage1_ckpt runs/stage1/last.pt

# Stage 3 — PPO with CWMR advantage
python scripts/train_stage3.py --config configs/stage3.yaml \
    --stage2_ckpt runs/stage2/last.pt

# Evaluate on LIBERO — pass --real to use the real benchmark
python scripts/eval_libero.py --ckpt runs/stage3/last.pt \
    --suite libero_long --real --render_dir runs/eval_videos

# Inference demo
python scripts/demo_inference.py --ckpt runs/stage3/last.pt \
    --task "pick up the red apple"

# Tests
pytest tests/ -v
```

## 5. Distributed training

Multi-GPU and multi-node training go through `scripts/launch_ddp.sh`, which
wraps `torchrun` with sensible NCCL defaults:

```bash
# Single-node 8-GPU Stage-1 with the real OXE mix
NPROC=8 scripts/launch_ddp.sh stage1 --config configs/stage1_ddp.yaml

# Single-node 8-GPU Stage-2 with PaliGemma + FSDP
NPROC=8 scripts/launch_ddp.sh stage2_paligemma \
    --config configs/stage2_paligemma.yaml \
    --stage1_ckpt runs/stage1_ddp/last.pt

# Two-node 8×8 = 16-GPU run
# Node 0:
NPROC=8 NNODES=2 NODE_RANK=0 MASTER_ADDR=node0.intern \
    scripts/launch_ddp.sh stage1 --config configs/stage1_ddp.yaml
# Node 1:
NPROC=8 NNODES=2 NODE_RANK=1 MASTER_ADDR=node0.intern \
    scripts/launch_ddp.sh stage1 --config configs/stage1_ddp.yaml
```

Set `parallelism: ddp | fsdp` in the config's `distributed:` block to choose
between DistributedDataParallel (Stage 1/3 small models) and
FullyShardedDataParallel (Stage 2 with PaliGemma-3B which needs sharded
weights/grads/optimizer).

## 6. Reproducing paper experiments

See `configs/paper/` for exact configs of LIBERO, CALVIN, SimplerEnv, and real-robot
multi-embodiment runs reported in the paper.

| Benchmark | Stage1 | Stage2 | Stage3 |
|---|---|---|---|
| LIBERO-Long | configs/stage1.yaml | configs/libero.yaml | configs/libero_rl.yaml |
| CALVIN ABCD→D | configs/stage1.yaml | configs/calvin.yaml | configs/calvin_rl.yaml |

## 7. Citation

```bibtex
@article{mirage_vla_2026,
  title={MIRAGE-VLA: Manifold Imagination and Reflective Action Generation for Embodied Agents},
  author={Anonymous},
  journal={Preprint},
  year={2026}
}
```
