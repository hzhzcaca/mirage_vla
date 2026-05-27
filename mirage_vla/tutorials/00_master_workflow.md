# Master workflow — what to run, in what order

This is the entry point for using MIRAGE-VLA. Read this first. The numbered
phases below take you from a blank machine to all paper tables produced.

> Time estimates assume **8× A100 80 GB** for training and a single A100 for
> evaluation. Add ~2-3× on smaller GPUs.

---

## Phase 0 — Setup (≈1 hour, mostly downloads)

1. **Install the package** (see `ENVIRONMENT.md`):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv venv --python 3.10 && source .venv/bin/activate
   uv pip install -e ".[oxe,quant,libero,dev]"
   uv pip install "git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master"
   ```

2. **Authenticate with Hugging Face** (one-time, for PaliGemma):
   ```bash
   # 1. Open https://huggingface.co/google/paligemma-3b-pt-224 → Acknowledge license
   # 2. Locally:
   huggingface-cli login              # paste your read token
   ```

3. **Decide your disk profile and download** (see `DATA.md`):
   ```bash
   export DATA_ROOT=/data
   python scripts/download_data.py paper       # ≈2.2 TB, paper-grade
   # or `minimal` (~30 GB) to validate the pipeline first
   ```

4. **Set env vars permanently** (add to `~/.bashrc`):
   ```bash
   export DATA_ROOT=/data
   export HF_HOME=$DATA_ROOT/hf-cache
   export TFDS_DATA_DIR=$DATA_ROOT/oxe
   export LIBERO_DATA_DIR=$DATA_ROOT/libero
   export MUJOCO_GL=egl              # headless MuJoCo for LIBERO sim
   export TOKENIZERS_PARALLELISM=false
   ```

5. **Verify everything is healthy**:
   ```bash
   python scripts/verify_downloads.py
   pytest tests/ -v
   ```
   If both pass, you're ready.

---

## Phase 1 — Stage-1 pretraining (3–4 days on 8×A100)

Self-supervised LAM + Wψ training on the OXE mix. **This is the longest job and
the foundation for everything else.** Run it first, in the background.

```bash
NPROC=8 scripts/launch_ddp.sh stage1 --config configs/stage1_ddp.yaml
```

Checkpoint: `./runs/stage1_ddp/last.pt`  (≈2 GB)

What this produces: the LAM (cross-embodiment action manifold) and Wψ
(latent-space world model). These get loaded as the starting point of every
downstream experiment in Phases 2–5.

While Phase 1 is running, you can already do Phase 2 ablation prep (configs +
data) on a separate node.

---

## Phase 2 — Stage-2 imitation (1–2 days on 8×A100)

Adapts the VLM (PaliGemma + LoRA) to LIBERO and trains the S1/S2 systems via
imitation on LIBERO demonstrations.

```bash
NPROC=8 scripts/launch_ddp.sh stage2_paligemma \
    --config configs/stage2_paligemma.yaml \
    --stage1_ckpt runs/stage1_ddp/last.pt
```

Checkpoint: `./runs/stage2_paligemma/epoch049/{non_vlm.pt, vlm_lora/}`

---

## Phase 3 — Stage-3 RL fine-tuning (1 day on 8×A100)

PPO-with-CWMR-advantage on LIBERO sim.

```bash
NPROC=8 scripts/launch_ddp.sh stage3 \
    --config configs/stage3.yaml \
    --stage2_ckpt runs/stage2_paligemma/epoch049/non_vlm.pt
```

Checkpoint: `./runs/stage3/last.pt`

**This is your headline checkpoint** — used for the paper's main number.

---

## Phase 4 — Paper experiments (≈2 days on 1×A100, fully parallelizable)

See `tutorials/02_paper_experiments.md` for exact commands per experiment.
Master runner:

```bash
scripts/run_all_paper_experiments.sh runs/stage3/last.pt
```

This produces all numbers for paper Tables 1, 2, 3 and Figures 4, 5. Aggregate:

```bash
python scripts/aggregate_results.py --runs runs/eval/* \
    --out paper/tables/main_results.tex
```

---

## Phase 5 — Baseline comparisons (≈3 days total, runnable in parallel)

For each of the 6 baselines (OpenVLA / π0 / CogACT / HybridVLA / GR00T-N1 /
OpenVLA-OFT), `tutorials/03_baselines.md` shows:
  - the exact GitHub repo to clone
  - the LIBERO suite to evaluate on for a fair comparison
  - the per-method checkpoint to download (we never re-train baselines)
  - how to dump JSON in the same format as our `LiberoEvaluator`

Then `aggregate_results.py` will produce the unified comparison table.

---

## What to run if you have less than 8×A100

| GPUs | Recommended action |
|---|---|
| 1×A100 80GB | Run Stage-1 with `data.batch_size: 32`, `train.lr: 1.5e-4`; expect ~3 weeks. |
| 4×A100 40GB | Stage-1 fits with `batch_size: 32` per rank + FSDP for Stage-2. ~1 week. |
| 8×L40 | Use bf16 + `vlm.type: paligemma_8bit` to fit PaliGemma; performance ≈ A100. |
| Just inference | Skip Phases 1-3; download our published checkpoints (TBD) and start at Phase 4. |

---

## Failure recovery cheatsheet

| Symptom | Where to look |
|---|---|
| `OSError: gated repo` on PaliGemma | accept license on HF + `huggingface-cli login` |
| `gsutil: NotFoundException` | the dataset name is wrong — check `scripts/download_data.py --list` |
| MuJoCo `EGL` error during LIBERO eval | `export MUJOCO_GL=osmesa` (slower but no GPU needed) |
| NCCL hang on torchrun | check `NCCL_SOCKET_IFNAME` matches your network interface |
| OOM on Stage-2 | switch to `vlm.type: paligemma_4bit` + FSDP `cpu_offload: true` |
| Training loss is NaN at step 0 | `grad_clip` too high; halve it; check `seed` |
| LIBERO success rate is 0% after eval | likely loaded only the non-vlm.pt — also need to load `vlm_lora/` |
