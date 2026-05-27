# Tutorial 1 — First training run (minimal, ≈4 hours)

A single end-to-end pass through Stage 1 → Stage 2 → eval on a **single GPU**,
using only the minimal data profile (~30 GB).

The goal is not paper-grade numbers — it's to make sure every step actually
runs on your hardware before you commit days of compute to the real run.

---

## Step 1 — Confirm setup (5 min)

```bash
source .venv/bin/activate         # or `conda activate mirage`
python scripts/verify_downloads.py
pytest tests/ -v
```

Both must pass before proceeding. If `verify_downloads.py` reports missing
data, run `python scripts/download_data.py minimal`.

---

## Step 2 — Stage-1 toy pretraining (≈90 min on 1×A100)

Override the config to use only `viola` (~50k samples, fits in 90 min):

```bash
python scripts/train_stage1.py \
    --config configs/stage1.yaml \
    --output_dir runs/sanity/stage1 \
    train.epochs=2 \
    data.batch_size=64 \
    train.save_every=2000 \
    train.log_every=20
```

Watch the TensorBoard:
```bash
tensorboard --logdir runs/sanity/stage1/tb
```

You should see `loss/fm_loss` drop from ~5 to ~0.4 within 1000 steps. If it
stays flat at the initial value, something is wrong (most often: data not
properly placed under `$TFDS_DATA_DIR`).

---

## Step 3 — Stage-2 toy imitation (≈2 hours on 1×A100)

Stage 2 trains the S1/S2 systems via imitation on the LIBERO `libero_object`
suite. We use the **mock VLM** (not PaliGemma) for speed — Stage 2 with
PaliGemma alone takes 12+ hours on a single A100.

```bash
python scripts/train_stage2.py \
    --config configs/stage2.yaml \
    --stage1_ckpt runs/sanity/stage1/last.pt \
    --output_dir runs/sanity/stage2 \
    train.epochs=10 \
    data.batch_size=32
```

Expect: imitation L1 ~0.15 → ~0.03 over 10 epochs. CoT alignment loss should
also fall.

---

## Step 4 — Inference smoke test (30 sec)

```bash
python scripts/demo_inference.py \
    --ckpt runs/sanity/stage2/last.pt \
    --task "pick up the red cube" \
    --steps 50 \
    --verbose
```

You should see ~200 ticks/sec (the tri-rate loop running at its nominal 200 Hz)
and a handful of S2 replans logged.

---

## Step 5 — LIBERO mini evaluation (≈30 min)

We evaluate on `libero_object` with only 3 init states per task:

```bash
python scripts/eval_libero.py \
    --ckpt runs/sanity/stage2/last.pt \
    --suite libero_object \
    --real \
    --n_episodes 3 \
    --output_json runs/sanity/eval.json
```

Expected: success rate **somewhere** between 5% and 30%. The exact number does
not matter — this is to confirm the env actually runs and produces sensible
scores. (Paper-grade numbers come from Phase 1-3 of `00_master_workflow.md`.)

---

## Step 6 — Inspect

Open the dashboards:
- TensorBoard:   `tensorboard --logdir runs/sanity/`
- LIBERO videos: `ls runs/sanity/eval_videos/`  (if you passed `--render_dir`)

If you got this far, **your pipeline is healthy**. You can now confidently
launch the full Phase-1 run on the cluster.

---

## Common pitfalls

| Symptom | Fix |
|---|---|
| Stage-1 OOM on 1×A100 40GB | `data.batch_size=32 lam.hidden_dim=384` |
| Stage-2 OOM with PaliGemma | use `configs/stage2.yaml` (mock VLM) for sanity, then switch to `stage2_paligemma.yaml` only after Stage-1 succeeds |
| `viola` dataset not found | `python scripts/download_data.py oxe-viola` |
| LIBERO env render is black | `export MUJOCO_GL=egl` (or `osmesa` if no GPU) |
| `IndexError: tuple index out of range` in oxe_rlds | TFDS shards corrupted — re-download just that dataset |
