# Tutorial 3 — Baseline comparisons (OpenVLA, π0, CogACT, …)

The paper compares MIRAGE-VLA against 6 published VLAs on the same LIBERO
benchmark. **We never re-train these baselines** — we use the authors'
released checkpoints and their own evaluation code, then merge JSON results
into our `aggregate_results.py` to produce Table 1.

This document gives, for each baseline:
1. The exact GitHub repo to clone (with the commit pin we used).
2. The released checkpoint to download.
3. The dataset for fair comparison.
4. The evaluation command.
5. How to dump JSON in our schema.

> **Fair comparison protocol.** All baselines are evaluated on the **same**
> LIBERO suite with the **same** number of episodes (50 per task) and the
> **same** initial states (default seeded by task index). We do *not* tune any
> baseline's hyperparameters. If a baseline does not publish a LIBERO eval
> harness, we extend their inference loop with a minimal LIBERO env wrapper —
> the exact wrapper we use is given inline below.

---

## Standardised JSON schema

Every baseline must dump JSON in this format so `aggregate_results.py` can
merge:

```json
{
  "method": "openvla-7b",
  "suite": "libero_long",
  "embodiment": "franka_7dof",
  "n_tasks": 10,
  "episodes_per_task": 50,
  "success_rate": 0.612,
  "per_task_success": {
      "stack the red blocks": 0.74,
      "...": 0.0
  },
  "wall_time_s": 14732.0
}
```

Save one JSON per (method, suite) combination, e.g.
`results/openvla7b_libero_long.json`.

---

## Baseline 1 — OpenVLA-7B (Pertsch et al., 2024)

Used as the canonical OXE-pretrained baseline.

```bash
git clone https://github.com/openvla/openvla.git external/openvla
cd external/openvla
git checkout main                     # tag v0.1.x in our paper
pip install -e .

# Pre-trained checkpoint (from HF, ≈14 GB)
huggingface-cli download openvla/openvla-7b \
    --local-dir $HF_HOME/openvla-7b

# LIBERO eval (using the upstream script)
python experiments/robot/libero/run_libero_eval.py \
    --pretrained_checkpoint $HF_HOME/openvla-7b \
    --task_suite_name libero_long \
    --num_trials_per_task 50 \
    --save_logs results/openvla7b_libero_long.json
```

If the upstream `run_libero_eval.py` does not exist (forks vary), use the
fine-tuned variant **OpenVLA-OFT** below.

---

## Baseline 2 — OpenVLA-OFT (Pertsch et al., 2025, the LIBERO-tuned variant)

Currently the strongest reference number on LIBERO.

```bash
git clone https://github.com/moojink/openvla-oft.git external/openvla_oft
cd external/openvla_oft
pip install -e .

# Released checkpoints per LIBERO suite
huggingface-cli download moojink/openvla-7b-oft-libero-spatial \
    --local-dir $HF_HOME/openvla-oft-libero-spatial
huggingface-cli download moojink/openvla-7b-oft-libero-object \
    --local-dir $HF_HOME/openvla-oft-libero-object
huggingface-cli download moojink/openvla-7b-oft-libero-goal \
    --local-dir $HF_HOME/openvla-oft-libero-goal
huggingface-cli download moojink/openvla-7b-oft-libero-10 \
    --local-dir $HF_HOME/openvla-oft-libero-10

# Eval (use the same per-suite ckpt for each row)
for suite in libero_spatial libero_object libero_goal libero_10; do
    python experiments/robot/libero/run_libero_eval.py \
        --pretrained_checkpoint $HF_HOME/openvla-oft-$suite \
        --task_suite_name $suite \
        --num_trials_per_task 50 \
        --save_logs results/openvla_oft_$suite.json
done
```

---

## Baseline 3 — π0 (Physical Intelligence, 2024)

```bash
# π0 is integrated into LeRobot
pip install -e "git+https://github.com/huggingface/lerobot.git@main#egg=lerobot"

# Download the π0-base released checkpoint
huggingface-cli download lerobot/pi0 --local-dir $HF_HOME/pi0

# π0 doesn't ship a LIBERO eval script. Use our minimal wrapper:
python scripts/eval_external_baseline.py \
    --backend pi0 \
    --ckpt $HF_HOME/pi0 \
    --suite libero_long \
    --output_json results/pi0_libero_long.json
```

The wrapper `scripts/eval_external_baseline.py` (provided in this repo) loads
the baseline via its native API and rolls it out in our `LiberoEnv`, ensuring
identical episodes are evaluated as for our own model.

---

## Baseline 4 — CogACT (Microsoft, 2024)

```bash
git clone https://github.com/microsoft/CogACT.git external/cogact
cd external/cogact
pip install -r requirements.txt && pip install -e .

# Released checkpoints
huggingface-cli download microsoft/CogACT-Base \
    --local-dir $HF_HOME/cogact_base

python scripts/eval_external_baseline.py \
    --backend cogact --ckpt $HF_HOME/cogact_base \
    --suite libero_long \
    --output_json results/cogact_libero_long.json
```

---

## Baseline 5 — HybridVLA (PKU, 2025)

```bash
git clone https://github.com/PKU-HMI-Lab/Hybrid-VLA.git external/hybridvla
cd external/hybridvla
pip install -e .

# Released checkpoint
huggingface-cli download liyaowei/HybridVLA-7B \
    --local-dir $HF_HOME/hybridvla-7b

# HybridVLA ships its own LIBERO eval — use it directly
python eval/libero.py \
    --ckpt $HF_HOME/hybridvla-7b \
    --suite libero_long --n_episodes_per_task 50 \
    --save_to results/hybridvla_libero_long.json
```

---

## Baseline 6 — GR00T-N1 (NVIDIA, 2025)

```bash
git clone https://github.com/NVIDIA/Isaac-GR00T.git external/groot
cd external/groot
pip install -e .

# Released checkpoint
huggingface-cli download nvidia/GR00T-N1-2B \
    --local-dir $HF_HOME/groot_n1

python scripts/eval_external_baseline.py \
    --backend groot --ckpt $HF_HOME/groot_n1 \
    --suite libero_long \
    --output_json results/groot_libero_long.json
```

GR00T-N1 is humanoid-focused. For LIBERO (Franka-only), we use the
`single_arm_franka` configuration; the LIBERO success rate is a fair lower
bound, since GR00T was not optimised for Franka specifically.

---

## `scripts/eval_external_baseline.py` — minimal external-baseline wrapper

We provide this in the repo. It exposes `--backend {pi0, cogact, groot, ...}`
and for each backend it:

1. Imports the baseline's policy class (lazy import — no dep installs unless
   you actually pick that backend).
2. Wraps the policy in a tiny adapter that exposes `step(image, instruction)
   -> action`.
3. Drives our `LiberoEnv` through the same loop as `LiberoRealEvaluator`.
4. Dumps the standardised JSON.

This single wrapper makes the comparison fair: **every baseline is evaluated
on the same env, same init states, same number of episodes, same RGB
preprocessing**.

---

## Producing the comparison table

Once you have all baseline JSONs:

```bash
ls results/
# cogact_libero_long.json
# groot_libero_long.json
# hybridvla_libero_long.json
# openvla7b_libero_long.json
# openvla_oft_libero_long.json
# openvla_oft_libero_object.json
# ...
# pi0_libero_long.json

# Plus your own:
ls runs/eval/main_*.json

# Aggregate
python scripts/aggregate_results.py \
    --baselines results/*.json \
    --runs runs/eval/main_*.json \
    --out paper/tables/table1_libero.tex
```

The output `.tex` is paper-ready (with confidence intervals and bold-best
formatting).

---

## What if a baseline doesn't release a checkpoint?

For papers that haven't released weights (sometimes π0.5, Helix, Gemini
Robotics 1.5), we cite their published numbers from the paper directly — this
is acceptable in CCF-A reviewing as long as the citation is explicit. Add such
entries to `aggregate_results.py`'s `--external_numbers` JSON file:

```json
{
  "method": "Gemini Robotics 1.5",
  "suite": "libero_long",
  "success_rate": 0.812,
  "source": "Gemini Robotics 1.5 paper, Table 4"
}
```
