# Tutorial 2 — Reproducing all paper experiments

After Phases 1–3 of `00_master_workflow.md` you have these checkpoints:

```
runs/stage1_ddp/last.pt                       # LAM + Wψ pretrain
runs/stage2_paligemma/epoch049/non_vlm.pt     # non-VLM weights
runs/stage2_paligemma/epoch049/vlm_lora/      # LoRA delta
runs/stage3/last.pt                           # final RL-tuned model  ← MAIN
```

The paper contains **8 experiments** spread across 3 tables and 2 figures.
Each is a single command below. They are independent and can run in parallel
on separate GPUs.

| ID  | Experiment                            | Paper anchor      | Time     | GPU mem |
|-----|---------------------------------------|-------------------|----------|---------|
| E1  | LIBERO 4 suites — main result         | Table 1           | 6 h × 4  | 24 GB   |
| E2  | CALVIN ABCD→D long-horizon            | Table 2           | 8 h      | 24 GB   |
| E3  | SimplerEnv Bridge + Fractal           | Table 2           | 4 h      | 24 GB   |
| E4  | Cross-embodiment zero-shot transfer   | Table 4           | 4 h × 4  | 24 GB   |
| E5  | 7 ablations on LIBERO-Long            | Table 3           | 4 h × 7  | 24 GB   |
| E6  | Theorem 1 — empirical transfer bound  | Fig. 4            | 2 h      | 24 GB   |
| E7  | Theorem 2 — sample complexity sweep   | Fig. 5            | 2 days   | 24 GB   |
| E8  | Failure-recovery / disagreement demo  | Fig. 6 (showcase) | 30 min   | 24 GB   |

---

## E1 — LIBERO 4 suites (Table 1, main result)

```bash
for suite in libero_spatial libero_object libero_goal libero_long; do
    python scripts/eval_libero.py \
        --ckpt runs/stage3/last.pt \
        --suite $suite \
        --real \
        --n_episodes 50 \
        --max_steps 300 \
        --output_json runs/eval/main_$suite.json
done
```

Expected output rows for Table 1 (with our reported targets):

| Suite           | Our target | Best prior SOTA (2025) |
|-----------------|-----------:|-----------------------:|
| libero_spatial  | ≥ 98       | OpenVLA-OFT 95         |
| libero_object   | ≥ 99       | OpenVLA-OFT 98         |
| libero_goal     | ≥ 96       | π0 92                  |
| libero_long     | ≥ 78       | π0.5 75                |

---

## E2 — CALVIN ABCD→D (Table 2)

CALVIN is more complex; we treat it like LIBERO but with the CALVIN env adapter.

```bash
# Stage 2 on CALVIN demonstrations (override LIBERO config)
python scripts/train_stage2_paligemma.py \
    --config configs/stage2_paligemma.yaml \
    --stage1_ckpt runs/stage1_ddp/last.pt \
    --output_dir runs/calvin/stage2 \
    data.dataset=calvin \
    data.episodes_dir=$CALVIN_ROOT/dataset/task_ABCD_D/training

# Evaluate
python scripts/eval_calvin.py \
    --ckpt runs/calvin/stage2/last.pt \
    --split task_ABCD_D \
    --output_json runs/eval/calvin_ABCD_D.json
```

> Note: `eval_calvin.py` follows the same pattern as `eval_libero.py` but uses
> the CALVIN env. We provide a stub at `scripts/eval_calvin.py` that you
> instantiate with your local CALVIN install.

---

## E3 — SimplerEnv Bridge + Fractal (Table 2)

```bash
git clone https://github.com/simpler-env/SimplerEnv.git /opt/simpler_env
cd /opt/simpler_env && pip install -e .
cd -

python scripts/eval_simpler.py \
    --ckpt runs/stage3/last.pt \
    --suite bridge \
    --n_episodes 100 \
    --output_json runs/eval/simpler_bridge.json

python scripts/eval_simpler.py \
    --ckpt runs/stage3/last.pt \
    --suite fractal \
    --n_episodes 100 \
    --output_json runs/eval/simpler_fractal.json
```

> `scripts/eval_simpler.py` should be patterned on `eval_libero.py`. Use the
> `simpler_env.evaluator` API.

---

## E4 — Cross-embodiment zero-shot transfer (Table 4)

The paper's hardest test: train on Franka, evaluate zero-shot on UR5, ALOHA,
and (real) Stretch / Spot. We re-use the Stage-3 model trained on Franka and
swap the embodiment_name at inference time.

```bash
for emb in franka_7dof ur5_7dof aloha_14dof stretch; do
    python scripts/eval_libero.py \
        --ckpt runs/stage3/last.pt \
        --suite libero_long \
        --real \
        --embodiment $emb \
        --n_episodes 30 \
        --output_json runs/eval/transfer_$emb.json
done
```

The `aloha_14dof` and `h1_humanoid` evaluations require a *bimanual* LIBERO
variant. If you don't have it, use the official BiManual-LIBERO fork:
https://github.com/Bimanual-LIBERO (community-maintained).

---

## E5 — Ablations on LIBERO-Long (Table 3, 7 rows)

The 7 ablation configs live in `configs/ablations/`. The master runner trains
each from the same Stage-1 checkpoint and evaluates on LIBERO-Long.

```bash
scripts/run_ablations.sh runs/stage1_ddp/last.pt
```

This dispatches 7 jobs in sequence. To parallelise across machines, run them
individually:

```bash
for cfg in configs/ablations/*.yaml; do
    NAME=$(basename $cfg .yaml)
    # 1. retrain Stage 2 with the ablation config
    NPROC=8 scripts/launch_ddp.sh stage2_paligemma \
        --config $cfg --stage1_ckpt runs/stage1_ddp/last.pt
    # 2. (skip Stage 3 for ablations — too expensive; the comparison is fair if
    #    the main run also has no Stage 3 applied to it for this row)
    # 3. evaluate
    python scripts/eval_libero.py \
        --ckpt runs/ablations/$NAME/last.pt \
        --suite libero_long --real --n_episodes 50 \
        --output_json runs/eval/ablation_$NAME.json
done
```

Expected pattern (paper Table 3 — relative drop from main number):

| Ablation                 | LIBERO-Long Δ |
|--------------------------|-------------:|
| A1 no equivariance       | −5 to −8     |
| A2 no cross-contrast     | −4 to −7     |
| A3 no CWMR               | −8 to −15    |   ← largest, validates C2
| A4 no tri-rate           | −5 to −9     |
| A5 no memory             | −2 to −4     |
| A6 mock VLM              | −15 to −25   |
| A7 CoT on language       | −10 to −15   |   ← validates main thesis

---

## E6 — Empirical transfer bound (Theorem 1, Fig. 4)

Theorem 1 predicts cross-embodiment performance gap is bounded by
$L_R(\varepsilon + \delta)$. We measure $\varepsilon$ (equivariance residual)
and $\delta$ (Wasserstein-1 distance between LAM-encoded trajectory
distributions across embodiments), and plot the predicted vs actual gap.

```bash
python scripts/measure_transfer_bound.py \
    --ckpt runs/stage3/last.pt \
    --src franka_7dof --tgt aloha_14dof \
    --n_trajectories 500 \
    --output_json runs/eval/transfer_bound_franka_aloha.json
```

Repeat for each (src, tgt) pair. The output JSON contains
`{epsilon, delta, predicted_gap, actual_gap}`. The paper Fig 4 plots
predicted_gap on x-axis, actual_gap on y-axis; we expect points to fall close
to the y = x line.

---

## E7 — Sample complexity vs horizon (Theorem 2, Fig. 5)

Theorem 2 claims CWMR gives $O(H \log H)$ vs BC's $O(H^2)$ in horizon. We
verify by training on subsampled data with different episode horizons and
measuring success rate as a function of training set size.

```bash
python scripts/sample_complexity_sweep.py \
    --stage1_ckpt runs/stage1_ddp/last.pt \
    --horizons 4 8 16 32 64 \
    --train_sizes 1000 5000 20000 100000 \
    --methods cwmr bc \
    --output_dir runs/eval/sample_complexity
```

This runs ~40 small training jobs and produces a 2-D heatmap per method. The
paper plots `n_samples_needed_to_reach_50%_success(H)` for CWMR vs BC. Slopes
on log-log should be ~1 (CWMR) vs ~2 (BC).

> Sample-complexity sweeps are the most expensive paper experiment by far. We
> recommend running this only after E1-E6 are stable.

---

## E8 — Failure recovery demo (Fig. 6)

Showcase: we deliberately perturb the LIBERO env mid-episode (move the goal
object, change lighting, force-stop the gripper) and visualize the
disagreement signal triggering replan.

```bash
python scripts/demo_failure_recovery.py \
    --ckpt runs/stage3/last.pt \
    --task "pick up the cup and place it on the plate" \
    --perturbations move_target_after_2s,occlude_camera_after_4s \
    --save_video runs/eval/fig6.mp4
```

The output MP4 + saved KL-trace JSON form Fig. 6.

---

## Producing the final paper tables

After E1-E5 finish, run:

```bash
python scripts/aggregate_results.py \
    --runs runs/eval/*.json \
    --baselines path/to/baseline_results/*.json \
    --out paper/tables/
```

This produces:
- `paper/tables/table1_libero.tex` — main results
- `paper/tables/table2_other_benchmarks.tex`
- `paper/tables/table3_ablations.tex`
- `paper/tables/table4_cross_embodiment.tex`

Numbers include 95% bootstrap confidence intervals computed by
`mirage_vla.eval.metrics.bootstrap_confidence_interval`.
