#!/usr/bin/env bash
# Run every paper experiment in sequence, starting from a Stage-3 checkpoint.
#
# Usage:
#   scripts/run_all_paper_experiments.sh runs/stage3/last.pt
#
# Produces JSON under runs/eval/ that aggregate_results.py turns into LaTeX.
# Each experiment is wrapped in `|| echo` so a failure in one doesn't block
# the others — check the summary at the end.

set -uo pipefail

CKPT=${1:-runs/stage3/last.pt}
EVAL=${EVAL_DIR:-runs/eval}
mkdir -p "$EVAL" "$EVAL/videos"

if [ ! -f "$CKPT" ]; then
    echo "Checkpoint not found: $CKPT" >&2
    echo "Run Phases 1-3 of tutorials/00_master_workflow.md first." >&2
    exit 1
fi

log() { echo "[$(date +%H:%M:%S)] $*"; }
run() { log "▶ $*"; eval "$*"; }

START=$(date +%s)

# ====================================================================
# E1 — LIBERO 4 suites, main table
# ====================================================================
log "=== E1: LIBERO 4 suites (Table 1) ==="
for suite in libero_spatial libero_object libero_goal libero_long; do
    run "python scripts/eval_libero.py \
        --ckpt $CKPT --suite $suite --real \
        --n_episodes 50 --max_steps 300 \
        --output_json $EVAL/main_${suite}.json" \
        || log "E1/$suite failed"
done

# ====================================================================
# E3 — SimplerEnv (skip if not installed)
# ====================================================================
if python -c "import simpler_env" 2>/dev/null; then
    log "=== E3: SimplerEnv Bridge + Fractal (Table 2) ==="
    for suite in bridge fractal; do
        run "python scripts/eval_simpler.py \
            --ckpt $CKPT --suite $suite --n_episodes 100 \
            --output_json $EVAL/simpler_${suite}.json" \
            || log "E3/$suite failed"
    done
else
    log "=== E3: SimplerEnv not installed, skipping (see tutorials/02 for setup) ==="
fi

# ====================================================================
# E4 — Cross-embodiment zero-shot (Table 4)
# ====================================================================
log "=== E4: Cross-embodiment zero-shot (Table 4) ==="
for emb in franka_7dof ur5_7dof aloha_14dof stretch; do
    run "python scripts/eval_libero.py \
        --ckpt $CKPT --suite libero_long --real \
        --embodiment $emb --n_episodes 30 \
        --output_json $EVAL/transfer_${emb}.json" \
        || log "E4/$emb failed"
done

# ====================================================================
# E5 — Ablations (Table 3)
# We assume per-ablation Stage-2 checkpoints exist under runs/ablations/<name>/
# ====================================================================
log "=== E5: Ablations (Table 3) ==="
for cfg in configs/ablations/*.yaml; do
    NAME=$(basename "$cfg" .yaml)
    ABL_CKPT="runs/ablations/${NAME}/last.pt"
    if [ ! -f "$ABL_CKPT" ]; then
        log "  $NAME: no ckpt at $ABL_CKPT (run scripts/run_ablations.sh first)"
        continue
    fi
    run "python scripts/eval_libero.py \
        --ckpt $ABL_CKPT --suite libero_long --real \
        --n_episodes 50 \
        --output_json $EVAL/ablation_${NAME}.json" \
        || log "E5/$NAME failed"
done

# ====================================================================
# E6 — Theorem 1 empirical bound (Fig. 4)
# ====================================================================
log "=== E6: Theorem 1 transfer-bound measurement (Fig. 4) ==="
for pair in "franka_7dof:ur5_7dof" "franka_7dof:aloha_14dof" "franka_7dof:stretch"; do
    SRC=${pair%:*}; TGT=${pair#*:}
    run "python scripts/measure_transfer_bound.py \
        --ckpt $CKPT --src $SRC --tgt $TGT \
        --n_trajectories 500 \
        --output_json $EVAL/transfer_bound_${SRC}_${TGT}.json" \
        || log "E6/${SRC}->${TGT} failed"
done

# ====================================================================
# E8 — Failure recovery demo (Fig. 6)
# ====================================================================
log "=== E8: Failure recovery demo (Fig. 6) ==="
run "python scripts/demo_failure_recovery.py \
    --ckpt $CKPT \
    --task 'pick up the cup and place it on the plate' \
    --perturbations move_target_after_2s,occlude_camera_after_4s \
    --save_video $EVAL/videos/fig6.mp4 \
    --save_trace $EVAL/fig6_trace.json" \
    || log "E8 failed"

# ====================================================================
# Aggregate
# ====================================================================
mkdir -p paper/tables
run "python scripts/aggregate_results.py \
    --runs $EVAL/*.json \
    --out paper/tables/"

ELAPSED=$(( $(date +%s) - START ))
log "=== All experiments done in $((ELAPSED / 60)) min ==="
log "Results: $EVAL/"
log "Tables : paper/tables/"

# Note on E2 and E7:
# E2 (CALVIN) and E7 (sample-complexity sweep) are intentionally NOT included
# here because they're too expensive to run as part of the regular flow.
# Run them manually per tutorials/02_paper_experiments.md once E1/E5 stabilise.
