#!/usr/bin/env bash
# Train the 7 ablation runs from one shared Stage-1 checkpoint.
#
# Usage:
#   scripts/run_ablations.sh runs/stage1_ddp/last.pt
#
# Each ablation is trained for fewer epochs than the main run since we only
# need them to fully converge for fair comparison on LIBERO-Long.

set -uo pipefail

STAGE1_CKPT=${1:-runs/stage1_ddp/last.pt}
ABL_EPOCHS=${ABL_EPOCHS:-20}
NPROC=${NPROC:-8}

if [ ! -f "$STAGE1_CKPT" ]; then
    echo "Stage-1 checkpoint not found: $STAGE1_CKPT" >&2
    exit 1
fi

log() { echo "[$(date +%H:%M:%S)] $*"; }

mkdir -p runs/ablations

for cfg in configs/ablations/*.yaml; do
    NAME=$(basename "$cfg" .yaml)
    OUT=runs/ablations/$NAME
    if [ -f "$OUT/last.pt" ]; then
        log "$NAME: already trained (ckpt exists), skipping. Delete $OUT to rerun."
        continue
    fi
    log "==== Training ablation $NAME ===="
    NPROC=$NPROC scripts/launch_ddp.sh stage2_paligemma \
        --config "$cfg" \
        --stage1_ckpt "$STAGE1_CKPT" \
        --output_dir "$OUT" \
        train.epochs=$ABL_EPOCHS \
        || log "$NAME training failed; continuing"
done

log "All ablations done. Next: scripts/run_all_paper_experiments.sh (E5 will pick these up)."
