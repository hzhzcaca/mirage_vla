#!/usr/bin/env bash
# Download data and model checkpoints for MIRAGE-VLA.
#
# Usage:
#   scripts/download_data.sh minimal            # ~30 GB  — quick sanity
#   scripts/download_data.sh paper              # ~2.2 TB — paper-grade
#   scripts/download_data.sh full               # ~5 TB   — OpenVLA/π0 corpus
#   scripts/download_data.sh <component> ...    # individual components
#
# Components: paligemma, libero, droid100, droid, calvin, simplerenv,
#             oxe-<dataset_name>, oxe-mix
#
# Env vars (export before running, or edit defaults below):
#   DATA_ROOT        root of large disk          (default: /data)
#   HF_HOME          HuggingFace cache           (default: $DATA_ROOT/hf-cache)
#   TFDS_DATA_DIR    where OXE shards land      (default: $DATA_ROOT/oxe)
#   LIBERO_DIR       where LIBERO demos land    (default: $DATA_ROOT/libero)
#
# Prerequisites:
#   - gsutil                       (Google Cloud SDK)
#   - huggingface_hub              (pip install huggingface_hub)
#   - huggingface-cli login        (with read token, after accepting PaliGemma license)

set -euo pipefail

DATA_ROOT=${DATA_ROOT:-/data}
HF_HOME=${HF_HOME:-$DATA_ROOT/hf-cache}
TFDS_DATA_DIR=${TFDS_DATA_DIR:-$DATA_ROOT/oxe}
LIBERO_DIR=${LIBERO_DIR:-$DATA_ROOT/libero}
DROID_DIR=${DROID_DIR:-$DATA_ROOT/droid}
DROID100_DIR=${DROID100_DIR:-$DATA_ROOT/droid_100}
CALVIN_DIR=${CALVIN_DIR:-$DATA_ROOT/calvin}

mkdir -p "$HF_HOME" "$TFDS_DATA_DIR" "$LIBERO_DIR"

GS_OXE="gs://gresearch/robotics"

log() { echo "[$(date +%H:%M:%S)] $*"; }

# ----- toolchain checks ----------------------------------------------------
check_tools() {
    for t in gsutil; do
        command -v $t >/dev/null 2>&1 || { echo "missing tool: $t"; exit 2; }
    done
    command -v huggingface-cli >/dev/null 2>&1 \
        || { echo "missing tool: huggingface-cli (pip install huggingface_hub)"; exit 2; }
}

# ----- components ----------------------------------------------------------
dl_paligemma() {
    log "Downloading PaliGemma-3B-pt-224 to $HF_HOME (≈6 GB)"
    huggingface-cli download google/paligemma-3b-pt-224 \
        --local-dir "$HF_HOME/paligemma-3b-pt-224" \
        --local-dir-use-symlinks False
}

dl_libero() {
    log "Installing LIBERO + downloading demonstrations to $LIBERO_DIR (≈10 GB)"
    pip install "robosuite==1.4.1"
    pip install "git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master"
    if [ ! -d /tmp/libero_repo ]; then
        git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /tmp/libero_repo
    fi
    cd /tmp/libero_repo
    python benchmark_scripts/download_libero_datasets.py \
        --use-huggingface --save-dir "$LIBERO_DIR"
    cd - >/dev/null
}

dl_droid100() {
    log "Downloading DROID-100 to $DROID100_DIR (≈2 GB)"
    mkdir -p "$DROID100_DIR"
    gsutil -m cp -r "$GS_OXE/droid_100" "$DROID100_DIR/.."
}

dl_droid() {
    log "Downloading full DROID to $DROID_DIR (≈1.7 TB)"
    mkdir -p "$DROID_DIR"
    gsutil -m cp -r "$GS_OXE/droid" "$DROID_DIR/.."
}

dl_calvin() {
    log "Cloning CALVIN repo + downloading ABCD-D to $CALVIN_DIR (≈600 GB)"
    if [ ! -d "$CALVIN_DIR/code" ]; then
        git clone --recurse-submodules https://github.com/mees/calvin.git "$CALVIN_DIR/code"
    fi
    cd "$CALVIN_DIR/code/dataset"
    sh download_data.sh ABCD
    cd - >/dev/null
}

dl_simplerenv() {
    log "Cloning SimplerEnv to /opt/simpler_env (≈2 GB)"
    if [ ! -d /opt/simpler_env ]; then
        git clone https://github.com/simpler-env/SimplerEnv.git /opt/simpler_env
    fi
    pip install -e /opt/simpler_env
}

dl_oxe_one() {
    local ds=$1
    log "Downloading OXE: $ds → $TFDS_DATA_DIR/$ds"
    if [ -d "$TFDS_DATA_DIR/$ds" ]; then
        log "  already present, skipping"
        return 0
    fi
    gsutil -m cp -r "$GS_OXE/$ds" "$TFDS_DATA_DIR/"
}

# The 7 datasets that form the paper-grade default pretraining mix.
PAPER_MIX=(
    "viola"                                                # 2 GB — pull first to verify
    "jaco_play"                                            # 1 GB
    "bridge_dataset"                                       # 387 GB
    "fractal20220817_data"                                 # 110 GB
    "taco_play"                                            # 47 GB
    "berkeley_autolab_ur5"                                 # 76 GB
    "stanford_hydra_dataset_converted_externally_to_rlds"  # 72 GB
)

# The additional datasets for the FULL OpenVLA-style corpus.
FULL_EXTRAS=(
    "austin_buds_dataset_converted_externally_to_rlds"     # 1.5 GB
    "austin_sirius_dataset_converted_externally_to_rlds"   # 6 GB
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds" # 50 GB
    "berkeley_fanuc_manipulation"                          # 8 GB
    "utokyo_xarm_bimanual_converted_externally_to_rlds"    # 0.2 GB
    "cmu_stretch"                                          # 0.7 GB
    "kuka"                                                 # 778 GB — biggest
)

dl_oxe_paper_mix() {
    for ds in "${PAPER_MIX[@]}"; do
        dl_oxe_one "$ds"
    done
}

dl_oxe_full_extras() {
    for ds in "${FULL_EXTRAS[@]}"; do
        dl_oxe_one "$ds"
    done
}

# ----- profiles ------------------------------------------------------------
profile_minimal() {
    log "==== profile: MINIMAL (~30 GB) ===="
    dl_paligemma
    dl_libero
    dl_droid100
    dl_oxe_one "viola"
}

profile_paper() {
    log "==== profile: PAPER-GRADE (~2.2 TB) ===="
    dl_paligemma
    dl_libero
    dl_oxe_paper_mix
}

profile_full() {
    log "==== profile: FULL (~5 TB) ===="
    profile_paper
    dl_oxe_full_extras
    dl_droid
}

# ----- main ---------------------------------------------------------------
main() {
    if [ $# -lt 1 ]; then
        echo "Usage: $0 <minimal|paper|full|component_name>" >&2
        exit 1
    fi
    check_tools
    log "DATA_ROOT=$DATA_ROOT"
    log "HF_HOME=$HF_HOME"
    log "TFDS_DATA_DIR=$TFDS_DATA_DIR"
    log "LIBERO_DIR=$LIBERO_DIR"
    log ""

    case "$1" in
        minimal)    profile_minimal ;;
        paper)      profile_paper ;;
        full)       profile_full ;;
        paligemma)  dl_paligemma ;;
        libero)     dl_libero ;;
        droid100)   dl_droid100 ;;
        droid)      dl_droid ;;
        calvin)     dl_calvin ;;
        simplerenv) dl_simplerenv ;;
        oxe-mix)    dl_oxe_paper_mix ;;
        oxe-*)      dl_oxe_one "${1#oxe-}" ;;
        *)
            echo "Unknown target: $1" >&2
            echo "Valid: minimal|paper|full|paligemma|libero|droid100|droid|calvin|simplerenv|oxe-mix|oxe-<dataset_name>" >&2
            exit 1
            ;;
    esac

    log ""
    log "==== Done. Final disk usage:"
    du -sh "$DATA_ROOT"/* 2>/dev/null | sort -h | tail -20
    log ""
    log "Don't forget to set in your shell rc:"
    log "  export HF_HOME=$HF_HOME"
    log "  export TFDS_DATA_DIR=$TFDS_DATA_DIR"
    log "  export LIBERO_DATA_DIR=$LIBERO_DIR"
}

main "$@"
