#!/usr/bin/env bash
# Launchers for multi-GPU / multi-node MIRAGE-VLA training.
#
# Usage:
#   scripts/launch_ddp.sh stage1 [extra args...]
#   scripts/launch_ddp.sh stage2_paligemma [extra args...]
#   scripts/launch_ddp.sh stage3 [extra args...]
#
# Env vars:
#   NPROC          GPUs per node (default: nvidia-smi count)
#   NNODES         number of nodes (default: 1)
#   NODE_RANK      this node's rank, set per-node when NNODES > 1
#   MASTER_ADDR    rendezvous host (default: 127.0.0.1)
#   MASTER_PORT    rendezvous port (default: 29500)
#
# Example single-node 8-GPU Stage-1:
#   NPROC=8 scripts/launch_ddp.sh stage1 --config configs/stage1_ddp.yaml
#
# Example two-node 8x8 Stage-2 with PaliGemma + FSDP:
#   # Node 0:
#   NPROC=8 NNODES=2 NODE_RANK=0 MASTER_ADDR=node0 \
#     scripts/launch_ddp.sh stage2_paligemma \
#     --config configs/stage2_paligemma.yaml --stage1_ckpt /shared/runs/stage1/last.pt
#   # Node 1:
#   NPROC=8 NNODES=2 NODE_RANK=1 MASTER_ADDR=node0 \
#     scripts/launch_ddp.sh stage2_paligemma \
#     --config configs/stage2_paligemma.yaml --stage1_ckpt /shared/runs/stage1/last.pt
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <stage1|stage2|stage2_paligemma|stage3> [args...]" >&2
  exit 1
fi

STAGE=$1
shift

NPROC=${NPROC:-$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)}
NPROC=${NPROC:-1}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

case "$STAGE" in
  stage1)           SCRIPT="scripts/train_stage1.py"           ;;
  stage2)           SCRIPT="scripts/train_stage2.py"           ;;
  stage2_paligemma) SCRIPT="scripts/train_stage2_paligemma.py" ;;
  stage3)           SCRIPT="scripts/train_stage3.py"           ;;
  *) echo "Unknown stage '$STAGE'" >&2; exit 1 ;;
esac

# Performance knobs that we always want set for NCCL multi-node runs.
export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Increase NCCL bandwidth utilisation on InfiniBand setups.
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-^lo,docker}

echo "[launch] stage=$STAGE  nproc=$NPROC  nnodes=$NNODES  node_rank=$NODE_RANK  master=$MASTER_ADDR:$MASTER_PORT"
echo "[launch] script=$SCRIPT"
echo "[launch] extra args: $*"

torchrun \
  --nproc_per_node=$NPROC \
  --nnodes=$NNODES \
  --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  "$SCRIPT" "$@"
