#!/usr/bin/env bash
set -euo pipefail

# ov123 local-spatial + per-class ACCDOA head (Route C).
# Warm-starts from an existing ov1 local_spatial checkpoint, then learns
# per-frame per-class Activity-Coupled Cartesian DoA vectors plus a
# per-class distance regressor. No Hungarian matching is needed because
# ov2/ov3 have zero same-class overlap in the same frame.
#
# Override from shell, for example:
#   GPUS=8 BATCH_SIZE=8 RUN_ROOT=checkpoints/my_run ./run_ov123_local_spatial_accdoa.sh

GPUS="${GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-24}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"

OV1_MANIFEST="${OV1_MANIFEST:-/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov1_foa.jsonl}"
OV2_MANIFEST="${OV2_MANIFEST:-/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov2_foa.jsonl}"
OV3_MANIFEST="${OV3_MANIFEST:-/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov3_foa.jsonl}"

INIT_CKPT="${INIT_CKPT:-checkpoints/spatial_beats_ov1_local_spatial_run1/best.pt}"
RUN_ROOT="${RUN_ROOT:-checkpoints/spatial_beats_ov123_local_spatial_accdoa}"

mkdir -p "${RUN_ROOT}"

echo "[ov123 local_spatial accdoa] init=${INIT_CKPT} -> ${RUN_ROOT}"
torchrun --nproc_per_node="${GPUS}" train_spatial_beats.py \
  --preset ov123_local_spatial_accdoa \
  --output-dir "${RUN_ROOT}" \
  --init-from-spatial-ckpt "${INIT_CKPT}" \
  --ov1-manifest "${OV1_MANIFEST}" \
  --ov2-manifest "${OV2_MANIFEST}" \
  --ov3-manifest "${OV3_MANIFEST}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-epochs "${NUM_EPOCHS}" \
  --learning-rate "${LEARNING_RATE}" \
  --distributed \
  --ddp-find-unused-parameters

echo "[Done] ${RUN_ROOT}/best.pt"
