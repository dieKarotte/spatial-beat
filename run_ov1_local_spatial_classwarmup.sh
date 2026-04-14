#!/usr/bin/env bash
set -euo pipefail

# Two-stage ov1 local_spatial class warmup experiment:
#   stage 1: class-dominant warmup with top-2 trunk layers unfrozen
#   stage 2: spatial-focused finetune with trunk re-frozen
#
# Override with env vars, for example:
#   GPUS=8 BATCH_SIZE=8 CLASS_EPOCHS=12 SPATIAL_EPOCHS=20 ./run_ov1_local_spatial_classwarmup.sh

GPUS="${GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
CLASS_EPOCHS="${CLASS_EPOCHS:-12}"
SPATIAL_EPOCHS="${SPATIAL_EPOCHS:-20}"
CLASS_LR="${CLASS_LR:-5e-5}"
SPATIAL_LR="${SPATIAL_LR:-3e-5}"
RUN_ROOT="${RUN_ROOT:-checkpoints/spatial_beats_ov1_local_spatial_classwarmup_exp}"

CLASS_DIR="${RUN_ROOT}/01_classwarmup"
SPATIAL_DIR="${RUN_ROOT}/02_spatial"

echo "[OV1 LocalSpatial ClassWarmup] Stage 1: class warmup -> ${CLASS_DIR}"
torchrun --nproc_per_node="${GPUS}" --master-port="${MASTER_PORT:-29520}" train_spatial_beats.py \
  --preset ov1_local_spatial_classwarmup \
  --output-dir "${CLASS_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-epochs "${CLASS_EPOCHS}" \
  --learning-rate "${CLASS_LR}"

echo "[OV1 LocalSpatial ClassWarmup] Stage 2: spatial finetune -> ${SPATIAL_DIR}"
torchrun --nproc_per_node="${GPUS}" --master-port="${MASTER_PORT:-29520}" train_spatial_beats.py \
  --preset ov1_local_spatial_spatial \
  --resume "${CLASS_DIR}/best.pt" \
  --output-dir "${SPATIAL_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-epochs "${SPATIAL_EPOCHS}" \
  --learning-rate "${SPATIAL_LR}" \
  --no-resume-optimizer \
  --reset-epoch-on-resume \
  --reset-best-on-resume

echo "[OV1 LocalSpatial ClassWarmup] Done. Inspect:"
echo "  ${CLASS_DIR}/val_predictions"
echo "  ${SPATIAL_DIR}/val_predictions"
