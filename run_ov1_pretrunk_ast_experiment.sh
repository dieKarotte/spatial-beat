#!/usr/bin/env bash
set -euo pipefail

# BAT / Spatial-AST-style ov1 probe:
#   optional phase 0: strict W-only class probe
#   stage 1: class-only warmup with task tokens inside the BEATs trunk
#   stage 2: distance / azimuth / elevation CE supervision with class retained
#
# Defaults are intentionally conservative. Override with env vars, for example:
#   GPUS=4 BATCH_SIZE=8 CLASS_EPOCHS=8 SPATIAL_EPOCHS=12 ./run_ov1_pretrunk_ast_experiment.sh

GPUS="${GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
CLASS_EPOCHS="${CLASS_EPOCHS:-8}"
SPATIAL_EPOCHS="${SPATIAL_EPOCHS:-12}"
RUN_PHASE0="${RUN_PHASE0:-0}"
PHASE0_EPOCHS="${PHASE0_EPOCHS:-2}"
CLASS_LR="${CLASS_LR:-5e-5}"
SPATIAL_LR="${SPATIAL_LR:-3e-5}"
PHASE0_LR="${PHASE0_LR:-1e-4}"
RUN_ROOT="${RUN_ROOT:-checkpoints/spatial_beats_ov1_pretrunk_ast}"

PHASE0_DIR="${RUN_ROOT}/00_phase0_wonly_class"
CLASS_DIR="${RUN_ROOT}/01_class"
SPATIAL_DIR="${RUN_ROOT}/02_spatial"

if [[ "${RUN_PHASE0}" == "1" ]]; then
  echo "[OV1 PreTrunk AST] Phase 0: W-only class probe -> ${PHASE0_DIR}"
  torchrun --nproc_per_node="${GPUS}" --master-port="${MASTER_PORT:-29518}" train_spatial_beats.py \
    --preset ov1_pretrunk_ast_phase0 \
    --output-dir "${PHASE0_DIR}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --num-epochs "${PHASE0_EPOCHS}" \
    --learning-rate "${PHASE0_LR}"
fi

echo "[OV1 PreTrunk AST] Stage 1: class warmup -> ${CLASS_DIR}"
torchrun --nproc_per_node="${GPUS}" --master-port="${MASTER_PORT:-29518}" train_spatial_beats.py \
  --preset ov1_pretrunk_ast_class \
  --output-dir "${CLASS_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-epochs "${CLASS_EPOCHS}" \
  --learning-rate "${CLASS_LR}"

echo "[OV1 PreTrunk AST] Stage 2: spatial CE finetune -> ${SPATIAL_DIR}"
torchrun --nproc_per_node="${GPUS}" --master-port="${MASTER_PORT:-29518}" train_spatial_beats.py \
  --preset ov1_pretrunk_ast_spatial \
  --resume "${CLASS_DIR}/best.pt" \
  --output-dir "${SPATIAL_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-epochs "${SPATIAL_EPOCHS}" \
  --learning-rate "${SPATIAL_LR}" \
  --no-resume-optimizer \
  --reset-epoch-on-resume \
  --reset-best-on-resume

echo "[OV1 PreTrunk AST] Done. Inspect:"
echo "  ${PHASE0_DIR}/val_predictions"
echo "  ${CLASS_DIR}/val_predictions"
echo "  ${SPATIAL_DIR}/val_predictions"
