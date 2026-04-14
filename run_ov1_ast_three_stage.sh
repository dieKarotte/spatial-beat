#!/usr/bin/env bash
set -euo pipefail

# Three-stage ov1 mono-AST training recipe:
#   1) class warmup: learn the 65-way source classifier on top of frozen BEATs
#   2) spatial-first: push direction/distance hard after class head is initialized
#   3) balanced: recover classification while preserving spatial localization
#
# Override knobs from the shell, for example:
#   GPUS=8 BATCH_SIZE=16 RUN_ROOT=checkpoints/my_run ./run_ov1_ast_three_stage.sh

GPUS="${GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
OV1_MANIFEST="${OV1_MANIFEST:-/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov1_foa.jsonl}"
RUN_ROOT="${RUN_ROOT:-checkpoints/spatial_beats_ov1_ast_three_stage}"

CLASS_EPOCHS="${CLASS_EPOCHS:-8}"
SPATIAL_EPOCHS="${SPATIAL_EPOCHS:-12}"
BALANCED_EPOCHS="${BALANCED_EPOCHS:-10}"

CLASS_LR="${CLASS_LR:-5e-5}"
SPATIAL_LR="${SPATIAL_LR:-5e-5}"
BALANCED_LR="${BALANCED_LR:-3e-5}"

CLASS_DIR="${RUN_ROOT}/01_classwarmup"
SPATIAL_DIR="${RUN_ROOT}/02_spatialfirst"
BALANCED_DIR="${RUN_ROOT}/03_balanced"

COMMON_ARGS=(
  --ov1-manifest "${OV1_MANIFEST}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --max-clip-duration-seconds 20.0
  --crop-mode start
)

mkdir -p "${RUN_ROOT}"

echo "[Stage 1/3] class warmup -> ${CLASS_DIR}"
torchrun --nproc_per_node="${GPUS}" train_spatial_beats.py \
  --preset ov1_ast_classwarmup \
  --output-dir "${CLASS_DIR}" \
  --num-epochs "${CLASS_EPOCHS}" \
  --learning-rate "${CLASS_LR}" \
  "${COMMON_ARGS[@]}"

echo "[Stage 2/3] spatial-first -> ${SPATIAL_DIR}"
torchrun --nproc_per_node="${GPUS}" train_spatial_beats.py \
  --preset ov1_ast \
  --resume "${CLASS_DIR}/best.pt" \
  --no-resume-optimizer \
  --reset-epoch-on-resume \
  --reset-best-on-resume \
  --output-dir "${SPATIAL_DIR}" \
  --num-epochs "${SPATIAL_EPOCHS}" \
  --learning-rate "${SPATIAL_LR}" \
  "${COMMON_ARGS[@]}"

echo "[Stage 3/3] balanced classification + spatial -> ${BALANCED_DIR}"
torchrun --nproc_per_node="${GPUS}" train_spatial_beats.py \
  --preset ov1_ast_balanced \
  --resume "${SPATIAL_DIR}/best.pt" \
  --no-resume-optimizer \
  --reset-epoch-on-resume \
  --reset-best-on-resume \
  --output-dir "${BALANCED_DIR}" \
  --num-epochs "${BALANCED_EPOCHS}" \
  --learning-rate "${BALANCED_LR}" \
  "${COMMON_ARGS[@]}"

echo "[Done] checkpoints:"
echo "  class warmup:  ${CLASS_DIR}/best.pt"
echo "  spatial-first: ${SPATIAL_DIR}/best.pt"
echo "  balanced:      ${BALANCED_DIR}/best.pt"
