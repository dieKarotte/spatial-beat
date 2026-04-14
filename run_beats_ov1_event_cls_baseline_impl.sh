#!/usr/bin/env bash
set -euo pipefail

HEAD_LR=${HEAD_LR:-1e-3}
TOP_LR=${TOP_LR:-1e-4}
UNFREEZE_TOP_LAYERS=${UNFREEZE_TOP_LAYERS:-4}
MANIFEST=${MANIFEST:-/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov1_foa.jsonl}
VOCAB=${VOCAB:-/apdcephfs_cq12/share_302080740/user/schmittzhu/data/fsd50k/FSD50K.ground_truth/final_vocabulary.csv}
BEATS_CKPT=${BEATS_CKPT:-pretrain_ckpt/BEATs_iter3_plus_AS2M.pt/BEATs_iter3_plus_AS2M.pt}
CHANNEL_MODE=${CHANNEL_MODE:-w}

HEAD_DIR="${RUN_ROOT}/01_head_only"
TOP_DIR="${RUN_ROOT}/02_top${UNFREEZE_TOP_LAYERS}_finetune"

echo "[Run] Stage 1 head-only -> ${HEAD_DIR}"
torchrun --nproc_per_node="${GPUS}" --master-port "${MASTER_PORT}" train_beats_event_classifier.py \
  --train-manifest "${MANIFEST}" \
  --val-manifest "${MANIFEST}" \
  --vocab "${VOCAB}" \
  --beats-checkpoint "${BEATS_CKPT}" \
  --channel-mode "${CHANNEL_MODE}" \
  --output-dir "${HEAD_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-epochs "${HEAD_EPOCHS}" \
  --learning-rate "${HEAD_LR}" \
  --unfreeze-top-layers 0

echo "[Run] Stage 2 top-layer finetune -> ${TOP_DIR}"
torchrun --nproc_per_node="${GPUS}" --master-port "${MASTER_PORT}" train_beats_event_classifier.py \
  --train-manifest "${MANIFEST}" \
  --val-manifest "${MANIFEST}" \
  --vocab "${VOCAB}" \
  --beats-checkpoint "${BEATS_CKPT}" \
  --channel-mode "${CHANNEL_MODE}" \
  --output-dir "${TOP_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-epochs "${TOP_EPOCHS}" \
  --learning-rate "${TOP_LR}" \
  --unfreeze-top-layers "${UNFREEZE_TOP_LAYERS}" \
  --resume "${HEAD_DIR}/best.pt" \
  --resume-model-only

echo "[Run] Done. Check ${RUN_ROOT}"
