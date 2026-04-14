#!/usr/bin/env bash
set -euo pipefail

GPUS=${GPUS:-8}
BATCH_SIZE=${BATCH_SIZE:-8}
NUM_WORKERS=${NUM_WORKERS:-4}
RUN_ROOT=${RUN_ROOT:-checkpoints/beats_ov1_event_cls_top8_full}
MANIFEST=${MANIFEST:-/apdcephfs_cq10/share_1603164/user/schmittzhu/data/metadata/ov1_foa.jsonl}
VOCAB=${VOCAB:-/apdcephfs_cq12/share_302080740/user/schmittzhu/data/fsd50k/FSD50K.ground_truth/final_vocabulary.csv}
BEATS_CKPT=${BEATS_CKPT:-pretrain_ckpt/BEATs_iter3_plus_AS2M.pt/BEATs_iter3_plus_AS2M.pt}
CHANNEL_MODE=${CHANNEL_MODE:-w}
MASTER_PORT=${MASTER_PORT:-29501}
BASE_CLASS_CKPT=${BASE_CLASS_CKPT:-checkpoints/beats_ov1_event_cls_head_only/best.pt}
DDP_FIND_UNUSED=${DDP_FIND_UNUSED:-1}

TOP8_EPOCHS=${TOP8_EPOCHS:-10}
FULL_EPOCHS=${FULL_EPOCHS:-10}
TOP8_LR=${TOP8_LR:-5e-5}
FULL_LR=${FULL_LR:-1e-5}

run_stage() {
  local name=$1
  local epochs=$2
  local lr=$3
  local resume=$4
  shift 4

  local out_dir="${RUN_ROOT}/${name}"
  local resume_args=()
  if [[ -n "${resume}" ]]; then
    resume_args=(--resume "${resume}" --resume-model-only)
  fi
  local ddp_args=()
  if [[ "${DDP_FIND_UNUSED}" == "1" ]]; then
    ddp_args=(--ddp-find-unused-parameters)
  fi

  echo "[Run] ${name} -> ${out_dir}"
  torchrun --nproc_per_node="${GPUS}" --master-port "${MASTER_PORT}" train_beats_event_classifier.py \
    --train-manifest "${MANIFEST}" \
    --val-manifest "${MANIFEST}" \
    --vocab "${VOCAB}" \
    --beats-checkpoint "${BEATS_CKPT}" \
    --channel-mode "${CHANNEL_MODE}" \
    --output-dir "${out_dir}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --num-epochs "${epochs}" \
    --learning-rate "${lr}" \
    "${resume_args[@]}" \
    "${ddp_args[@]}" \
    "$@"
}

top8_resume=""
if [[ -f "${BASE_CLASS_CKPT}" ]]; then
  top8_resume="${BASE_CLASS_CKPT}"
  echo "[Run] top8 resumes model weights from ${BASE_CLASS_CKPT}"
else
  echo "[Run] BASE_CLASS_CKPT not found: ${BASE_CLASS_CKPT}; top8 starts from pretrained BEATs + random classifier"
fi

run_stage 01_top8 "${TOP8_EPOCHS}" "${TOP8_LR}" "${top8_resume}" --unfreeze-top-layers 8
run_stage 02_full "${FULL_EPOCHS}" "${FULL_LR}" "${RUN_ROOT}/01_top8/best.pt" --unfreeze-all-beats

echo "[Run] Done. Check ${RUN_ROOT}"
