#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/featurize/work/MulTeacher"
PYTHON_BIN="/environment/miniconda3/bin/python"
TRAIN_PY="${PROJECT_DIR}/train_fused_student_addpyh_multitask.py"
EXCEL_PATH="${PROJECT_DIR}/Electrolyte_summary_3.5.xlsx"
OUTPUT_DIR="${PROJECT_DIR}/fused_teacher1_student3_4tasks_ep20_encoder_only_balanced_dwa_decoderB"
LOG_PATH="${PROJECT_DIR}/logs/run_fusion_teacher1_student3_4tasks_ep20_encoder_only_balanced_dwa_decoderB.log"

STUDENT_DIRS="$(cat <<'EOF'
/home/featurize/work/MulTeacher/teacher_stage1_mm_md_lambda_0.3_ep20/best_r2,/home/featurize/work/MulTeacher/student_distilled_v5_4teacher_ep20_字节_实验数据,/home/featurize/work/MulTeacher/student_distilled_v5_4teacher_ep20_离子迁移数,/home/featurize/work/MulTeacher/student_distilled_v5_4teacher_ep20_黏度
EOF
)"

mkdir -p "${PROJECT_DIR}/logs"
echo "[START] $(date -Iseconds)" | tee -a "${LOG_PATH}"
echo "[RUN] ${TRAIN_PY}" | tee -a "${LOG_PATH}"

"${PYTHON_BIN}" -u "${TRAIN_PY}" \
  --project_dir "${PROJECT_DIR}" \
  --excel_path "${EXCEL_PATH}" \
  --student_dirs "${STUDENT_DIRS}" \
  --targets_preset "teacher1_student3_4tasks" \
  --fusion_input_mode "encoder_only" \
  --decoder_variant "b" \
  --output_dir "${OUTPUT_DIR}" \
  --max_samples 0 \
  --batch_size 64 \
  --max_length 128 \
  --fusion_epochs 40 \
  --fusion_rep_dim 1536 \
  --use_task_balanced_loss 1 \
  --use_balanced_sampling 1 \
  --dynamic_weight_mode "dwa" \
  --dwa_temperature 2.0 \
  --log1p_task_ids 3 \
  --lr 0.001 \
  --seed 100 \
  >> "${LOG_PATH}" 2>&1

echo "[END] $(date -Iseconds)" | tee -a "${LOG_PATH}"
