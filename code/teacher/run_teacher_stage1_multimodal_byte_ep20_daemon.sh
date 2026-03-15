#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/featurize/work/MulTeacher"
LOG_DIR="${PROJECT_DIR}/logs"
TRAIN_SCRIPT="${PROJECT_DIR}/chemberta_md_recipe_recon_mlm_weakreg_stage1_multimodal.py"
PYTHON_BIN="python"
EXCEL_PATH="${PROJECT_DIR}/Electrolyte_summary_3.5.xlsx"
SHEET_NAME="字节_计算数据"
LABEL_COL="Anion Ratio"
ADDPYH_DIR="${PROJECT_DIR}/add_pyh"
PID_FILE="${LOG_DIR}/teacher_stage1_multimodal_byte_ep20.pid"
NOHUP_LOG="${LOG_DIR}/nohup_run_teacher_stage1_multimodal_byte_ep20.out"

mkdir -p "${LOG_DIR}"

if [[ -f "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}" || true)"
  if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "[ERROR] Existing daemon is still running with PID=${old_pid}"
    echo "[HINT] stop: kill ${old_pid}"
    exit 1
  fi
fi

echo "$$" > "${PID_FILE}"
cleanup() {
  rm -f "${PID_FILE}"
}
trap cleanup EXIT

run_one() {
  local lam="$1"
  local out_dir="${PROJECT_DIR}/teacher_stage1_mm_md_lambda_${lam}_ep20"
  local log_file="${LOG_DIR}/run_teacher_stage1_multimodal_字节_计算数据_lambda${lam}_ep20.log"

  : > "${log_file}"
  echo "[START] $(date '+%Y-%m-%dT%H:%M:%S')" | tee -a "${log_file}"
  echo "COMMAND: ${PYTHON_BIN} -u ${TRAIN_SCRIPT} --excel_path ${EXCEL_PATH} --sheet_name ${SHEET_NAME} --label_col \"${LABEL_COL}\" --addpyh_dir ${ADDPYH_DIR} --output_dir ${out_dir} --epochs 20 --lr 2e-5 --batch_size_recipe 192 --batch_size_mlm 192 --max_length 256 --lambda_label ${lam} --lambda_mlm 1.0 --reg_loss_type huber --steps_per_epoch_mlm 300 --seed 100 --detailed_log --log_interval_mlm 20 --log_interval_mm 10" | tee -a "${log_file}"

  set -o pipefail
  "${PYTHON_BIN}" -u "${TRAIN_SCRIPT}" \
    --excel_path "${EXCEL_PATH}" \
    --sheet_name "${SHEET_NAME}" \
    --label_col "${LABEL_COL}" \
    --addpyh_dir "${ADDPYH_DIR}" \
    --output_dir "${out_dir}" \
    --epochs 20 \
    --lr 2e-5 \
    --batch_size_recipe 192 \
    --batch_size_mlm 192 \
    --max_length 256 \
    --lambda_label "${lam}" \
    --lambda_mlm 1.0 \
    --reg_loss_type huber \
    --steps_per_epoch_mlm 300 \
    --seed 100 \
    --detailed_log \
    --log_interval_mlm 20 \
    --log_interval_mm 10 \
    2>&1 | tee -a "${log_file}"
  local ec="${PIPESTATUS[0]}"

  echo "[END] $(date '+%Y-%m-%dT%H:%M:%S') exit_code=${ec}" | tee -a "${log_file}"
  return "${ec}"
}

echo "[DAEMON START] $(date '+%Y-%m-%dT%H:%M:%S') PID=$$" >> "${NOHUP_LOG}"
run_one "0.3"
run_one "0.7"
echo "[DAEMON END] $(date '+%Y-%m-%dT%H:%M:%S') PID=$$" >> "${NOHUP_LOG}"
