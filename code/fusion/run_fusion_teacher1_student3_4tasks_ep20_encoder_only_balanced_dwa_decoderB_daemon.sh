#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/featurize/work/MulTeacher"
RUN_SCRIPT="${PROJECT_DIR}/run_fusion_teacher1_student3_4tasks_ep20_encoder_only_balanced_dwa_decoderB.sh"
LOG_DIR="${PROJECT_DIR}/logs"
PID_FILE="${LOG_DIR}/fusion_teacher1_student3_4tasks_ep20_encoder_only_balanced_dwa_decoderB.pid"
DAEMON_LOG="${LOG_DIR}/fusion_teacher1_student3_4tasks_ep20_encoder_only_balanced_dwa_decoderB_daemon.log"

mkdir -p "${LOG_DIR}"

if [[ -f "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}" || true)"
  if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "[INFO] daemon already running, pid=${old_pid}"
    exit 0
  fi
  rm -f "${PID_FILE}"
fi

echo "$$" > "${PID_FILE}"
cleanup() {
  rm -f "${PID_FILE}"
}
trap cleanup EXIT INT TERM

echo "[START] $(date -Iseconds) pid=$$" | tee -a "${DAEMON_LOG}"
bash "${RUN_SCRIPT}" >> "${DAEMON_LOG}" 2>&1
echo "[END] $(date -Iseconds) pid=$$" | tee -a "${DAEMON_LOG}"
