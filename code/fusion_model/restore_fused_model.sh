#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${BASE_DIR}"

cat best_fused_multitask.pt.part-* > best_fused_multitask.pt

EXPECTED_HASH="$(awk '{print $1}' best_fused_multitask.sha256)"
ACTUAL_HASH="$(sha256sum best_fused_multitask.pt | awk '{print $1}')"

if [[ "${EXPECTED_HASH}" != "${ACTUAL_HASH}" ]]; then
  echo "[ERROR] SHA256 mismatch"
  echo "expected=${EXPECTED_HASH}"
  echo "actual=${ACTUAL_HASH}"
  exit 1
fi

echo "[OK] Restored best_fused_multitask.pt with verified SHA256"
