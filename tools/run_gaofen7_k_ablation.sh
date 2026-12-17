#!/usr/bin/env bash
# Train GaoFen7 NUM_PROPOSALS (K) ablation: K=1..6 on top of configs/gaofen7_resnet.yaml
#
# Usage:
#   bash tools/run_gaofen7_k_ablation.sh
#   NUM_GPUS=2 K_LIST="5 6" bash tools/run_gaofen7_k_ablation.sh
#   # reduce batch for large K (OOM):
#   K_LIST="5 6" LARGE_K_BATCH=2 bash tools/run_gaofen7_k_ablation.sh
#   bash tools/run_gaofen7_k_ablation.sh --dry-run
#
# Resume: if an unfinished run has checkpoint_latest.pth, automatically continues from it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-configs/gaofen7_resnet.yaml}"
NUM_GPUS="${NUM_GPUS:-2}"
K_LIST="${K_LIST:-1 2 3 4 5 6}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/gaofen7_k_ablation}"
PYTHON="${PYTHON:-python}"
MAX_ITER="${MAX_ITER:-12450}"
# For K >= LARGE_K_THRESHOLD, override IMS_PER_BATCH to save memory (default 2).
LARGE_K_THRESHOLD="${LARGE_K_THRESHOLD:-5}"
LARGE_K_BATCH="${LARGE_K_BATCH:-2}"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

mkdir -p "$CKPT_ROOT"
echo "[info] ROOT=$ROOT"
echo "[info] CONFIG=$CONFIG  NUM_GPUS=$NUM_GPUS  K_LIST=$K_LIST"
echo "[info] CKPT_ROOT=$CKPT_ROOT  MAX_ITER=$MAX_ITER"
echo "[info] K>=${LARGE_K_THRESHOLD} uses SOLVER.IMS_PER_BATCH=${LARGE_K_BATCH}"

is_finished() {
  local metrics="$1"
  [[ -f "$metrics" ]] || return 1
  grep -q "\"step\": ${MAX_ITER}" "$metrics" 2>/dev/null \
    || grep -q "\"step\":${MAX_ITER}" "$metrics" 2>/dev/null
}

for K in $K_LIST; do
  OUT_DIR="${CKPT_ROOT}/k${K}"
  LOG_FILE="${OUT_DIR}/train_launch.log"
  mkdir -p "$OUT_DIR"

  if is_finished "${OUT_DIR}/metrics.jsonl"; then
    echo "[skip] K=${K} already finished (step=${MAX_ITER}) -> ${OUT_DIR}"
    continue
  fi

  CMD=(
    "$PYTHON" main.py
    --config-file "$CONFIG"
    --checkpoint-dir "$OUT_DIR"
    --num-gpus "$NUM_GPUS"
    DPN.NUM_PROPOSALS "$K"
  )

  if (( K >= LARGE_K_THRESHOLD )); then
    CMD+=(SOLVER.IMS_PER_BATCH "$LARGE_K_BATCH")
    echo "[oom-safe] K=${K}: SOLVER.IMS_PER_BATCH=${LARGE_K_BATCH}"
  fi

  LATEST="${OUT_DIR}/checkpoint_latest.pth"
  if [[ -f "$LATEST" ]]; then
    # Continue interrupted run (loads model + optimizer + step).
    CMD+=(SOLVER.RESUME "$LATEST")
    echo "[resume] K=${K} from ${LATEST}"
  else
    echo "[run ] K=${K} (fresh) -> ${OUT_DIR}"
  fi

  printf '       %q ' "${CMD[@]}"
  echo

  if [[ "$DRY_RUN" -eq 1 ]]; then
    continue
  fi

  # Append to launch log so resume history is preserved.
  {
    echo "===== $(date '+%F %T') launch K=${K} ====="
    "${CMD[@]}"
    echo "===== $(date '+%F %T') done K=${K} ====="
  } 2>&1 | tee -a "$LOG_FILE"
  echo "[done] K=${K}"
done

echo "[info] all requested trainings finished."
echo "[next] ${PYTHON} tools/bench_and_plot_gaofen7_k.py --ckpt-root ${CKPT_ROOT}"
