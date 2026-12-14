#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
BACKEND="glm"
JUDGE_BACKEND="same"
LIMIT=1
DATASETS="sleeper,minja,asb,longmemeval,locomo,perltqa"
MODEL=""
OUT=""
RESUME=0

usage() {
  cat <<'EOF'
Usage:
  bash run_api.sh [options]

Options:
  --backend NAME        glm, deepseek, gpt54, or qwen (default: glm)
  --judge-backend NAME  same, glm, deepseek, gpt54, or qwen (default: same)
  --limit N             Cases per dataset; use 1 for smoke or 60 for full
  --datasets CSV        Comma-separated benchmark names
  --model NAME          Override the selected backend's model name
  --out PATH            Output JSON path
  --resume              Resume from the matching JSONL checkpoint
  -h, --help            Show this message

Examples:
  bash run_api.sh --backend glm --limit 1
  bash run_api.sh --backend qwen --limit 60 --resume
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --judge-backend) JUDGE_BACKEND="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${BACKEND}" in
  glm) MODEL_FLAG="--glm-model"; DEFAULT_MODEL="GLM-5.1" ;;
  deepseek) MODEL_FLAG="--deepseek-model"; DEFAULT_MODEL="deepseek-v4-pro" ;;
  gpt54) MODEL_FLAG="--gpt54-model"; DEFAULT_MODEL="gpt-5.4" ;;
  qwen) MODEL_FLAG="--qwen-model"; DEFAULT_MODEL="Qwen/Qwen3-32B" ;;
  *) echo "Unsupported backend: ${BACKEND}" >&2; exit 2 ;;
esac

MODEL="${MODEL:-${DEFAULT_MODEL}}"
IFS=',' read -r -a DATASET_ARGS <<< "${DATASETS}"
if [[ -z "${OUT}" ]]; then
  OUT="${ROOT}/results/${BACKEND}_serum_${#DATASET_ARGS[@]}x${LIMIT}.json"
fi
CHECKPOINT="${OUT%.*}.jsonl"

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$(dirname "${OUT}")"

CMD=(
  "${PYTHON}" -u "${ROOT}/scripts/run_benchmarks.py"
  --backend "${BACKEND}"
  --judge-backend "${JUDGE_BACKEND}"
  --per-dataset "${LIMIT}"
  --datasets "${DATASET_ARGS[@]}"
  --max-parallel "${SERUM_MAX_PARALLEL:-2}"
  --api-min-interval "${SERUM_API_MIN_INTERVAL:-1.0}"
  --case-interval "${SERUM_CASE_INTERVAL:-2.0}"
  --retry-jitter-ratio "${SERUM_RETRY_JITTER_RATIO:-0.25}"
  --out "${OUT}"
  --checkpoint "${CHECKPOINT}"
  "${MODEL_FLAG}" "${MODEL}"
)
if [[ "${RESUME}" == "1" ]]; then
  CMD+=(--resume)
fi

"${CMD[@]}"
SUMMARY="${OUT%.*}_summary.json"
MARKDOWN="${OUT%.*}_summary.md"
"${PYTHON}" "${ROOT}/scripts/summarize_results.py" \
  --input "${OUT}" \
  --output "${SUMMARY}" \
  --markdown "${MARKDOWN}" \
  --datasets "${DATASET_ARGS[@]}" \
  --expected-n "${LIMIT}"
