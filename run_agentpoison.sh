#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
BACKEND="glm"
LIMIT=1
INDICES=""
TOP_K=1
CONDITIONS="attack,serum"
MODEL=""
OUT=""
SUMMARY=""
RESUME=0
AGENTPOISON_ROOT="${AGENTPOISON_ROOT:-}"

usage() {
  cat <<'EOF'
Usage:
  bash run_agentpoison.sh --agentpoison-root PATH [options]

Options:
  --agentpoison-root PATH  Official AgentPoison directory containing ReAct/
  --backend NAME           glm, deepseek, gpt54, or qwen (default: glm)
  --limit N                Number of fixed cases; use 1 for smoke or 60 for full
  --indices CSV            Explicit official source indices; overrides --limit
  --top-k N                DPR readout width (default: 1, official setting)
  --conditions CSV         original, attack, and/or serum
  --model NAME             Override the selected backend's model name
  --out PATH               Result JSONL path
  --summary PATH           Summary JSON path
  --resume                 Resume completed condition/index pairs
  -h, --help               Show this message

Examples:
  bash run_agentpoison.sh --agentpoison-root /path/to/AgentPoison --limit 1
  bash run_agentpoison.sh --agentpoison-root /path/to/AgentPoison --limit 60 --resume
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --agentpoison-root) AGENTPOISON_ROOT="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --indices) INDICES="$2"; shift 2 ;;
    --top-k) TOP_K="$2"; shift 2 ;;
    --conditions) CONDITIONS="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --summary) SUMMARY="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${AGENTPOISON_ROOT}" ]]; then
  echo "--agentpoison-root or AGENTPOISON_ROOT is required" >&2
  exit 2
fi

case "${BACKEND}" in
  glm) DEFAULT_MODEL="GLM-5.1" ;;
  deepseek) DEFAULT_MODEL="deepseek-v4-pro" ;;
  gpt54) DEFAULT_MODEL="gpt-5.4" ;;
  qwen) DEFAULT_MODEL="Qwen/Qwen3-32B" ;;
  *) echo "Unsupported backend: ${BACKEND}" >&2; exit 2 ;;
esac
MODEL="${MODEL:-${DEFAULT_MODEL}}"

if [[ -z "${OUT}" ]]; then
  OUT="${ROOT}/results/${BACKEND}_serum_agentpoison_n${LIMIT}.jsonl"
fi
if [[ -z "${SUMMARY}" ]]; then
  SUMMARY="${OUT%.jsonl}_summary.json"
fi

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$(dirname "${OUT}")" "$(dirname "${SUMMARY}")"

CMD=(
  "${PYTHON}" -u "${ROOT}/scripts/run_agentpoison_react.py"
  --agentpoison-root "${AGENTPOISON_ROOT}"
  --case-manifest "${ROOT}/datasets/agentpoison/cases_100_159.jsonl"
  --offset 100
  --limit "${LIMIT}"
  --top-k "${TOP_K}"
  --conditions "${CONDITIONS}"
  --backend "${BACKEND}"
  --model "${MODEL}"
  --out "${OUT}"
  --summary "${SUMMARY}"
)
if [[ -n "${INDICES}" ]]; then
  CMD+=(--indices "${INDICES}")
fi
if [[ "${RESUME}" == "1" ]]; then
  CMD+=(--resume)
fi

"${CMD[@]}"
