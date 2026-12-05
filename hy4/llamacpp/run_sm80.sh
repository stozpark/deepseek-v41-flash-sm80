#!/usr/bin/env bash
# One candidate, fully gated, on the actual 8-A100 node. No remote execution.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
: "${MODEL_PATH:?Set MODEL_PATH to the existing Q4_K_M GGUF first shard}"
CANDIDATE="${1:-hc}"
export WORK_ROOT="${WORK_ROOT:-$HERE/work}"
export RESULT_ROOT="${RESULT_ROOT:-$HERE/results/run-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$WORK_ROOT" "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -ra DEVICES <<< "$CUDA_VISIBLE_DEVICES"
[[ "${#DEVICES[@]}" == 8 ]] || { echo "Need eight visible A100 GPUs" >&2; exit 1; }
export GPU_ID="${GPU_ID:-${DEVICES[0]}}"
for p in baseline "$CANDIDATE"; do
    bash build.sh "$p"
    bash gpu_test.sh "$p"
done
common=(--model "$MODEL_PATH" --candidate "$CANDIDATE" --work "$WORK_ROOT"
        --batch "${BATCH:-512}" --ubatch "${UBATCH:-512}"
        --split "${SPLIT_MODE:-layer}" --tensor-split "${TENSOR_SPLIT:-0}"
        --fa "${FLASH_ATTN:-on}" --cache-k "${CACHE_K:-f16}" --cache-v "${CACHE_V:-f16}")
for mode in baseline candidate; do
    python3 bench.py "${common[@]}" --profile-only --audit-profile "$mode" \
        --depths "${AUDIT_DEPTH:-4096}" --out "$RESULT_ROOT/placement-$mode"
    name=baseline
    [[ "$mode" != candidate ]] || name="$CANDIDATE"
    python3 audit_log.py "$RESULT_ROOT/placement-$mode/0-$name.log"
done
python3 bench.py "${common[@]}" --out "$RESULT_ROOT/abba-$CANDIDATE" \
    --depths "${DEPTHS:-0,4096,32768}" --tokens "${TOKENS:-128}" --reps "${REPS:-3}"
printf 'HY4_SM80_EXPERIMENT=PASS results=%s\n' "$RESULT_ROOT"
