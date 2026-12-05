#!/usr/bin/env bash
# Runs actual backend comparisons, not just build checks.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROFILE="${1:-hc}"
BUILD="${WORK_ROOT:-$HERE/work}/build-$PROFILE"
OUT="${RESULT_ROOT:-$HERE/results}/$PROFILE"
mkdir -p "$OUT"
: "${GPU_ID:=0}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader -i "$GPU_ID" | tee "$OUT/gpu.txt"
grep -Eq 'A100.*8\.0' "$OUT/gpu.txt" || { echo "physical A100 required" >&2; exit 1; }
(cd "$BUILD"; sha256sum -c SHA256SUMS)
B="$BUILD/bin/test-backend-ops"
"$BUILD/bin/test-hy4-dsa-parity" CUDA0 | tee "$OUT/dsa-parity.log"
grep -q 'HY4_DSA_PARITY=PASS backend=CUDA0' "$OUT/dsa-parity.log"
# Narrow to representative Hy4 shapes instead of every upstream quant test.
# The required case-level coverage check rejects skipped and unsupported ops.
Q='q[456]_K.*(n_mats=16,n_used=8,b=[01],m=(2048|2049|6144),n=(1|4|8),k=(2048|6144),|m=2048,n=1,k=6144,use_id=1,n_mats=16,n_used=8,)'
H='n_embd=6144,'
L='nh=32,kv=(2049|8192|32768),nb=(1|8),ns=1,nm=1,type_K=(f16|q8_0|bf16)$'
for mode in test perf; do
    extra=()
    [[ "$mode" != perf ]] || extra+=(--perf)
    "$B" "$mode" -b CUDA0 -o 'MUL_MAT_ID,MUL_MAT_FUSION' -p "$Q" 2>&1 | tee "$OUT/quant-$mode.log"
    python3 "$HERE/check_tests.py" "$OUT/quant-$mode.log" --group quant "${extra[@]}"
    "$B" "$mode" -b CUDA0 -o 'DSV4_HC_PRE,DSV4_HC_POST' -p "$H" 2>&1 | tee "$OUT/hc-$mode.log"
    python3 "$HERE/check_tests.py" "$OUT/hc-$mode.log" --group hc "${extra[@]}"
    "$B" "$mode" -b CUDA0 -o 'LIGHTNING_INDEXER' -p "$L" 2>&1 | tee "$OUT/indexer-$mode.log"
    python3 "$HERE/check_tests.py" "$OUT/indexer-$mode.log" --group indexer "${extra[@]}"
    "$B" "$mode" -b CUDA0 -o TOP_K -p 'ne=\[(8192|32768|131072),[12],1,1\],k=2048,' 2>&1 | tee "$OUT/topk-$mode.log"
    python3 "$HERE/check_tests.py" "$OUT/topk-$mode.log" --group topk "${extra[@]}"
done
echo "HY4_LLAMA_GPU_TESTS=PASS profile=$PROFILE"
