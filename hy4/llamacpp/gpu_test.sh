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
# -o selects op names, -p selects parameter strings.
"$B" test -b CUDA0 -o 'MUL_MAT_ID,MUL_MAT_FUSION,MUL_MAT_ID_SHARED' \
    -p 'q[456]_K' 2>&1 | tee "$OUT/quant-test.log"
"$B" test -b CUDA0 -o 'DSV4_HC_PRE,DSV4_HC_POST' -p 'n_embd=6144,' 2>&1 | tee "$OUT/hc-test.log"
"$B" test -b CUDA0 -o 'LIGHTNING_INDEXER' -p 'nh=32,' 2>&1 | tee "$OUT/indexer-test.log"
python3 "$HERE/check_tests.py" "$OUT/quant-test.log" "$OUT/hc-test.log" "$OUT/indexer-test.log"
"$B" perf -b CUDA0 -o 'MUL_MAT_ID,MUL_MAT_FUSION' -p 'q[456]_K.*m=(2048|6144),' \
    2>&1 | tee "$OUT/quant-perf.log"
"$B" perf -b CUDA0 -o 'DSV4_HC_PRE,DSV4_HC_POST' -p 'n_embd=6144,' 2>&1 | tee "$OUT/hc-perf.log"
"$B" perf -b CUDA0 -o 'LIGHTNING_INDEXER' -p 'nh=32,kv=(2049|8192|32768),' \
    2>&1 | tee "$OUT/indexer-perf.log"
echo "HY4_LLAMA_GPU_TESTS=PASS profile=$PROFILE"
