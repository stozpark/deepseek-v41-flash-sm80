#!/usr/bin/env bash
# Separate source/build dirs per candidate. Run with CUDA 13.x already loaded.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROFILE="${1:-hc}"
WORK="${WORK_ROOT:-$HERE/work}"
PIN="f8d4cc414546b8320a281f4c1364aba5f07d4149"
python3 - "$HERE" "$PROFILE" <<'PY'
import sys
sys.path.insert(0,sys.argv[1])
from prepare import profile_groups
profile_groups(sys.argv[2])
PY
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
SRC="$WORK/src-$PROFILE"
BUILD="$WORK/build-$PROFILE"
if [[ ! -e "$SRC/.git" ]]; then
    bash "$HERE/fetch_source.sh" "$SRC"
    python3 "$HERE/prepare.py" "$SRC" --profile "$PROFILE"
fi
python3 "$HERE/prepare.py" "$SRC" --profile "$PROFILE" --verify
git -C "$SRC" diff --check
nvcc --version | tee "$WORK/nvcc-$PROFILE.txt"
grep -Eq 'release 13\.' "$WORK/nvcc-$PROFILE.txt" || { echo "CUDA 13.x required" >&2; exit 1; }
cmake -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80 -DGGML_CUDA_GRAPHS=ON \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
    -DGGML_NATIVE=OFF -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_CUDA_FORCE_CUBLAS=OFF
cmake --build "$BUILD" -j "${JOBS:-8}" --target llama-cli llama-bench llama-server llama-perplexity test-backend-ops test-hy4-hc-parity test-hy4-dsa-parity
# Independent CPU arithmetic parity of existing GGML HC ops, even in the baseline.
"$BUILD/bin/test-hy4-hc-parity"
"$BUILD/bin/test-hy4-dsa-parity" CPU
# Hash shared CUDA/GGML libraries as well, not just the thin executables.
(cd "$BUILD"
 sha256sum bin/llama-cli bin/llama-bench bin/llama-server bin/llama-perplexity bin/test-backend-ops bin/test-hy4-hc-parity bin/test-hy4-dsa-parity > SHA256SUMS
 find bin -maxdepth 1 -type f -name '*.so*' -print0 | sort -z | xargs -0 -r sha256sum >> SHA256SUMS
)
printf 'HY4_LLAMA_BUILD=PASS profile=%s path=%s\n' "$PROFILE" "$BUILD"
