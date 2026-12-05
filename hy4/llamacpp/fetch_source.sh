#!/usr/bin/env bash
# Fetch only the exact recommended commit, not a moving branch/PR head.
set -euo pipefail
: "${1:?destination}"
DEST="$1"
PIN="f8d4cc414546b8320a281f4c1364aba5f07d4149"
if [[ -e "$DEST" ]]; then echo "source destination already exists: $DEST" >&2; exit 1; fi
mkdir -p "$(dirname "$DEST")"
TMP="$(mktemp -d "$(dirname "$DEST")/.hy4-source-XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
git -C "$TMP" init -q
ok=0
for remote in https://github.com/Little0o0/llama.cpp.git https://github.com/ggml-org/llama.cpp.git; do
    if git -C "$TMP" fetch --no-tags --depth=1 "$remote" "$PIN" &&
       git -C "$TMP" cat-file -e "$PIN^{tree}" &&
       git -C "$TMP" checkout --detach "$PIN"; then
        ok=1
        break
    fi
done
if [[ "$ok" != 1 ]]; then
    echo "Pinned Tencent commit unavailable via Git transport; no substitution allowed." >&2
    exit 1
fi
[[ "$(git -C "$TMP" rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$TMP" status --porcelain)" ]]
mv "$TMP" "$DEST"
echo "HY4_LLAMA_SOURCE=PASS $PIN"
