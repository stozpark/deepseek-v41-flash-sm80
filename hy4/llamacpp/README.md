# Hy4 Q4_K_M — A100 x8, llama.cpp CUDA 13 (experimental performance port)

**Not the vLLM FP8 port.** User's measured ~10 tok/s came from an 8-GPU
llama.cpp GGUF run, not our untested 16-GPU vLLM implementation. This branch
uses the Tencent AngelSlim recommended [source](https://huggingface.co/AngelSlim/Hy4-GGUF):
`f8d4cc414546b8320a281f4c1364aba5f07d4149` at Little0o0/llama.cpp. Q4_K_M needs no STQ1_0 patch.
The exact user's binary and flags are unknown; first reproduce baseline.
No weight format or quantization changes. CUDA 13.x, compile SM80 directly.

## What is implemented

* `hc`: wire Hy4's actual pre reduction and identity post to existing
  `ggml_dsv4_hc_pre` and `ggml_dsv4_hc_post(..., nullptr)` CUDA/CPU
  kernels. Both are exact shape/semantic matches; preserve FP32 inputs,
  dtype casts, gate scale/epsilon and identity residual. Register each
  fused node with upstream scheduler's auto-probe; original code is
  fallback. Head reduction is left unchanged (no valid layer probe).
  This replaces 4 multiply + 3 add with one pre kernel and 4 multiply +
  4 add + 3 concat with one post kernel, for 78 layers x two subblocks.
  Graph views, casts and gate projection/norm remain; not a promised
  reduction in measured GPU launch count or latency. FMA/reduction
  rounding can differ. Existing fused op uses no SM90-only instruction.
* `w2`, `w8`, `r2`, `r4`: actual CUDA MMVQ parameter changes for
  SM80 only, Q4_K/Q5_K/Q6_K, single-column wide-K >=2048 cases.
  Profiles are respectively 2/8 warps x 1 row, or 4 warps x 2/4 rows.
  Existing compile-time template tag and host/device launch calculation
  select the same variant. Keep small-K, odd/partial row tails,
  non-target types and multi-token dispatch unchanged. The shared-expert
  fusion contract already requires matching weight shapes. These are
  hypotheses, not selected production parameters.
* `lid2` / `lid64`: 32-head, 128-dim Lightning Indexer CUDA MMA tile
  changes for SM80 and existing F16/quantized K path: 32 keys/2 warps or
  64 keys/4 warps. Existing 32 keys/4 warps uses only two warps during
  its MMA loop. Test tail masking, K quant types, long contexts; F32/BF16
  vector fallback unchanged. No top-k selection changes.

Source already contains upstream [MoE MMQ fusion #31188](https://github.com/ggml-org/llama.cpp/pull/31188)
and [few-row MMQ #32065](https://github.com/ggml-org/llama.cpp/pull/32065);
do not reapply them. [#31268](https://github.com/ggml-org/llama.cpp/pull/31268)
motivates multirow MMVQ on Orin, not proven on A100. [#26079](https://github.com/ggml-org/llama.cpp/pull/26079)
motivates crossover sweeps, not a single-token MoE speedup guarantee.
Hy4 tensor split mode is rejected by the pinned architecture code;
do not remove that guard. Row split is a separate experimental arm
only if full residency and graph assignment pass.

## Build / verify

Run on a connected host with CUDA 13 toolchain, GCC/CMake and adequate
disk. Set WORK_ROOT outside this repository if desired. Separate builds
make A/B rollback unambiguous.

```bash
cd hy4/llamacpp
export WORK_ROOT=/scratch/hy4-llama-builds
bash build.sh baseline
bash build.sh hc
bash gpu_test.sh baseline
bash gpu_test.sh hc
# Microbench independent variants before full-model runs:
for p in w2 w8 r2 r4 lid2 lid64; do
  bash build.sh "$p"
  bash gpu_test.sh "$p"
done
```

The build fetches the exact commit SHA from the official recommended fork (fallback to the upstream repository by SHA only), pins source blob IDs, rejects extra changes,
uses sm_80 and CUDA 13.x, and runs the real CPU GGML legacy/fused parity
test. The backend tests add exact Hy4 dimensions, top-8 experts (16 stored
for tractability), SwiGLU clamp, odd strided rows, 32-head indexer tails and
contexts. They compare against CPU; run per candidate on physical A100.
CPU graph test does not certify CUDA or full model logits. Build/test
CPU-only CI is separate from physical GPU verification.

## Profile and compare on the real 8 GPU node

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
MODEL=/models/Hy4-Q4_K_M.gguf  # or first shard of the split file
python3 bench.py --model "$MODEL" --candidate hc --out results/placement \
  --depths 4096 --profile-only --work "$WORK_ROOT"
python3 audit_log.py results/placement/0-baseline.log
python3 bench.py --model "$MODEL" --candidate hc --out results/hc-abba \
  --work "$WORK_ROOT" --depths 0,4096,32768
```

Bench uses actual cached prompt depth (`-d`), 128 generated tokens, warmup,
three reps per arm, ABBA order, all 79 layers offloaded, graph-enabled
release build, same batch/cache/FA settings. Loading huge weights four
times is expensive, so choose only passing microbench candidates. Keep all
shards local or use sequential load mode. Results contain command, log,
GPU topology, raw JSON and TPS ratios. Graph assignment debug affects speed
and is isolated from timed runs. Inspect placement and per-GPU buffers;
79/79 layers is necessary, not sufficient to prove all heavy ops are on GPU.
Compare winning isolated variants against baseline, then combine e.g.
`hc+w2+lid64` (example only) and rerun correctness and ABBA; do not assume
additive speedup. Inspect every backend test summary and candidate perf
logs; no-match filters are failures. Nsight Systems optional:
`nsys profile --trace=cuda,nvtx,osrt -o trace .../bin/llama-bench ...`
(use the exact recorded command with a short generation, not timed ABBA).

For final acceptance run llama-server with the identical checkpoint,
`-ngl 999 -sm layer -fa on -c 32768 -b 512 -ub 512 --jinja` on each
candidate, same chat template and sampling. Compare greedy outputs and
chosen/top logprobs, perplexity on fixed text, long needle retrieval,
multi-user aggregate TPS and graph on/off. These are separate from
synthetic test correctness; all results must be measured. Do not change
GGUF or add speculative decoding in the comparison. 20 TPS is a target,
not a forecast. No physical SM80 validation in this authoring session.

## Single-command gated experiment

On the actual 8-GPU machine, after loading CUDA 13.x and pointing to the
existing local GGUF (no new download), run:

```bash
export MODEL_PATH=/models/Hy4-Q4_K_M.gguf
export WORK_ROOT=/scratch/hy4-llama-builds
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash run_sm80.sh hc
```

The experiment builds both variants, tests every designated quant/HC/LID
case (24 + 6 + 18 per profile, no unsupported/zero-match pass), checks
scheduler placement for both variants and measures a matched ABBA decode
comparison at actual cached depths. All scripts fail closed. Keep the
same GPU selection and model for later isolated variants (`w2`, `w8`,
`r2`, `r4`, `lid2`, `lid64`). The script does not certify full-model output
quality: use the separate reference-logprob/perplexity/long-context tests
before deployment. Use a fresh work directory if an earlier experimental
overlay no longer verifies. This is a script to run on your hardware,
not evidence that any SM80 benchmark has been executed.
