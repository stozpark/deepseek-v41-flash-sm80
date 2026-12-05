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

## Phase 2: additional opt-in kernels and graph candidates

* `dsa`: if the complete padded physical MLA and LID mask shapes agree
  and width <= Top-2048, skip the score/top-k/mask work (not the LID K
  cache update). Graph reuse already checks both masks' physical widths.
  At >=8192 cells, single-token single-slot F16 MLA with probed row
  attention support can feed Top-K directly to the existing indirect
  MMA kernel; gather only its mask (preserve causal holes, finite mask
  values and sinks). Original upstream also compacts the dense mask for
  sparse MLA in some cases, so direct rows eliminate that intermediate,
  not all dense attention computation. Other shapes/quantized caches/
  multi-slot execution keep original attention.
* `pf`: enable existing L2 prefetch for SM80 Q4_K/Q5_K/Q6_K single-token
  wide-K MMVQ, independently or alongside a tile variant.
* `tk`: SM80 Top-2048 <=2 rows >=8192 columns: exact radix selection
  with 512-column targets and <=128 CTAs per row, compare to existing
  CUB/radix choice. Router Top-8 unchanged.
* `gate`: merge post-gate scale and epsilon into one affine graph op.
  No removal of the gate or learned parameters; FP32 FMA can change
  rounding.
* Native CUDA CI uses CUDA 13.0.2 nvcc and real CMake compile commands,
  checks SM80 cubins, archives ptxas register/spill/shared-memory output.
  Translation-unit compilation is not linking or GPU correctness.
* New DSA parity harness runs actual old/new GGML attention with
  576/512 MLA, 64 heads, noncontiguous causal holes and learned sink.
  CPU and physical CUDA gates; top-k case coverage includes 8K/32K/128K,
  ties and one/two rows. Test now expects 60 designated backend cases
  plus the explicit DSA parity harness.

All profiles remain opt-in. Use the original source baseline with the
same model and flags. No validated throughput claim.

## Automatically select fast profiles on eight A100s

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 autotune.py --model /models/Hy4-Q4_K_M.gguf \
  --corpus /data/heldout-code-and-text.txt \
  --work /scratch/hy4-llama-v2 --out results/autotune-v2
```

The held-out corpus should contain at least 2 x 8704 model tokens; no
download or upload is performed. Native compile + every required GPU
correctness case precede microbench screening. Kernel candidates are
screened using actual single-token timings (geometric mean >=1.02 and
worst-case >=0.90). Graph-only/combined/selected-kernel variants receive
matched full-model ABBA at 512,4096,32768 cached depths. Finalists must
improve geometric mean >=1.03 without >3% slowdown at any depth. This
is an engineering screen, not a statistically significant speed claim.
Baseline remains a possible winner. Without --corpus the result is
explicitly PROVISIONAL, never logit-gated.

The quality gate uses actual llama-perplexity baseline saved logits,
checks binary completeness, reruns an unchanged baseline self-control,
then compares candidate teacher-forced logits with ubatch=1 at 512 and
8704 contexts. This exercises the decode MMVQ and crosses 2048/8192
physical-span transitions. Limits: mean KL <=0.01 nats, |log PPL ratio|
<=0.01, same top token >=98%. These are conservative proposed limits,
not validated task accuracy; compressed baseline log-probs are not
full precision. Do not relax a failed control or silently bypass it.
Teacher forcing long sequences can be expensive. Preserve state.json
and full logs; no automatic model deployment is performed.

For kernel attribution, run Nsight Systems on the exact recorded bench
command with a short generation, export a CUDA GPU kernel summary
(`nsys stats --report cuda_gpu_kern_sum --format csv trace.nsys-rep`),
and pass that CSV to `python3 profile_report.py summary.csv`.
Aggregate kernel durations may overlap across GPUs and can include
initialization/prefill; they are not critical-path time. Isolate decode
before making kernel-level performance conclusions.

Do not turn on Hy4 tensor split by removing the architecture guard.
Its MLA head partitions, replicated indexer/shared indices, iHC residual
state, expert sharding and all-reduce require a separate distributed
implementation and actual NVLink profiling. Existing row split can be
compared via run_sm80.sh but unsupported heavy ops fail placement audit.
DFly2 and more aggressive quantization are outside matched Q4_K_M gates.
