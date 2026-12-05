# Validation record — 2026-12-05

- Implementation commit [512ce6b](https://github.com/stozpark/deepseek-v41-flash-sm80/commit/512ce6bab359d561975d0cc49a30c02377168655): inspected exact upstream source files via GitHub API; all replacement anchors matched uniquely. Existing DeepSeek static checks and new Python/shell contract step passed.
- Initial dedicated [CI run 47518356937](https://github.com/stozpark/deepseek-v41-flash-sm80/actions/runs/47518356937) failed in source acquisition: after ordinary fork clone, Git reported `fatal: unable to read tree (f8d4cc414546b8320a281f4c1364aba5f07d4149)`. CPU build/parity and graph compilation steps did not run in this attempt.
- Changed checkout to an explicit shallow fetch of the exact SHA, trying the recommended fork and original upstream repository. Worktrees reuse the verified immutable object database in CI. No moving revision or source-pin substitution is allowed. New CI outcome must be checked separately.
- No physical A100 or full model available in the authoring environment. No CUDA compile, GPU parity or serving performance assertion.

- Second [CI run 47518489174](https://github.com/stozpark/deepseek-v41-flash-sm80/actions/runs/47518489174): exact source fetch succeeded; baseline, hc, w2, w8, r2, r4 and lid2 overlay replay succeeded. The whitespace gate rejected two newly indented blank lines in the lid2 candidate. Removed trailing whitespace in both LID variants. CPU compilation/parity had not run.
- Third [CI run 47531997866](https://github.com/stozpark/deepseek-v41-flash-sm80/actions/runs/47531997866) on 03f0f79: Python/shell contracts, all nine overlay replays, drift rejection and compiled GGML CPU HC parity step passed. Patched model/CPU backend test compilation was still running at the observation point. The A100 experiment was not run: no GPU devices or nvcc in this environment.
- Added required case-level coverage (24 quant, 6 HC, 18 LID), shared-library hashes, matched actual output parameters and a one-command gated experiment. New script validation has its own CI run; no GPU result implied.

- Third CI completed successfully: all source replays, drift rejection, real CPU parity and actual patched llama / test-backend-ops C++ compilation. The 12 HC comparisons (pre/post x FP32/BF16 x 1/7/128 tokens) had relative L2 = 0 and max absolute error = 0. This is CPU only.
- [Runner change CI 47532226345](https://github.com/stozpark/deepseek-v41-flash-sm80/actions/runs/47532226345): six Python unit tests passed, shell syntax failed due to a malformed LID regex quote. Fixed that exact line and removed premature PASS marker. Recheck new CI.

- Phase 2: new native CUDA compile CI and experimental dsa/pf/tk/gate candidates. Added DSA old/new graph parity and exact long Top-K coverage. CI and physical CUDA results must be checked; no GPU execution claimed. The original baseline has an existing long-context sparse gather; dsa is a direct row-index optimization, not a new sparse attention algorithm.
