# Validation record — 2026-12-05

- Implementation commit [512ce6b](https://github.com/stozpark/deepseek-v41-flash-sm80/commit/512ce6bab359d561975d0cc49a30c02377168655): inspected exact upstream source files via GitHub API; all replacement anchors matched uniquely. Existing DeepSeek static checks and new Python/shell contract step passed.
- Initial dedicated [CI run 47518356937](https://github.com/stozpark/deepseek-v41-flash-sm80/actions/runs/47518356937) failed in source acquisition: after ordinary fork clone, Git reported `fatal: unable to read tree (f8d4cc414546b8320a281f4c1364aba5f07d4149)`. CPU build/parity and graph compilation steps did not run in this attempt.
- Changed checkout to an explicit shallow fetch of the exact SHA, trying the recommended fork and original upstream repository. Worktrees reuse the verified immutable object database in CI. No moving revision or source-pin substitution is allowed. New CI outcome must be checked separately.
- No physical A100 or full model available in the authoring environment. No CUDA compile, GPU parity or serving performance assertion.
