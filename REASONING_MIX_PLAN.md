# R3: match the function signature interface in training

R2's exit adapter solved four standard-input tasks and zero function tasks on
its development cohort. It was trained only on standard-input tasks. This
experiment tests whether verified responses that use `class Solution` and a
supplied method signature improve thinking closure and executed accuracy on
that interface. A faster close by itself does not pass the screen.

- **Control:** reuse the R2 standard-input-only T=2 exit adapter at step 80.
- **Intervention:** train the same exit adapter from the original v0.2 loop.
  Replace the even-numbered updates among the first 80 R2 examples with 40
  function tasks from the official LeetCodeDataset train file. Keep the other
  40 updates in their original slots. Hold parameter count, seed, optimizer,
  40/60 reasoning/code loss, base, and number of updates fixed. The data domain
  and explanation source change with interface; they are not isolated causes.
- **Function selector:** take 10 Easy and 30 Medium for training, plus 2 Easy
  and 6 Medium for validation, from the pre-August 2024 train split at
  `215604aeed660029df7de2fea5a4d7b6ed476a08`. Require a real signature, a short
  explanation from the same fenced solution, at least eight literal expected
  cases, and all selected cases passing locally. Screen IDs, method names,
  and near-duplicate statements against the LiveCodeBench v6 increment.
- **Screen:** on one Mac, compare both T=2 checkpoints on 12 unused
  LiveCodeBench v6 questions: one Easy and five Medium in each of standard
  input and function. Exclude all 48 previously screened cases and the locked
  24. Use natural MiniCPM thinking and the official judge, with the same
  768-token and six-second limits. Report thinking closure and correct code
  by interface and deadline.
- **Gate:** require at least two more function solves than the R2 control and
  no regression in total solves or total six-second solves on screen. If it
  passes, compare against T=1 trained on exactly the mixed stream at step 80.
  Retain the prior +2/12 threshold over matched T=1 (and a positive Medium
  delta) before any locked evaluation. The locked +4/24 threshold and
  untrained baselines still gate any paid continuation; the cumulative
  authorized Vast limit is USD 0.20 including transfer and disk. Screening
  and training run locally.
