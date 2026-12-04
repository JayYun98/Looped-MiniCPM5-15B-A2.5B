# R5 choose an existing adapter from the task interface

This is the next candidate if R4's single SFT adapter does not clear its
depth comparison. The R4 objective screen revealed that the adapters
specialize: the ORPO T=2 answered four of six function tasks on time,
while SFT T=2 had more correct standard-input programs overall. A request
can supply the interface before generation. A fixed routing rule selects
the ORPO exit weights for a function signature and the SFT exit weights
for a standard-input program. It uses one target, one adapter and one
generation per request. It does not inspect test results or choose per ID.

Freeze 12 further October–December 2024 v5 problems, two Easy and four
Medium per interface. Exclude all v6 and R4 screen IDs, LeetCode training
overlaps, and tasks with unsuitable content. Evaluate SFT T=2, ORPO T=2,
and matched SFT T=1 in one rotated run at the same 768-token and six-second
limits. The routed result is the output and measured generation time for
the arm selected by the known interface. Actual selection in a request
runner requires a follow-up integration check; the initial test estimates
that fixed policy without generating duplicate traces.

To advance, the routed policy must solve at least two more problems than
matched T=1, including a Medium gain, and at least one more overall than
both single T=2 adapters. It must solve at least as many by six seconds as
matched T=1 and at least one more than SFT T=2. Report the selected results
by interface. A negative closes this adapter pair as a routing recipe.
If it passes, run additional stock controls and train the corresponding
one-pass ORPO arm to separate routing from repeated depth. A successful
routing policy needs its own untouched confirmation, because R4 already
used the original sealed cohort.

## Reproduce

Start with the R4 artifacts in `$R4` from the
[reproduction guide](REASONING_OUTCOME_REPRO.md). Repeat the `freeze`
command with `--out "$WORK/screen-cohort"` and add
`--prior-screen "$R4/screen-cohort/cohort.json"`. This procedure fixes the
cohort to `fc3ab1ca903945e415539c6aa69701ac1a8d2e70d4db40d87efe5c8404e5278c`.
Then run:

```sh
python -m loopedminicpm.reasoning_outcome_eval generate --target "$BASE" --adapter "$LOOP" \
  --data "$R4/pairs.json" --cohort "$WORK/screen-cohort" --out "$WORK/screen" \
  --sft "$R4/sft/step-48" --orpo "$R4/orpo/step-48" --sft-t1 "$R4/matched-t1/step-48" \
  --matched-parent "$R4/matched-t1-parent/step-80" --mode sft --mode orpo --mode sft_t1
```

Score `$WORK/screen` in the same offline Docker judge, then:

```sh
python -m loopedminicpm.reasoning_outcome_eval route --cohort "$WORK/screen-cohort" \
  --run "$WORK/screen" --out "$WORK/screen.json"
```
