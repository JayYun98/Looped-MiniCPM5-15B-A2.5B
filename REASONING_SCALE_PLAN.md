# Conditional SFT and DSpark continuation

Use only a two-pass checkpoint that passed the untouched confirmation
against matched SFT T=1 and both original depths. Save the four-arm
confirmation before scheduling a longer run. Treat its prompts as used
afterward; a new checkpoint needs a separate fixed evaluation.

## SFT continuation

- Prepare a distinct, verified train/validation mix on the Mac from the
  pinned function and standard-input source pools. Preserve group and date
  exclusions. Add more verified solutions before increasing epoch count.
  Keep both interfaces and retain the existing R4 SFT checkpoint as a
  control. Pick checkpoint steps using loss validation before reading the
  next benchmark results.
- Continue only the exit projections with a fresh optimizer. Stage the
  source, token arrays, parent checkpoint and manifest before renting.
  The remote job may fetch the pinned public upstream weights. Do not
  copy credentials, private prompts, or the 9.2 GB local base file.
- Measure real memory, first-update loss and throughput before a long
  sequence. Atomically record the latest usable adapter in a distinct
  checkpoint directory and transfer only small adapter files and logs.
  Measure a reload and retrieve the local verified hash before teardown.
- Treat CUDA and quantized backward support as unverified until the
  first real update. A failed bring-up is not evidence about model
  quality. Use the cumulative USD 0.20 limit with GPU, disk, transfer and
  startup time, plus a shutdown margin. Requery any offer before use.

The selection excludes 288 prior problem IDs. The new training split has
88 function and 48 standard-input problems. There are 20 separate loss
validation problems. The same 16 R4 positives enter as replay. Two epochs
give 304 optimizer updates. The token corpus SHA-256 is
`52071936803e703feb27a54130a50e3eab88e7c3b05f37c7c1ad741af46a9d72`.

Set `R1`, `R3`, and `R4` to the work directories from the [R1](REASONING_REPRO.md),
[R3](REASONING_MIX_REPRO.md), and [R4](REASONING_OUTCOME_REPRO.md) recipes.
Use absolute paths for the new `WORK` directory and the model inputs.

```sh
python -m loopedminicpm.reasoning_expand build --target "$BASE" --r1 "$R1" \
  --r3 "$R3" --r4 "$R4" --out "$WORK/verified.json"
python -m loopedminicpm.reasoning_expand train --target "$BASE" --adapter "$LOOP" \
  --parent "$R4/sft/step-48" --data "$WORK/verified.json" \
  --confirmation "$R4/confirm.json" --steps 304 --out "$WORK/continued"
```

Training emits an atomic weights checkpoint after the first update,
then at step 32, the first epoch boundary, and the configured last step.
These checkpoints are weights-only. The `--confirmation` guard verifies
the gate and parent before importing the GPU runtime. A listing checked
during preparation estimated about USD 0.072 for 30 minutes on a verified
24 GiB RTX 3090 with zero listed transfer fees. That was a read-only spot
quote and did not reserve capacity or verify CUDA kernels.

## R6 local comparison if R5 does not advance

R4 did not clear paid confirmation. The expanded corpus can still test a
specific hypothesis on the Mac: the small outcome corpus narrowed the
benefit to a few problems, and a larger verified mix can improve behavior
after the same optimizer update count at each depth. This changes both
the number of source examples and the step count. It does not isolate an
effect of additional steps alone.

Start from both exact R4 SFT weights. Use the same 136 new training
problems, 16 replay problems, group order and 304 updates. Score only the
final checkpoints and the unexpanded R4 T=2 on another frozen 12-case v5
cohort, excluding the R4 and R5 v5 screens and all v6 IDs. The exact
manifest hash is `67774700e77f2c7e216b9c1c2a0b704cf429b8748e5c5393b5da0c006eed7206`.
All three arms use the same 768-token and six-second limits. A candidate
must improve by at least two solves over both controls, gain on Medium
against matched T=1, and match or beat both six-second counts. A passing
screen enables new confirmation, not a release claim or an automatic rental.

For the local run, omit `--confirmation` in the training command above;
use `--passes 1 --parent "$R4/matched-t1/step-48"` for the counterpart.
The cohort is made with the [R5 freeze recipe](REASONING_ROUTE_PLAN.md)
plus `--prior-route "$R5/screen-cohort/cohort.json"`. Score the resulting
run with the same offline Docker judge before calling `summarize`:

```sh
python -m loopedminicpm.reasoning_expand evaluate --target "$BASE" --adapter "$LOOP" \
  --parent "$R4/sft/step-48" --t1 "$WORK/t1/step-304" --t2 "$WORK/t2/step-304" \
  --cohort "$WORK/screen-cohort" --out "$WORK/screen"
python -m loopedminicpm.reasoning_expand summarize --cohort "$WORK/screen-cohort" \
  --run "$WORK/screen" --out "$WORK/screen.json"
```

## Paired draft

- Use the pinned OpenBMB DSpark weights and the verified Draft Dataset v2
  request stage. Regenerate teacher tokens and hidden states against the
  exact new target, using its native thinking template and the same five
  tap IDs. Record complete responses and retained capped prefixes separately.
  Keep capture, loss validation, and held-out timing splits disjoint.
- Start with the cached projector continuation and compare the official
  draft, the continued draft, and target-only greedy. Check the actual
  exported weights, exact generated IDs, cache rollback, acceptance
  denominator, and full wall time with prefill. Select the proposal width
  and checkpoint only on validation. Increase toward 10,000 updates only
  if new data and served validation justify it.
- For a speed claim require every held-out greedy sequence to match and
  a repeatable wall-time reduction. A better acceptance proxy without
  faster equivalent serving does not promote the draft.
