# R7 hidden LoopCD at the trained repeat exit

The [original logit LoopCD pilot](LOOPCD_RESULTS.md) ran the suffix twice
and did not change the verdicts. [Liu et al., Equation 2](https://arxiv.org/html/2610.02185v1#S3.SS1)
extrapolate the state before a single suffix pass. Let `first` be the
hidden state after the first execution of the shared span, and let
`mixed` be the normal trained R4 state after the second execution and
its learned exit. Obtain `mixed + 0.3 * (mixed - first)` in FP32 and cast
back before executing blocks 14–27 once. Apply this rule in prefill and
decoding, using the usual 32 KV slots. The extra operation changes the
entire suffix state, including the cached keys and values of the prefix.
It requires no new weights, vocabulary pass, or second suffix cache.

R4 kept more correct answers within six seconds than R6 on the R6 screen,
so use the unchanged R4 checkpoints. Compare matched SFT T=1, R4 SFT
T=2, the existing logit guided T=2 (`strength=0.3`, plausibility 0.1),
and the new hidden guided T=2 (`strength=0.3`). The two strengths are
configuration constants for different formulas. Use a new balanced
12-case v5 screen after excluding the three prior v5 screens, all v6
IDs and the identified training overlaps. Rotate all four conditions.
Use the same native thinking template, greedy 768-token cap, cumulative
six-second measurement including prefill, and pinned offline judge.

To advance, the hidden arm must solve at least two more cases than each
of the unguided arms, improve Medium versus unguided T=2, and match or
exceed both unguided six-second counts. Report paired answer changes and
time separately; don't infer an end-to-end speedup from the shorter
computation graph. Only an independent confirmation would open training
a new DSpark on the guided target.

## Reproduce

Repeat the [R6 cohort freeze](REASONING_SCALE_PLAN.md#r6-local-comparison-if-r5-does-not-advance)
with a fresh output directory and the additional
`--prior-expansion "$R6/screen-cohort/cohort.json"` exclusion. `R6` is the
R6 work directory and `R4` contains the two [original SFT checkpoints](REASONING_OUTCOME_REPRO.md).
The frozen screen SHA-256 is `34769b28754e5a6bc486f2b783815150393adfcab02602c43dbf2e9068c9f686`.

```sh
python -m loopedminicpm.reasoning_hidden evaluate --target "$BASE" --adapter "$LOOP" \
  --t1 "$R4/matched-t1/step-48" --t2 "$R4/sft/step-48" \
  --cohort "$WORK/screen-cohort" --out "$WORK/screen"
# Run the offline judge from REASONING_REPRO.md, then:
python -m loopedminicpm.reasoning_hidden summarize --cohort "$WORK/screen-cohort" \
  --run "$WORK/screen" --out "$WORK/screen.json"
```
