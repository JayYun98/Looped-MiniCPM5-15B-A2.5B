# R7 hidden guidance on MiniCPM5

2026-12-04 · Apple M5 Pro, 64 GiB · MLX 0.32.5.
[Fixed settings and reproduction](research/REASONING_HIDDEN_PLAN.md).

R4 stays frozen in all four arms. The hidden variant contrasts the first
execution's exit with the final mixed state, then runs one suffix using
[the hidden-state rule in Liu et al.](https://arxiv.org/abs/2610.02185).
The logit control uses the earlier project variant and its plausibility
filter. Both strengths were set before generation; there was no sweep.

In a separate 284-token native-thinking prompt, all 32 cached offsets
tracked the processed prefix across prefill chunks and a single-token
step. Guidance changed the hidden state, and two ordinary runs before
and after that probe matched exactly. The hidden mode uses 32 KV slots
versus 46 for the logit variant and does not need the second vocabulary
projection. Those counts describe the forward graph.

## Fresh LiveCodeBench v5 screen

The 12 tasks had two Easy and four Medium per interface. None appeared in
the three prior v5 screens or in v6. All 48 greedy completions used the
same 768-token cap and six-second deadline and were judged in the same
offline container. Generation time includes prefill; condition order
rotated on the shared Mac.

| R4 condition | Solved / 12 | Medium / 8 | Solved in 6 s / 12 | Closed thinking / 12 | Generated tokens | Total generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched SFT T=1 | 1 | 0 | 1 | 12 | 3,395 | 42.56 |
| SFT T=2, unguided | 2 | 0 | 2 | 11 | 4,409 | 60.83 |
| SFT T=2, logit guidance | 2 | 0 | 2 | 12 | 3,007 | 59.83 |
| SFT T=2, hidden guidance | 2 | 0 | 2 | 10 | 4,998 | 68.00 |

Both guided variants changed the full output token sequence on all 12
tasks and kept exactly the same solved set as ordinary T=2, one function
and one standard-input task. Hidden guidance generated 13.4% more tokens
and took 11.8% more time than unguided T=2 in this run. It processed
73.5 generated tokens per elapsed second across the workload versus 50.3
for the logit variant, but the longer outputs kept the hidden variant from
finishing the workload sooner. These single-run rates include prefill.

The gain required for an independent confirmation did not appear. Keep
both guidance modes opt-in. No paid training, new paired draft, or
Terminal-Bench run was triggered. This result is scoped to greedy
generation at one strength on this checkpoint and cohort.

## Identities

- Screen: `34769b28754e5a6bc486f2b783815150393adfcab02602c43dbf2e9068c9f686`
- Screen scores: `596c82599050fb83b060b8d7b7c019c6cd9bb88996eacea66b94292ce6530801`
- Checkpoints: exact [R4 SFT T=1 and T=2](REASONING_OUTCOME_RESULTS.md#identities).
- Raw local records: `.planning/loopedminicpm/skill-depth/hidden-guidance/`.
