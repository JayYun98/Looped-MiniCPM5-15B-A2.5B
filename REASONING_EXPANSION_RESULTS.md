# R6 expanded verified supervision

2026-12-04 · Apple M5 Pro, 64 GiB · MLX 0.32.5. See the
[training and evaluation recipe](research/REASONING_SCALE_PLAN.md#r6-local-comparison-if-r5-does-not-advance).

## Training

Each R4 SFT checkpoint continued on 136 new training problems (88 function,
48 standard input) and 16 replay problems. The two update traces contained
the same ordered IDs, with each of the 152 problems appearing twice, for
304 updates at each depth. All reported losses and gradient norms were
finite and both final checkpoint hashes matched their saved manifests.
Reference programs passed sampled source tests. The short plan and code were
supervised together; the evaluation changes data coverage and update count
at the same time. Only the 393,216-parameter adapters were trained, at
different locations for the two depths as in R4.

| Depth | Reasoning NLL, parent → step 304 | Code NLL, parent → step 304 | Run seconds | Peak MLX GiB |
| --- | ---: | ---: | ---: | ---: |
| T=1 | 1.052 → 0.952 | 0.172 → 0.150 | 380.65 | 14.86 |
| T=2 | 1.161 → 1.034 | 0.176 → 0.159 | 375.16 | 13.77 |

The loss checks used 20 separate source problems; final step 304 was fixed
for the generation comparison. Both depths improved their conditional
losses, which do not measure whether a newly generated program passes.

## Fresh LiveCodeBench v5 screen

The 12 questions included two Easy and four Medium per interface and no
question IDs from earlier screens or the v6 increment. The same greedy
settings, native thinking template, 768-token cap, six-second deadline,
and offline judge applied to all arms. Each arm attempted every question;
the order rotated. The timings include prefill on a shared Mac.

| Arm | Function / 6 | Standard input / 6 | Total / 12 | Medium / 8 | Correct by 6 s / 12 | Closed thinking / 12 | Median tokens / seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R4 SFT T=2 | 3 | 1 | 4 | 1 | 4 | 8 | 414 / 6.08 |
| R6 SFT T=1 | 2 | 1 | 3 | 1 | 3 | 12 | 254.5 / 3.63 |
| R6 SFT T=2 | 3 | 2 | 5 | 2 | 3 | 12 | 301 / 4.10 |

R6 T=2 kept every R4 solve and added `atcoder:abc386_c` (Medium standard
input, 8.35 s). It also kept every matched T=1 solve and added two, so
the depth screen passed. The continuation screen failed: the gain over
R4 was one solve and `leetcode:3659` crossed from 5.98 to 6.26 seconds,
leaving one fewer timed solve. Median generation still got shorter,
as the two expanded models closed thinking on all six standard-input
questions, compared with two on the parent. These timing results are
descriptive and do not establish isolated serving throughput.

Keep R4 as the research checkpoint and preserve both R6 weights locally.
No new confirmation cohort, Vast rental, or DSpark continuation was
triggered. A no-training follow-up tests a different inference mechanism:
[hidden guidance before the suffix](research/REASONING_HIDDEN_PLAN.md).

## Identities

- Corpus: `52071936803e703feb27a54130a50e3eab88e7c3b05f37c7c1ad741af46a9d72`
- Screen: `67774700e77f2c7e216b9c1c2a0b704cf429b8748e5c5393b5da0c006eed7206`
- Screen scores: `3b13c6f9d6f46ff91fce1a374d7b975b48c18688a5935e71538a9b760db0b11d`
- Expanded T=1 weights: `8e9f42c3e6c78bf4b429ca47174bbb305d17855f89dae3058c2e77142c69e780`
- Expanded T=2 weights: `a87fa88c67a75e8d2d9ee4bc2fe5120a025fa16a0d85e12d8bf392a283e3d9a7`
- Raw local records: `.planning/loopedminicpm/skill-depth/sft-expansion/`.
