# Reasoning supervision pilot

Run on Apple M5 Pro, 64 GiB, MLX 0.32.5, on 2026-12-04. The base was the
pinned OpenBMB MiniCPM5-15B-A2.5B MLX 4-bit checkpoint; the v0.2 loop reused
blocks 10–13. See [the original gate](REASONING_PLAN.md), [reproduction
commands](REASONING_REPRO.md), and [the repeat-exit follow-up](REASONING_EXIT_PLAN.md).

## Training data

The [pinned Open R1 source](https://huggingface.co/datasets/open-r1/codeforces-cots/tree/39ac85c150806230473c70ad72c31f6232fe3f41)
contained 8,133 Python generations. The filter selected 547 candidates.
Of these, 425 passed all selected public/private cases in the local offline
judge (111 mismatches or execution errors and 11 timeouts). Of the passing
candidates, 411 fit the template and token limits. The two arms used the same
160 distinct training problems and 16 validation problems. Their solutions
passed 1,798 and 186 sampled checks, respectively. The median training target
contained 80 reasoning tokens (including the stop marker) and 147.5 code tokens.
Verification covers code on sampled inputs; the reasoning excerpts are
heuristically selected. The reference judge reproduced the verdict file
byte for byte after adding a check against accidental host execution.

## R1: adapt attention in the repeated span

Both arms trained 393,216 parameters for 160 steps, in the same example order.
Reloading the checkpoints reproduced logits exactly for the checked prompt.
The cache check used a split prefill for the same prompt; its greedy choice
matched the full prefill in both arms. The two shapes did not give identical
logits.

| Arm | Reasoning validation NLL, initial → final | Code validation NLL, initial → final | Training and validation wall time |
| --- | ---: | ---: | ---: |
| T=1, sole execution | 2.089 → 1.341 | 0.347 → 0.277 | 202 s |
| T=2, repeat only | 2.021 → 1.902 | 0.331 → 0.305 | 199 s |

The screen used 12 unused [LiveCodeBench v6](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl)
questions, six Easy and six Medium. Both used greedy native thinking and a
768-token output cap, with no forced closure. The six-second score uses only
tokens ready before the deadline, including prefill. A complete answer must
pass the pinned official test runner. Both cohort files, prompts, and test
files reproduced byte for byte.

| Arm | Solved | Medium solved | Solved within 6 s | Closed thinking | Median tokens | Median wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T=1 + SFT | 4/12 | 0/6 | 4/12 | 11/12 | 134.5 | 2.36 s |
| T=2 + SFT | 5/12 | 1/6 | 0/12 | 5/12 | 768 | 12.16 s |

Two questions were solved only by T=2 and one only by T=1. All seven
unclosed T=2 turns hit the cap. None of the T=2 answers fit in six seconds.
The one-problem lead did not meet the predeclared +2 screen threshold.
Untrained stock arms and the locked 24-question confirmation were not run
for R1. This tests a specific recipe under a 768-token cap; it does not
establish what would happen given more output tokens or other supervision.

## R2: adapt the repeat exit

The new adapter bypassed the frozen mixer's RMS cap while leaving the v0.2
blend in place. For the same first 40 training problems, the median paired
gradient-norm ratio relative to R1 T=2 was 21.1. It used 393,216 parameters
and 80 updates, and improved the validation reasoning NLL from 2.021 to
1.355 and the code NLL from 0.331 to 0.274. This passed its loss gate. The
checkpoint reloaded with exact logits on the checked prompt and the same
greedy choice with split prefill. Training and validation took 96.8 seconds.

The fixed comparison was against the R1 T=1 checkpoint from step 80, with
the same seen examples and the same 12-question screen. The adapter
locations differ, so the comparison is a practical control.

| Arm | Solved | Medium solved | Solved within 6 s | Closed thinking | Median tokens | Median wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T=1 + SFT | 3/12 | 0/6 | 3/12 | 9/12 | 152.5 | 2.47 s |
| T=2 + exit SFT | 4/12 | 1/6 | 4/12 | 4/12 | 768 | 11.21 s |

The four successful T=2 solutions all fit in six seconds. Its eight other
generations did not close thinking by 768 tokens. This arm solved four of
the six standard-input tasks and none of the six function-signature tasks.
The training corpus contains only standard-input tasks, so transfer to
the function-signature interface remains a concrete uncertainty.

## Decision

Neither recipe met the +2/12 screen threshold, and the locked 24 were not
used. No Vast instance was rented (USD 0.00), and no new Direct branch or
draft was trained. The repeat-exit checkpoint remains experimental. Before
scaling the number of updates, the next useful test is a training mixture
with verified solutions in both interfaces and measurement of native thinking
closure by interface. Keep the locked confirmation for a candidate that
passes screening.

The original v0.2 runtime check still passed: exact shared and independent
LoopCD paths across five cached chunks and greedy parity with the existing
paired DSpark draft on the checked prompt. This check does not validate a
draft for either reasoning adapter.

## Run identity

- Training corpus SHA-256: `55ba1235aa56aaf305749caffa04e4f3adddddb10ba211cbf1d8067b0e5d4ca8`
- Screen cohort SHA-256: `72e4e6cc5801e5197d5da32304276fdece2f1333a3dcbe11cad943c4b82d8dab`
- Locked confirmation cohort SHA-256: `462ac4b81cd63b99efc20cb06ad2aec763b7f10cc5f652b1c3079957309f5ce6`
- Local receipts: `.planning/loopedminicpm/skill-depth/` at the workspace root.
