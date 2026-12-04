# R4 code outcome continuation

2026-12-04 · Apple M5 Pro 64 GiB · MLX 0.32.5. See the
[plan](research/REASONING_OUTCOME_PLAN.md) and [reproduction steps](research/REASONING_OUTCOME_REPRO.md).

## Data and fit

The frozen R3 model generated one completion for each of 64 previously
unused function problems from the [pinned LeetCode training data](https://huggingface.co/datasets/newfacade/LeetCodeDataset/blob/215604aeed660029df7de2fea5a4d7b6ed476a08/LeetCodeDataset-train.jsonl).
Each generation started just after the same reference plan used for the
chosen solution. Comparisons used 8–16 sampled source assertions per
problem. We retained the 20 wrong-return programs as negatives: 16 in
training and four in loss validation. Of the others, 25 passed, 11 did
not reach a valid entry point, six failed at runtime, and two timed out.
The positive answers had passed the same sampled tests. The explanations
are excerpts associated with the reference programs and were not tested
as standalone plans.

Both arms followed the same sequence of 16 positives and eight replay
examples for two epochs. The same frozen MiniCPM and R3 mixer were used;
each arm updated only the 393,216 weights of the exit adapter. The ORPO arm
used the [reference-free odds penalty](https://arxiv.org/abs/2403.07691)
on the code response after the native thinking boundary. It backpropagated
through the rejected answer in addition to the chosen answer.

| T=2 variant | Updates | Training forward tokens | Run seconds | Peak MLX GiB | Chosen code NLL (4 tasks) | Mean chosen minus rejected log odds (4 tasks) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R3 parent | — | — | — | — | 0.244 | -0.881 |
| SFT | 48 | 31,676 | 51.10 | 13.84 | 0.180 | -0.146 |
| ORPO | 48 | 51,990 | 73.83 | 17.20 | 0.200 | -0.231 |

Both saved checkpoints reproduced their final model logits exactly on
reload and differed from the initial logits. Neither objective ranked
the verified positive higher on more than one of the four paired loss
validation tasks at the final checkpoint. This tiny conditional likelihood
sample is not a measure of delivered program correctness.

## Independent objective screen

Twelve unused tasks came from the pinned [LiveCodeBench v5 increment](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test5.jsonl).
They span October–December 2024 with two Easy and four Medium per
interface. The selection excluded all v6 IDs and LeetCode overlaps;
recreating the prompt, manifest, and judge files reproduced their bytes.
Model pretraining overlap is unknown. Each arm saw the same native thinking
prompt and generated up to 768 tokens. Arm order rotated by task. The pinned
offline judge independently executed the final program and the program
available at six seconds. Prefill counts toward the latency.

| T=2 variant | Function solved / 6 | Standard-input solved / 6 | All solved / 12 | Solved by 6 s / 12 | Closed thinking / 12 | Median generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R3 parent | 1 | 3 | 4 | 4 | 12 | 3.41 |
| SFT | 3 | 4 | 7 | 4 | 12 | 3.89 |
| ORPO | 4 | 2 | 6 | 6 | 6 | 8.11 |

SFT kept all four of the parent's successes and added three. It passed
the predeclared continuation condition over the R3 parent. ORPO added
three function successes relative to the parent and delivered all its six
solved cases by the deadline. It lost one standard-input success and failed
to close thinking on six cases. Compared with SFT it had one more function
success and one fewer total, so it did not meet the preference gate.
Only SFT advanced to the matched one-pass comparison.

## Matched depth screen

The one-pass control trained on the same mixed 80 examples as R3, then
continued on the same positive and replay schedule for 48 updates. Each
depth updated 393,216 parameters. The one-pass control used four attention
output projections and the two-pass candidate used the loop exit. This
matches capacity, data, and training duration in updates; the trainable
locations differ because there is no repeat exit in a one-pass model.

| Variant | Function solved / 6 | Standard-input solved / 6 | All solved / 12 | Medium solved / 8 | Solved by 6 s / 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock T=1 | 1 | 1 | 2 | 0 | 1 |
| Original loop T=2 | 1 | 1 | 2 | 0 | 1 |
| Matched SFT T=1 | 1 | 3 | 4 | 1 | 4 |
| R4 SFT T=2 | 3 | 4 | 7 | 4 | 4 |

Relative to matched T=1, T=2 gained four tasks and lost one, for a net
three. The gains included one additional function task by six seconds, but
T=2 lost one standard-input timed solve. Both paid-gate controls remained
below the trained candidate on this screen. This passed the development
gate and admitted the exact same weights to the original 24-case
confirmation. This result reuses the R4 development cohort for the depth
comparison; the confirmation is the independent generalization test.

The model CLI loaded the R4 SFT checkpoint and reproduced the screen's
185 token IDs and final code on `leetcode:3639`. The CLI rejected the
original v0.2 draft when paired with the new checkpoint. A negative
screen receipt could not start confirmation.

## Original sealed confirmation

All four locked inputs kept their screen checkpoint identities and ran
once on the original 24 unused v6 cases. The official offline judge
scored all 96 completions. Timing varied during the run, so the six-second
counts describe this run rather than an isolated repeat of serving speed.

| Variant | Function solved / 9 | Standard-input solved / 15 | All solved / 24 | Medium solved / 12 | Solved by 6 s / 24 | Median generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock T=1 | 4 | 7 | 11 | 1 | 7 | 9.12 |
| Original loop T=2 | 2 | 4 | 6 | 0 | 5 | 10.61 |
| Matched SFT T=1 | 4 | 10 | 14 | 4 | 12 | 3.87 |
| R4 SFT T=2 | 4 | 11 | 15 | 5 | 14 | 4.85 |

The candidate retained every matched T=1 success and added `atcoder:abc388_c`.
The paired difference is one solve; the earlier three-solve development
margin did not replicate. The candidate did pass more cases in six
seconds, although its median completion took longer than matched T=1.
The evidence supports the trained recipe over either untreated arm on this
cohort, with much less evidence for a repeated-depth advantage after
matching training. No paid continuation or new DSpark was triggered;
Vast cost stayed USD 0.00. The locked confirmation is now used and cannot
act as a fresh cohort for a subsequent model.

## Identities

- Collection manifest: `a82b851ff57dd9353cf0b539c23cae001f64636e4812ef1fa430aa16e4a9f8dd`
- Pair data: `e27c95b6a26e5e9cf835f3f263f0d8ad026a310f65e353a31102c8787f6f37d3`
- Objective screen: `39265cc1d38444b18c7b1f3ca71a7549eb9c9a0012fb641c25e5e27830c5bc8d`
- Confirmation: `462ac4b81cd63b99efc20cb06ad2aec763b7f10cc5f652b1c3079957309f5ce6`
- Confirmation scores: `53bb560a8e40061d6e5aa8ff99c327df44ab495a52745ff86e9a8176e23f9aa7`
- SFT T=2 weights: `b928d5d098f611794ac3e48fc6a3137ea8f6054db237d7f149a1272158411368`
- ORPO T=2 weights: `6ba11b8c707707683bad992fd15be2ca3babf83a2be70198dffbff9e9d8ffc9c`
- Matched SFT T=1 weights: `2d465e100a4b138eac6c6f9baced051e31e4442d1dbdcf3dbd30a57f99ddf6ac`
- Raw scores, traces and run receipts: `.planning/loopedminicpm/skill-depth/code-outcomes-r4/`.
