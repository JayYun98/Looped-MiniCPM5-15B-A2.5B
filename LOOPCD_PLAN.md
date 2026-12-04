# LoopCD continuation experiment

**Question.** Does using the one-pass prediction as the amateur improve the released `loopedminicpm` v0.2 on coding problems at an equal token or generation-time budget? This is a transfer of [Yu et al.](https://arxiv.org/abs/2609.24196), without further training of the loop or draft. Their equation gives the greedy scores `z_expert - 0.3 * z_amateur`, filtered to `p_expert >= 0.1 * max(p_expert)`. The [other paper with the same method name](https://arxiv.org/abs/2610.02185) is not the scoring rule for this round.

**Mechanism check.** The two predictions must equal separately decoded T=1 and T=2 at the same prefix. The shared blocks 0–13 run once to form the first exit, and the reference has its own 14-layer suffix KV cache. Check greedy identity at disabled guidance and at least one token change with guidance; record the change rate on the benchmark. The 46 cache slots count actual executions, compared with 32 in T=2.

**LC1.** The official LiveCodeBench `test6.jsonl` increment, February–April 2025. Pick two easy and two medium questions from each month by ascending SHA-256 of `loopedminicpm-loopcd-lcb-v1:<platform>:<question_id>`. Fixed 12 items. Greedy, no reasoning turn, 768 completion tokens, Python code. Report original LiveCodeBench runtime-test pass at 768 tokens and under a 6-second per-request generation deadline replayed from token timestamps (prompt prefill included; grading and model load excluded). No Hard score in this round. The cohort is not contamination-controlled for MiniCPM5. Use only a fixed `λ=0.3, α=0.1`, no tuning on this cohort.

| Condition | Target |
| --- | --- |
| `stock` | T=1, frozen original |
| `lora` | T=1, 135,168-parameter attention output LoRA, replaying v0.2's 40 SFT records and objective |
| `loop_init` | T=2 with the same 0.05 initial blend and RMS bound, before SFT |
| `loop` | T=2 with released v0.2 adapter, 133,120 parameters |
| `loopcd` | Same trained T=2 with LoopCD; T=1 is the amateur |

**TB1.** Advance to a fixed 10–15 task Terminal-Bench pilot only if LoopCD improves the LiveCodeBench result without sacrificing the equal-time result, and running the agent uses the same treatment. Existing DSpark does not verify the guided distribution. Exclude DSpark from all comparisons in this round. No rented resources or external publication.

**LC1a (registered after LC1, before rerunning).** Five of six medium questions in both `loop` and `loopcd` stopped at the 768-token limit without extractable code. To test whether the cap masked a result, repeat the first two medium questions in the frozen run order (`atcoder:abc400_c` and `leetcode:3743`) for these two conditions with a 2,048-token limit. Keep the prompt, decode parameters, and 6-second deadline. Treat this as a diagnostic on the same questions; keep LC1 and its Terminal-Bench gate unchanged.
