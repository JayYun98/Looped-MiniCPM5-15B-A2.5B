# R4 same-plan code outcome continuation

## Goal and candidate

The goal remains a MiniCPM loop that solves more previously untested
problems at the same token and time budgets, with a compatible draft.
R3 closed thinking on 6/6 function prompts instead of 1/6, but solved the
same one. R4 tests whether the loop exit benefits from explicit negative
evidence about code outcomes over a continuation on the same positives.

Use one frozen R3 T=2 target and a verified LeetCode reference's plan to
generate each competing answer. Only a compiled program with the expected
entry point and a mismatched return value qualifies as a negative. Both
programs see the same question and referenced plan. The reference passed
the sampled source test suite. The model never sees those test cases when
generating. This experiment uses paired code outcomes for training and
native MiniCPM thinking for evaluation.

## Fixed comparison

- Freeze 48 training and 16 loss-validation tasks (no intersection with R3
  function training or validation), greedy after the reference's native
  thinking turn through `</think>`; at most 320 new tokens per task.
- Use at least 12 verified training pairs and 4 loss-validation pairs.
  Smaller counts are a collection shortfall. Retain all verdicts.
- For each verified pair update both arms with `0.4 * reasoning CE +
  0.6 * chosen code CE`. The preference arm adds 0.15 times ORPO's odds
  penalty, with mean log probability measured only on the final answer.
  Interleave the same prior standard-input replay after every two pair
  updates. The training pool and schedule are the same in both arms.
  Use two fixed epochs, AdamW at 0.0001, no weight decay, clip at 1.
  Initialize each arm from the exact R3 adapter with a fresh optimizer.
  The preference arm has an extra forward and backward per pair;
  report wall time and train tokens for both arms.
- Primary screen: 12 unused LiveCodeBench v5 tasks from October–December
  2024, two Easy and four Medium per interface, excluding the v6 increment
  and matching LeetCode training methods or descriptions. Use native
  thinking, greedy, 768 generated tokens and six seconds including prefill.
  Score full code with the unchanged official harness.
  Run the R3 parent, SFT, and ORPO in rotating order. Source dates,
  difficulty, problem IDs and overlap exclusions are fixed before the
  first benchmark generation. Do not use test outputs for tuning.
- For a preference claim require ORPO to solve at least two more function
  problems than SFT, at least one more overall than both SFT and the
  parent, and at least as many by six seconds as both. SFT remains a
  separate candidate if it solves at least two more overall than the
  parent with no decrease by six seconds. Report the paired task IDs.
- Paid continuation requires a competitive T=2 result versus stock T=1
  and a matched one-pass adapter, followed by the previously sealed
  confirmation (at least four more solved than the one-pass adapter, a
  Medium win, no speed-budget regression, and no losses against stock in
  aggregate). Preserve the cumulative USD 0.20 hard cap including transfer
  and disk; R4 collection and comparison run on the Mac. A positive target
  can enter the separate official DSpark continuation and output-parity
  evaluation.

If preference separates code likelihoods but native solve counts stay
flat, end this recipe and test a mechanism that can change the chosen
algorithm at generation. Do not expose the sealed confirmation for a
candidate that misses the screen.
