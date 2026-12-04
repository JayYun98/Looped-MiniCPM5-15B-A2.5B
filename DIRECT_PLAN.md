# Direct coding continuation

## Goal and evidence

Improve coding correctness on the frozen MiniCPM5 base at the same token and time limits, keep math usable, and recover generation time with a draft verified against the selected target. Starting point: the v0.2 recurrent adapter and [LoopCD pilot](LOOPCD_RESULTS.md). Prior pilot medium failures were usually long prose without an extractable program, even on two prompts with 2,048 tokens.

The [Titus continuation](https://github.com/jasontitus/loopedqwen-next) freezes its inherited loop and adds Direct supervision with a retention term on other prompts. The [LFM3 recipe](https://huggingface.co/vaultpls/LFM3-1.7B-Looped-Distilled) instead distills a learned bridge into a static expanded target. Use the former idea first, since the deployable MiniCPM target already has a loop and a draft path.

## Candidate contracts

| ID | Change and predicted result | Distinguishing control |
| --- | --- | --- |
| D0 | Seed the assistant with a Python code fence. If starting prose is the main blocker, this recovers code and runtime passes without learning. | Same prompt and model without the fence; also test the prefix on stock T=1. |
| D1 | Add suffix attention LoRA to the frozen v0.2 target. Supervise short accepted Python programs and emphasize the first eight assistant tokens; interleave original-target KL on math prompts. If weights learn more than format, runtime passes should exceed D0 and a T=1 model with the same LoRA capacity and examples. | The original T=2, stock T=1 with and without D0, and matched T=1 SFT. Keep the loop mixer and vocabulary head frozen. |
| S1 | Capture short exact teacher responses from eligible public draft v2 requests and continue the official DSpark feature projector. Batch proposal verification, replay uncertain batches with the ordinary single-token cache shape, and measure against the frozen target alone. | Compare the official projector and the continued projector at the same verifier; compare the verifier with target-only greedy. Acceptance is a diagnostic. |

APPS training is from the pinned 2021 public benchmark training split. Screen reference programs in offline Docker against a subset of their own tests; keep the LiveCodeBench prompts and test data outside all training. The previously examined 12 LiveCodeBench questions can be used for diagnosis and checkpoint selection. Freeze an unused cohort of 24 from the same v6 increment by hash, four each of easy and medium per month from January to March 2025, before evaluating the candidates. April had insufficient unused cases for these quotas. Compare greedy, 768-token and six-second pass counts with the same tester, prompt format and Mac. Count an assistant seed as supplied context. Run the math control on held-out GSM8K. No post-release contamination claim.

Choose the same SFT step for both depths by the lower sum of their two APPS validation NLLs. Development LCB mode selection ranks number of passes at the token limit, then the number within 6 seconds, then lower total elapsed time. The goal for a substantial result on the 24 unused cases is at least four extra passes against the strongest stock T=1 configuration at the token limit and three extra at the time limit, with at most one fewer correct answer out of 12 math requests. Evaluate the selected SFT variant on the unused cohort with the strongest development-selected baseline; retain the scope of a single-seed pilot unless independently confirmed.

For S1, require exact served greedy token IDs in the measured cohort and at least 10% lower median paired elapsed time against the same target with no draft. Use a small ladder of checkpoints before scaling; 10,000 optimizer steps are a possible scale point, not evidence of speed or a substitute for held-out generation. The draft v2 stage contains request candidates only, not the full selected corpus. Distinguish exact completed events, exact capped prefixes, usable anchors, and optimizer updates. Run the pilot locally. If real validation points to a longer continuation, the current cumulative rental cap is USD 0.20 including compute, storage, and traffic. Keep verification on the Mac and transfer only the fitted projector back.

## Operational bounds

Run MLX stages serially on the existing Mac. Allow one bounded switch of the target supervision recipe if the new result identifies a different failure mechanism. Stop increasing draft steps if token parity fails or matched timing and validation do not justify scaling. Reuse the pinned official Python judge in a disposable networkless container. Keep generated data, run logs and weights under the ignored experiment directory.

## D2: restore a short thinking turn

D1 at step 88 produced a closed code fence on all development requests and reduced T=2 tokens from 5,273 to 987. Correctness fell from six to four and no medium problem was recovered. Formatting is no longer the main missing step. Compare stock T=1, original T=2, and Direct-SFT T=2 with their native MiniCPM thinking turn, allowing at most 128 generated planning tokens before explicitly closing the turn. The cap and the six-second clock include planning; only the answer after the close is graded. Use the same 12 development questions and the earlier rankings. Do not tune the cap on the unused cohort. Draft v2 continues the selected two-pass checkpoint on its ordinary greedy endpoint; it does not verify forced transition tokens in D2.

## S1: exact prefix pilot

The EOS-only scans obtained one completion out of 27 training attempts at 160 tokens and 11 out of 39 at 384. They could not cheaply populate all three splits and were stopped. Retain both journals; use 24/6/6 staged requests to collect up to 128 exact tokens per request for a separate pilot. Treat a right-censored sequence as teacher labels through token 128. Never append a synthetic EOS or count it as a completed Draft Dataset v2 event. Check normal greedy replay against the captured token span before interpreting draft parity or elapsed time. A claim about drafts on long continuations still requires separate evidence.

## S2: defer synchronization without batching the target shapes

All four development outputs diverged with batched verification, including the margin guard. Sequential proposal verification preserved all four outputs but was slower than no draft. Test the same DSpark weights and three-token proposals with single-token target forwards scheduled lazily, removing the explicit synchronization between those forwards before verify. This can save dispatch time without changing input shapes, but it cannot avoid target weight reads and may expose cache dependencies. Run the same four development requests in two rotations against target-only and ordinary sequential verification. Advance only if every token matches and median total time falls at least 10% below target-only; rerun a fresh request set before claiming a serving result. Do not train another checkpoint for this test.
