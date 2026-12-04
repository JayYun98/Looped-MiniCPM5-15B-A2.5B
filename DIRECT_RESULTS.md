# MiniCPM5 Direct continuation and draft experiments

2026-12-04 · Apple M5 Pro, 64 GiB · Python 3.12.8 · MLX 0.32.5 · USD 0 in rentals.
[Decision rules](DIRECT_PLAN.md) and [starting model results](RESULTS.md).

## Training and development

The [APPS training split](https://huggingface.co/datasets/codeparrot/apps/tree/4e6e3a80cd104a48bf29c51eae491bbb4d9b33fc) provided 192 accepted training references (96 function and 96 standard input) and 24 separate validation references. The pinned raw train file hash is `45e82ef22ed8e7c0c04d881a21b923e9dd233157896b0b8d5b3493e887499cae`. The reference programs passed up to six APPS tests in the offline tester. This screen does not establish that these programs pass all APPS tests.

Both depths used the same 176 updates (132 Direct examples, 44 GSM8K retention examples, seed 1429, AdamW at 0.0003). The original 192-step configuration needed more complete standard-input sequences than fit the 768-token limit; there were 93 function and 70 standard-input training candidates and 15 usable validation rows. The two depths used the same sequence of examples. The base, vocabulary head, and recurrent mixer remained frozen. Each run fitted 393,216 parameters in four attention output projections. The Direct loss counts the first eight response tokens twice. Retention uses twice the original target's top-64 KL, plus 0.15 times the reference cross entropy, on a math prompt every fourth step.

| Depth | APPS validation NLL before SFT | Step 88 | Step 176 | Total fit and checkpoint time |
| --- | ---: | ---: | ---: | ---: |
| T=1 | 1.2928 | 0.9391 | 1.0462 | 116.77 s |
| T=2 | 1.1865 | 0.9275 | 0.9148 | 147.18 s |

Step 88 was chosen for the equal-update comparison by the sum of the validation NLLs. Both checkpoints reloaded their fitted tensors exactly. Neither lower NLL nor the ability to produce a Python fence establishes program correctness.

| Development condition | Passed by 768 tokens | Passed by 6 s | Total generated tokens | Total generation time |
| --- | ---: | ---: | ---: | ---: |
| Original T=1 | 6/12 | 6/12 | 4,892 | 71.33 s |
| Original T=2 | 6/12 | 5/12 | 5,273 | 84.24 s |
| T=1 with supplied code fence | 5/12 | 5/12 | — | 55.93 s |
| T=2 with supplied code fence | 5/12 | 5/12 | — | 70.29 s |
| Direct T=1, step 88 | 4/12 | 4/12 | 1,672 | 33.47 s |
| Direct T=2, step 88 | 4/12 | 4/12 | 987 | 22.92 s |

The untreated results come from the earlier LoopCD run. These totals are separate local passes, useful for separating clearly shorter output from correctness. They are not a controlled multi-run throughput result. Both Direct conditions produced fenced code on all twelve items, but they lost two formerly correct items each. All six medium problems remained unsolved in these six conditions. One Direct program repeatedly queued the same cells until the judge's cgroup killed it; it is counted as failing with the confirmed memory limit.

### Short thinking pivot

| Development condition with the 128-token planning limit | Passed by 768 tokens | Passed by 6 s | Total generated tokens | Total generation time |
| --- | ---: | ---: | ---: | ---: |
| Original T=1 | 5/12 | 2/12 | 5,374 | 120.22 s |
| Original T=2 | 6/12 | 1/12 | 5,467 | 138.78 s |
| Direct T=2 | 3/12 | 3/12 | 2,233 | 58.67 s |

The probe counts planning and forced transition tokens against the same token and time caps. It recovered no medium question or increase in total correct answers for the original T=2. None of the thinking conditions advanced. The fixed confirmation retains the Direct T=2 and the original two depths to test the shorter output recipe independently. Absolute times in the later development runs were affected by a concurrent local workload.

## Unused LiveCodeBench cohort

The frozen [test release](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl) subset contains 12 easy and 12 medium tasks. The cohort manifest hash is `e024da7f56501a4d74d5264abca44955360a3f2138c9a6af2d48bc83ff2bdefa`. Each mode attempted every task. The six-second column grades the response text delivered by that deadline. It does not extrapolate from tokens per second.

| Condition | Passed by 768 tokens (easy + medium) | Passed by 6 s | Generated tokens | Total generation time | GSM8K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original T=1 | 12/24 (9 + 3) | 10/24 | 9,496 | 336.67 s | 10/12 |
| Original T=2 | 12/24 (9 + 3) | 9/24 | 9,294 | 369.80 s | 11/12 |
| Direct T=2, step 88 | 8/24 (7 + 1) | 8/24 | 2,282 | 112.46 s | 10/12 |

The original depths solved exactly the same 12 tasks. Direct T=2 lost four of those tasks and gained none. It reduced the number of outputs with no extractable code from eight to one compared with original T=2, but usually failed after the submitted program was run. Neither the shorter Direct overlay nor the original loop met the correctness gate. A concurrent local inference workload affected elapsed times. Claims of faster serving use a separate repeated measurement against the same target.

The GSM8K check uses twelve fixed test questions and a 224-token cap. The standalone CLI loaded the Direct artifact; the same checkpoint is rejected as a control initialization. The original sequential draft still matched target-only output on the legacy smoke. Continue the new draft on original T=2 because the Direct overlay did not advance.

The next quality candidate would train the second execution of the reused blocks on verified solutions with a short algorithm explanation followed by Python. Supervise matched T=1 and T=2 controls on the same tasks, and retain both math and previously solved training code paths. This tests whether supervision improves the repeated computation itself, after changing the generation format and forcing a short inference plan both failed. [Open R1's CodeForces recipe](https://huggingface.co/blog/open-r1/update-3#code-verifiability-crisis) shows why contest examples need tests beyond the visible samples. Filter by contest date and problem identity before using any such training data, rerun the code against complete offline tests, and hold out a fresh dated LCB set for confirmation. This candidate has not been trained.

## DSpark continuation

The prefix pilot captured 24 train, six validation, and six test traces using the ordinary v0.2 T=2 endpoint. One training response reached EOS; the other 35 traces ended at the 128-token cap. The capture retained no partial trace outside its recorded token span and did not use validation or test traces as training examples. These counts are traces, not optimizer updates or full Draft Dataset v2 events.

Continue the official BF16 DSpark on 512 cached updates. Optimize its 20,971,520 feature projection weights at learning rate `1e-5` using top-64 KL plus `0.25 ×` token cross entropy. The other 61 tensors are unchanged. Steps and validation took 16.42 seconds, after capture and before export, with a peak of 11.63 GiB during the training process. The selected BF16 projector is 41,943,936 bytes with SHA-256 `30bc4987c978df75d0327cf6c8542b8dc5039d235959bce2270ce6364623f9b7`. The full draft reconstructed from that projector reloaded its intended tensors exactly.

| Projector | Greedy draft tokens matched with teacher forcing | Accepted prefix tokens with teacher forcing |
| --- | ---: | ---: |
| Official | 70/84 | 52/84 |
| Step 64 | 68/84 | 58/84 |
| Step 256 | 68/84 | 57/84 |
| Step 512 | 67/84 | 57/84 |

The runtime trial uses step 64 because it matched the start of more draft blocks. Longer training did not improve that proxy. The runtime test compares complete output token IDs and paired elapsed time, since teacher-forced matches do not measure served speed or agreement.

### Draft validation timing

| Mode, four validation prompts | Exact output sequences | Total elapsed |
| --- | ---: | ---: |
| T=2 alone | 4/4 | 8.60 s |
| Official, batched width 5 | 0/4 | 6.10 s |
| Continued, batched width 5 | 0/4 | 6.23 s |
| Continued, margin guard width 5 | 0/4 | 8.59 s |
| Continued, margin guard width 3 | 0/4 | 7.70 s |
| Continued, sequential width 3 | 4/4 | 11.54 s |

Ordinary target replay matched every saved token span. The two batched projectors diverged from target-only at the same positions on all four prompts. The guard delayed some divergences but made no reply exact. Those elapsed times therefore do not demonstrate faster equivalent generation. Use sequential width 3 for the repeated held-out comparison and match the official control to that verifier and width.

### Held-out draft timing

Six draft v2 test prompts and four preselected coding prompts ran three times, with mode order rotated and each request capped at 128 tokens. Generation time includes per-request prefill; model load and warm-up are excluded. All ordinary target captures matched their saved spans and target outputs were stable across repeats. Requests ran alongside another local workload. Compare modes within each repeat.

| Mode | Exact outputs | Median total of ten requests | Per-repeat totals | Accepted proposals |
| --- | ---: | ---: | --- | ---: |
| T=2 alone | 30/30 | 21.58 s | 21.28 / 21.58 / 27.69 s | — |
| Official, sequential width 3 | 30/30 | 28.88 s | 28.88 / 28.11 / 36.91 s | 2,421/3,267 (74.1%) |
| Continued, sequential width 3 | 30/30 | 28.47 s | 28.47 / 28.00 / 36.84 s | 2,427/3,261 (74.4%) |

Sequential verification met the sampled output agreement requirement. The continued draft took 31.9% longer than the target alone by median, and it was slower in every repeat. Additional training did not meaningfully change acceptance or latency against the official draft with the same verifier. Do not increase the training count to 10,000 on this pilot. No instance was rented.

### Deferred synchronization probe

This probe used the same continued draft, three proposals, and four validation prompts. It scheduled the ordinary single-token target forwards without an explicit synchronization between them. All eight outputs matched target-only greedy. The normal replay still matched the saved spans.

| Mode | Exact outputs | Repeat 1 | Repeat 2 | Median total |
| --- | ---: | ---: | ---: | ---: |
| T=2 alone | 8/8 | 23.17 s | 11.74 s | 17.45 s |
| Continued, ordinary sequential width 3 | 8/8 | 20.70 s | 15.14 s | 17.92 s |
| Continued, deferred sequential width 3 | 8/8 | 16.02 s | 15.60 s | 15.81 s |

The median improvement against target-only was 9.4%, below the 10% advancement threshold. The direction reversed on repeat two as the target-only workload became faster. This probe does not establish a speedup. The tested Direct overlay and both draft timing candidates remain research artifacts. The existing model bundle was not updated.

## Reproduction

The experiment uses the same pinned base and runtime as [the original README](README.md), the public `banks.json` produced there, and its v0.2 adapter. Download APPS `train.jsonl` at `4e6e3a80cd104a48bf29c51eae491bbb4d9b33fc`. Run `python -m loopedminicpm.direct_data --raw /apps.jsonl` with the pinned LiveCodeBench tester mounted and the same offline Docker limits as [the LoopCD judge](LOOPCD_RESULTS.md#reproduce). Capture stdout as `apps-screened.json`.

```sh
python -m loopedminicpm.direct --target "$BASE" --adapter "$LOOP" \
  --data "$WORK/apps-screened.json" --banks "$BANKS" --passes 2 --steps 176 --max-seq 768 --out "$WORK/sft-t2"
python -m loopedminicpm.direct --target "$BASE" --adapter "$LOOP" \
  --data "$WORK/apps-screened.json" --banks "$BANKS" --passes 1 --steps 176 --max-seq 768 --out "$WORK/sft-t1"
python -m loopedminicpm.direct_eval freeze --raw "$TEST6" --exclude "$DEV_COHORT" --out "$WORK/confirm-cohort"
python -m loopedminicpm.direct_eval generate --target "$BASE" --adapter "$LOOP" \
  --cohort "$DEV_COHORT" --t1 "$WORK/sft-t1/step-88" --t2 "$WORK/sft-t2/step-88" \
  --out "$WORK/dev-sft" --mode stock_sft --mode loop_sft
```

Score a trace directory with `python -m loopedminicpm.direct_eval score --cohort /cohort --run /run --out /tmp/score.json` inside the same offline container, with `/cohort` and `/run` read-only. Use `stock_think`, `loop_think`, and `loop_sft_think` for the bounded thinking variant. Start serving an overlay with `python -m loopedminicpm.generate --target "$BASE" --adapter "$WORK/sft-t2/step-88" PROMPT`. Pass `--passes 1` for a T=1 artifact. The old v0.2 DSpark checkpoint is tied to the untreated loop and cannot be used with a Direct artifact.

### Draft v2 capture and continuation

Start with the verified request stage from the [Draft Dataset v2 recipe](../draft_dataset_v2/README.md). The stage is a request bank. The target must produce its own responses before it provides supervised draft examples. This pilot captures eligible single-turn public math, general text, and algorithm prompts with their five tapped hidden states and top 64 logits. It does not convert existing assistant text into targets.

The EOS-only scans stopped after one completion and 26 truncated training requests at 160 generated tokens, and 11 completions and 28 truncated requests at 384. Neither scan provided training data. The prefix pilot uses the same stage, seed, endpoint, and splits and stores actual greedy IDs through 128 tokens, with no synthetic EOS. It records capped prefixes separately from completed events. It is an experiment using Draft Dataset v2 requests, rather than a completed Draft Dataset v2 selection.

```sh
python -m loopedminicpm.draft_v2_capture --target "$BASE" --adapter "$CHOSEN_LOOP" \
  --stage "$V2_STAGE" --out "$WORK/v2-capture" --seed 1429 \
  --train-events 24 --validation-events 6 --test-events 6 --max-prefix 768 --max-new 128 --keep-prefixes
python -m loopedminicpm.draft_cached --target "$BASE" --adapter "$CHOSEN_LOOP" \
  --capture "$WORK/v2-capture" --official "$OFFICIAL_DRAFT" --out "$WORK/draft-512" --steps 512
python -m loopedminicpm.draft_bench --target "$BASE" --adapter "$CHOSEN_LOOP" \
  --capture "$WORK/v2-capture" --official "$OFFICIAL_DRAFT" --draft "$WORK/draft-512/draft" \
  --out "$WORK/draft-dev.json" --split validation --count 4 --cap 128 --repeats 1 \
  --mode official:5 --mode tuned:5 --mode guard:5 --mode guard:3 --mode seq:3
```

For confirmation, add four fixed coding prompts with `--coding-cohort "$WORK/confirm-cohort"`, use `--split test --repeats 3`, and compare the chosen draft mode with the official weights at the same proposal width and verifier. Match `guard:N` with `official_guard:N`, `tuned:N` with `official:N`, and `seq:N` with `official_seq:N`. The timing harness always includes target-only greedy and checks its token IDs against the saved teacher responses. Exact agreement is scoped to this model, runtime and request set; a logit margin is a heuristic.

### Optional GPU rental for a larger continuation

Consider a rental only if held-out validation and served timing justify a longer run. Price GPU, disk, setup time, ingress, and egress together; the cumulative authorized maximum is USD 0.20. Prefer a machine with cached runtime layers and fast ingress. [MLX](https://github.com/ml-explore/mlx/blob/main/docs/src/install.rst#cuda) and [the pinned CUDA wheel](https://pypi.org/project/mlx-cuda-13/0.32.5/) support Linux GPU installation. This does not establish that the specific MiniCPM quantized training path works on the selected CUDA GPU. Time a small forward and optimizer update on any selected host before committing the budget. Keep the capture and final scoring on the Mac.

On the rented host, copy only the loop adapter, experiment source, and selected public teacher capture, and fetch the original pinned public weights there. Add `--projector-only` to the cached training command. It atomically updates the best transfer checkpoint at a validation boundary. Copy back `projector.safetensors` (approximately 42 MB), check its SHA-256 against the remote copy, then destroy the temporary instance to stop disk billing. Rebuild the full draft locally from the unchanged official weights:

```sh
python -m loopedminicpm.draft_projector --projector "$WORK/projector.safetensors" \
  --official "$OFFICIAL_DRAFT" --adapter "$CHOSEN_LOOP" --out "$WORK/reconstructed-draft"
```

The projector checkpoint contains frozen source and target hashes, feature taps, the capture fingerprint, and the selected optimizer step. It is an inference checkpoint; it has no optimizer state. The reconstructed draft still needs the matched timing and token checks above.
