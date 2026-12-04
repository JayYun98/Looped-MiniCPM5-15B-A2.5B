# LoopCD on loopedminicpm v0.2

2026-12-04 · Apple M5 Pro, 64 GiB · Python 3.12.8, MLX 0.32.5 · USD 0 in rentals. [Experiment plan](LOOPCD_PLAN.md).

## Pilot: LiveCodeBench

The five conditions shared 12 prompts from the [175-question LiveCodeBench v6 increment](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl): two easy and two medium from each of February, March, and April 2025, selected by a fixed hash. One greedy generation per condition per problem, with the empty reasoning turn and at most 768 completion tokens. For the second score, use only the tokens ready within 6 seconds of the start of generation, including prefill. Model load, text detokenization, and judging are outside both latency measurements. Conditions warmed up before the run and rotated order across the questions.

| Condition | Passed by 768 tokens | Passed by 6 s | Total generated tokens | Total generation time |
| --- | ---: | ---: | ---: | ---: |
| Stock T=1 | 6/12 | 6/12 | 4,892 | 71.33 s |
| T=1 with attention LoRA | 5/12 | 5/12 | 5,730 | 78.13 s |
| T=2 with initial, untrained mixer | 6/12 | 5/12 | 4,891 | 76.52 s |
| T=2 with trained loop adapter | 6/12 | 5/12 | 5,273 | 84.24 s |
| T=2 with trained loop adapter and LoopCD | 6/12 | 5/12 | 5,315 | 128.23 s |

**LoopCD changed 64 of 5,315 token selections across 7 of 12 prompts, relative to expert greedy on each guided prefix. It changed no problem verdict at either limit.** Total time was 52.2% higher than T=2 in this serial Mac run. A long individual timing on `leetcode:3773` (21.21 vs. 6.28 s, the same 409 tokens) contributed to that result; excluding this case descriptively leaves 37.3% more elapsed time. The day-to-day latency variance and concurrency performance were not measured. The six problems passed were the six easy problems. Stock was the only condition to get all six within 6 seconds. All arms scored 0/6 on medium; in both trained T=2 arms, five medium completions stopped at 768 tokens without a closed code block the judge could extract. The pilot is too small for a general quality or timing claim. No hard questions or contamination-controlled split were evaluated.

The single-pass control uses rank-22 LoRA in decoder block 13's attention output (135,168 trainable parameters versus 133,120 in the loop mixer). It replayed the same 40 examples, sequence lengths, seed, learning rate, and cross entropy plus four times full-vocabulary teacher KL. Its update loop took 14.83 s; all 40 steps produced finite, nonzero gradients and the saved weights reloaded exactly.

Runtime verdicts require all public and private test cases to pass in LiveCodeBench's pinned Python tester. The adapter uses the upstream generic instruct code-fence extraction rule, a 6-second test timeout, and an extra 25-second wall limit per program. The judge ran in an offline Docker container. No program in the pilot reached the outer timeout.

### Output-length diagnostic

At 2,048 tokens, both modes again scored **0/2** at both limits on the first two medium problems in run order. All four generations reached the new cap without producing any Markdown code fence. The longer budget did not recover a gradable answer on these two prompts; it does not tell us what happens on the other four medium problems or under another prompt.

| Problem | T=2 generation time | T=2 + LoopCD generation time |
| --- | ---: | ---: |
| `atcoder:abc400_c` | 28.36 s | 40.33 s |
| `leetcode:3743` | 30.96 s | 41.50 s |

## Mechanism and compatibility

The [POSTECH LoopCD rule](https://arxiv.org/abs/2609.24196) reranks greedy tokens with `z(T=2) - 0.3 * z(T=1)`, retaining tokens with at least 0.1 times the top T=2 probability. No lambda or plausibility search was run. Both routes share the prefix through block 13 of the first pass. The amateur then needs its own 14-block suffix and vocabulary projection. That makes 46 KV slots instead of 32 for T=2; the shared path does not remove the amateur suffix. The two normalized exits were bit-identical to independent native depth runs on the examined prefixes. Disabling guidance preserved greedy T=2 output.

The real-model smoke crossed the 128-token prefill boundary, compared both cached exits over 239 tokens, and checked all cache offsets at each step. The existing sequential DSpark route matched all seven emitted tokens on the smoke prompt (3 accepted out of 9 proposals). The guided CLI also ran on the same checkpoint. This checks compatibility of the unguided draft path after the code change; the CLI rejects a draft when guidance is active.

## Terminal-Bench decision

The predeclared trigger was an improvement over T=2 without a loss at the equal time limit. The pilot did not meet it, so Terminal-Bench was not run. The existing DSpark was trained for the unguided loop; it was not included in these coding comparisons, and correctness of guided speculative decoding was not established.

## Reproduce

From the repository root, install the pinned runtime in [requirements.txt](../requirements.txt) and use the v0.2 target SFT output from [README.md](../README.md). Set `BASE` to the pinned OpenBMB 4-bit MLX directory, `ADAPTER` to that SFT output, and `BANKS` to the original public-data training bank. The regenerated bank must match the checksum in `target-results.json`. Use absolute paths for Docker's bind mounts. This uses freshly downloaded benchmark assets, not a copy of its data in the release.

```sh
WORK="$PWD/lcb-work"
DATA_REV=0fe84c3912ea0c4d4a78037083943e8f0c4dd505
JUDGE_REV=28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
mkdir -p "$WORK/public/lcb_runner/evaluation"
curl -fL "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/$DATA_REV/test6.jsonl" \
  -o "$WORK/test6.jsonl"
curl -fL "https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/$JUDGE_REV/lcb_runner/evaluation/testing_util.py" \
  -o "$WORK/public/lcb_runner/evaluation/testing_util.py"
python -m loopedminicpm.lcb select --raw "$WORK/test6.jsonl" --out "$WORK/cohort"
python -m loopedminicpm.lora_control --target "$BASE" --adapter "$ADAPTER" --banks "$BANKS" --out "$WORK"
python -m loopedminicpm.lcb generate --target "$BASE" --adapter "$ADAPTER" \
  --cohort "$WORK/cohort" --lora "$WORK/lora.safetensors" --out "$WORK/lcb-v1"
docker build -t loopedminicpm-lcb-judge:py312-np226 - <<'DOCKERFILE'
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN pip install --no-cache-dir numpy==2.2.6
DOCKERFILE
TRACE="$WORK/lcb-v1"
docker run --rm --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --pids-limit 32 --memory 768m --cpus 1 --cap-drop ALL --security-opt no-new-privileges \
  --user 65534:65534 --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/exp:/judge \
  --mount "type=bind,src=$PWD/loopedminicpm,dst=/exp/loopedminicpm,readonly" \
  --mount "type=bind,src=$WORK/public,dst=/judge,readonly" \
  --mount "type=bind,src=$WORK/cohort,dst=/cohort,readonly" \
  --mount "type=bind,src=$TRACE/generations.jsonl,dst=/traces.jsonl,readonly" \
  loopedminicpm-lcb-judge:py312-np226 sh -ec \
  'python -m loopedminicpm.lcb_judge --cohort /cohort --traces /traces.jsonl --out /tmp/score.json >&2; cat /tmp/score.json' \
  > "$TRACE/scores-new.json" && mv "$TRACE/scores-new.json" "$TRACE/scores.json"
```

For the output-length diagnostic, add `--length-check` to generation and scoring and use a fresh output directory in both commands. The real-model smoke command is `python -m loopedminicpm.verify_loopcd --target "$BASE" --adapter "$ADAPTER" --draft "$ADAPTER/draft"`.

The local run retained its cohort, traces, score rows, and LoRA recipe under `.planning/loopedminicpm/loopcd/` at the workspace root. Regenerating the cohort produced identical files, and rescoring the 60 pilot traces reproduced the score file byte for byte. The full benchmark and the trained weights are not reproduced in this report.
