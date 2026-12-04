# Experiment report: loopedminicpm

Run on 2026-12-04, Apple M5 Pro, 64 GiB unified memory, Python 3.12.8, MLX 0.32.5. Paid GPU rental: **USD 0**.

## Loop adapter

The native base has 28 decoder layers. The wrapper reuses blocks 10–13 (zero-based), allocating 32 independent KV slots at two passes. At the shared span's exit, a per-channel sigmoid gate and rank-32 residual learn how much of the second pass to add. The final recipe bounds the per-token update RMS to 5% of the first-pass residual RMS before the cast back to the base dtype.

| Test | One pass | Two passes, before SFT | Two passes, after SFT |
| --- | ---: | ---: | ---: |
| Mean assistant token NLL, 758 tokens from 12 cases | 1.45271 | 1.45216 | 1.15768 |
| GSM8K, 8 matched requests, greedy `####` number, 224-token cap | 5/8 | — | 5/8 |
| Total generated tokens / total elapsed seconds, same 8 requests | 1,302 / 15.26 s | — | 1,299 / 17.19 s |

The wrapped one-pass logits matched native logits exactly on the runtime probe. Four cached steps and one rollback/replay step agreed with full-prefix greedy on that probe. All 32 cache offsets moved together. The 133,120 mixer parameters changed and reloaded exactly. The base was frozen. Training used 40 single-example steps (2,902 assistant tokens), AdamW at `2e-4`, target CE plus `4 × KL(stock || loop)` over the full vocabulary, initial blend `0.05`. The step loop took 13.67 s (10.72 GiB peak MLX memory measured in the process). The NLL evaluation uses reference prefixes, whereas the eight GSM8K requests use free greedy generation with a single prefill pass; two requests per mode hit the cap. The request sets for the two metrics can overlap.

The first trial used a 0.20 initial blend, unbounded residual, 32 steps at `5e-4`, and CE plus `0.05 ×` a top-32 renormalized KL. It lowered NLL from 1.667 to 1.413 on its held-out slice but collapsed into repeated headings or terse outputs and scored 0/8 in greedy generation. The original score logged for the stock comparator was 5/8 under string matching; one additional answer was numerically equivalent (`5.00` vs `5`). This trial is not the release adapter. The bounded recipe was evaluated on a different GSM8K generation slice and disjoint teacher-forced NLL cases.

## DSpark continuation

The official BF16 checkpoint is the exact initialization. Only its 20,971,520-parameter feature projector is fitted, with a float32 master and BF16 export. The 48 calibration steps (324 next-token targets, AdamW `1e-5`) use up to seven sequential greedy labels from the looped target and a top-64 renormalized teacher KL plus `0.25 ×` NLL of each teacher choice. Half the eligible prefixes end at the chat prompt; the alternating half include some of the public reference answer before the teacher rollout. Calibration IDs are separate from SFT and test IDs. The loop's mixed exit is the feature at tap 13. The step loop took 13.91 s (10.33 GiB peak MLX memory for the process); 11,172,437 projector elements changed after export, and the other 61 tensors are bit-identical to the official checkpoint.

Eight fixed test inputs (four GSM8K and four MBPP prompts, 326 emitted tokens total per variant), three proposals per round, 48-token cap. The target-only path and both draft paths share the same 128-token prefill split and KV layout. Timing is a single warmed local pass, including prompt prefill. MBPP code was not executed.

| Verifier | Draft | Token-identical requests vs target-only | Accepted / proposed | Total seconds (spec / target-only) |
| --- | --- | ---: | ---: | ---: |
| Sequential (default) | Official | 8/8 | 231/254 | 5.54 / 4.64 |
| Sequential (default) | Continued | 8/8 | 231/256 | 5.63 / 4.64 |
| Batched (experimental) | Official | 7/8 | 229/260 | 3.33 / 4.54 |
| Batched (experimental) | Continued | 7/8 | 229/260 | 3.34 / 4.54 |

Both batched variants diverged on `gsm8k/test/1258` starting at generated token index 36. Using single-token target verification resolved that divergence. The batched timing does not establish equivalent-output acceleration; the sequential path ran slower than the target alone. The continuation did not improve acceptance on this sample. Sampling, adaptive confidence scheduling, long contexts, multilingual quality and concurrent throughput were not evaluated.

## Inputs

| Input | Revision |
| --- | --- |
| [OpenBMB MiniCPM5 MLX](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX) | `cbc210b38e5af5c0992ac159dd4814ddc68c9239` |
| [OpenBMB DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark) | `085c6980b4773cfb99335368ea07603f66559505` |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | `740312add88f781978c0658806c59bc2815b9866` |
| [Sanitized MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | `4bb6404fdc6cacfda99d4ac4205087b89d32030c` |
| [MLX LM runtime fork for upstream PR #2124](https://github.com/ml-explore/mlx-lm/pull/2124) | `a39ade673f26bd19bbaa1f20905ab3df725b33e8` |

The published `metrics.json` contains per-case outcomes and trial settings without dataset records or completion text. Both v0.2 checkpoints are for the pinned MLX base and were verified locally; no CUDA check was run.
