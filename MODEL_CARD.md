---
license: apache-2.0
library_name: mlx
pipeline_tag: text-generation
base_model:
  - openbmb/MiniCPM5-15B-A2.5B-MLX
  - openbmb/MiniCPM5-15B-A2.5B-DSpark
base_model_relation: adapter
datasets:
  - openai/gsm8k
  - google-research-datasets/mbpp
language:
  - en
tags:
  - mlx
  - minicpm5
  - dspark
  - recurrent-depth
  - speculative-decoding
---

# Looped-MiniCPM5-15B-A2.5B

[Model weights on Hugging Face](https://huggingface.co/jayyun98/Looped-MiniCPM5-15B-A2.5B)

Experimental two-pass MiniCPM5 adapter and paired DSpark checkpoint for Apple Silicon. The adapter reuses the frozen weights of blocks 10–13 (zero-based) and learns a small correction at the second exit. The draft starts from [OpenBMB's official DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark); only its feature projector was updated using the two-pass target.

## LiveCodeBench results

Each row uses a separate set of problems. The runs used greedy decoding with
the pinned 4-bit MLX base on an Apple M5 Pro. The six-second limit includes
prefill. All runs capped generation at 768 tokens.

| Comparison | Correct by 768 tokens | Correct by 6 seconds |
| --- | ---: | ---: |
| [R4](https://github.com/JayYun98/Looped-MiniCPM5-15B-A2.5B/blob/main/REASONING_OUTCOME_RESULTS.md#original-sealed-confirmation) · 24 held-out v6 problems: T=1 → T=2 trained on the same data | 14/24 → 15/24 | 12/24 → 14/24 |
| [R6](https://github.com/JayYun98/Looped-MiniCPM5-15B-A2.5B/blob/main/REASONING_EXPANSION_RESULTS.md#fresh-livecodebench-v5-screen) · 12 new v5 problems: T=1 → T=2, each after 304 additional SFT updates | 3/12 → 5/12 | 3/12 → 3/12 |
| [R7](https://github.com/JayYun98/Looped-MiniCPM5-15B-A2.5B/blob/main/REASONING_HIDDEN_RESULTS.md#fresh-livecodebench-v5-screen) · 12 new v5 problems: plain T=2 → [LoopCD-Hidden](https://arxiv.org/abs/2610.02185) at T=2 on the same R4 weights | 2/12 → 2/12 | 2/12 → 2/12 |

On the R6 screen, the earlier R4 T=2 solved 4/12, all within six seconds.
The expanded T=2 added one solve but completed one fewer by the deadline.
In R7, Hidden solved the same two problems as plain T=2 while total
generation time rose from 60.83 to 68.00 seconds.

## Files and runtime

- `adapter.safetensors` (533 kB) and `loop_config.json` overlay the pinned [official MLX base](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX/tree/cbc210b38e5af5c0992ac159dd4814ddc68c9239). The 9.2 GB base is downloaded separately.
- `draft/` contains the continued DSpark checkpoint (857 MB), original draft config, and target contract. The confidence head is retained and was not used in the fixed proposal evaluation.
- `loopedminicpm-source.tar.gz` contains the runtime, training code, and pinned dependencies. It is the same source archive prepared for GitHub.
- `RESULTS.md` and `metrics.json` contain the pilot results, input revisions, and limits. `SHA256SUMS` covers the upload files.

Load with the `loopedminicpm` Python runtime on an Apple Silicon Mac. For example, after downloading this repository to `artifacts/Looped-MiniCPM5-15B-A2.5B`:

```sh
MODEL_DIR="$PWD/artifacts/Looped-MiniCPM5-15B-A2.5B"
tar -xzf "$MODEL_DIR/loopedminicpm-source.tar.gz"
cd loopedminicpm
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m loopedminicpm.fetch --only target --out upstream
python -m loopedminicpm.generate --target upstream/teacher --adapter "$MODEL_DIR" \
  --draft "$MODEL_DIR/draft" 'Explain why 7 × 8 is 56 in one sentence.'
```

Use the target-only mode by omitting `--draft`. The overlay and the draft are validated through the pinned MLX LM implementation. The draft config retains upstream metadata; this release does not provide a Transformers, GGUF, or hosted inference loader.

## Pilot results

| Comparison | Result |
| --- | --- |
| Stock vs trained loop, assistant token NLL (12 examples) | 1.453 → 1.158 |
| Stock vs trained loop, GSM8K (8 matched generation prompts) | 5/8 → 5/8 |
| Default sequential DSpark vs loop alone | Exact greedy token IDs on 8/8 requests; 5.63 s vs 4.64 s total |
| Batched DSpark vs loop alone | 7/8 requests match; experimental, disabled by default |

The projector continuation did not improve acceptance versus the official draft on this pilot. These small tests do not establish a general quality gain or speedup. Training and evaluation ran on a local M5 Pro; no rented accelerator was used. See [RESULTS.md](RESULTS.md) for timings, per-request evidence and the first trial's generation regression.
