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
