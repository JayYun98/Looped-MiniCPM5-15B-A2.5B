# Looped-MiniCPM5-15B-A2.5B

[Model weights on Hugging Face](https://huggingface.co/jayyun98/Looped-MiniCPM5-15B-A2.5B)

A recurrent-depth experiment for OpenBMB's **MiniCPM5-15B-A2.5B** on Apple Silicon. It reuses four middle blocks and ships a paired DSpark draft continued from OpenBMB's official checkpoint. The adapter is 133,120 parameters; it uses the official 4-bit MLX base and needs a separate KV cache for each execution of a shared block.

On a Mac with M5 Pro and 64 GiB, the final loop matched the stock model on 5/8 held-out GSM8K prompts and reduced assistant token NLL from 1.453 to 1.158 on a 12-example teacher-forced test. The default DSpark path returned the same greedy token IDs as the loop alone on 8/8 requests, but was slower. The continuation did not improve aggregate proposal acceptance in this pilot. See [the experiment report](RESULTS.md) for the initial failure and the experimental batched setting.

## LiveCodeBench results

Each row uses a separate set of problems. The runs used greedy decoding with
the pinned 4-bit MLX base on an Apple M5 Pro. The six-second limit includes
prefill. All runs capped generation at 768 tokens.

| Comparison | Correct by 768 tokens | Correct by 6 seconds |
| --- | ---: | ---: |
| [R4](REASONING_OUTCOME_RESULTS.md#original-sealed-confirmation) · 24 held-out v6 problems: T=1 → T=2 trained on the same data | 14/24 → 15/24 | 12/24 → 14/24 |
| [R6](REASONING_EXPANSION_RESULTS.md#fresh-livecodebench-v5-screen) · 12 new v5 problems: T=1 → T=2, each after 304 additional SFT updates | 3/12 → 5/12 | 3/12 → 3/12 |
| [R7](REASONING_HIDDEN_RESULTS.md#fresh-livecodebench-v5-screen) · 12 new v5 problems: plain T=2 → [LoopCD-Hidden](https://arxiv.org/abs/2610.02185) at T=2 on the same R4 weights | 2/12 → 2/12 | 2/12 → 2/12 |

On the R6 screen, the earlier R4 T=2 solved 4/12, all within six seconds.
The expanded T=2 added one solve but completed one fewer by the deadline.
In R7, Hidden solved the same two problems as plain T=2 while total
generation time rose from 60.83 to 68.00 seconds.

## Run on Apple Silicon

Use Python 3.12 and install from this directory. The pinned [MLX LM PR](https://github.com/ml-explore/mlx-lm/pull/2124) supplies MiniCPM5 and DSpark support. It is an upstream pull request commit; the stock MLX LM CLI and Transformers do not load this loop overlay. The upstream target download is 9.2 GB, plus 0.86 GB for the optional paired draft.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m loopedminicpm.fetch --only target --out upstream
```

Point `MODEL_DIR` at the Hugging Face checkout for `Looped-MiniCPM5-15B-A2.5B` (or at the prepared local upload folder). It must contain `adapter.safetensors`, `loop_config.json` and, for DSpark, `draft/`.

```sh
MODEL_DIR=artifacts/Looped-MiniCPM5-15B-A2.5B
python -m loopedminicpm.generate --target upstream/teacher --adapter "$MODEL_DIR" \
  'Explain why 7 × 8 is 56 in one sentence.'
python -m loopedminicpm.generate --target upstream/teacher --adapter "$MODEL_DIR" \
  --draft "$MODEL_DIR/draft" --json 'Explain why 7 × 8 is 56 in one sentence.'
```

`--passes 1` runs the stock target. With `--draft`, the default verifies proposals using the target's single-token decode shape. `--verifier batched` opts into the upstream batched verifier; it changed greedy output on one of the eight measured requests. The CLI uses greedy generation, an empty reasoning turn, and a fixed proposal count (default 3, max 7).

### Experimental LoopCD

`--loopcd 0.3` uses a one-pass prediction to guide the existing two-pass target. It uses the same adapter and accepts no draft. In the [LiveCodeBench pilot](LOOPCD_RESULTS.md), it took longer to solve the same set of problems as the two-pass target alone.

`--loopcd-hidden 0.3` combines the two exit states before the suffix, as
in [Liu et al.'s hidden guidance rule](https://arxiv.org/abs/2610.02185).
It uses the ordinary two-pass cache and one suffix pass. It is an opt-in
mode, including with `--reasoning`, and cannot use the paired draft. See the
[held-out comparison](REASONING_HIDDEN_RESULTS.md) for measured results.

See [the Direct continuation experiment](DIRECT_RESULTS.md) for the supervised coding overlay and the cached DSpark recipe. These are experimental routes with separate checkpoints and evaluation results.

The [reasoning supervision pilot](REASONING_PLAN.md) compares adapters with the
same parameter count on one and two passes. Its training and evaluation commands
are in [the R1 reproduction guide](REASONING_REPRO.md); see the
[local results](REASONING_RESULTS.md) for the accuracy and latency measurements.
The [R3 follow-up](REASONING_MIX_RESULTS.md) compares the same two-pass exit
adapter trained with and without verified function-signature tasks.
The [R4 experiment](REASONING_OUTCOME_RESULTS.md) compares positive-only
SFT and code outcome preference updates initialized from the same R3 model.
The optional `experiments/r4-sft-t2` checkpoint runs with `--reasoning`
and uses the native thinking template. The root draft is bound to the
original target and cannot be used with it.
The [R5 study](REASONING_ROUTE_RESULTS.md) tests whether picking one of
those adapters by code interface helps on a new cohort. The [R6 continuation](REASONING_EXPANSION_RESULTS.md)
tests two further epochs with more verified reference programs.

## Reproduce

The data banks come from the pinned public GSM8K and sanitized MBPP splits. The bank builder selects distinct rows for target SFT, draft continuation and test; see the published metrics for IDs and seed. This recipe does not execute model-generated code.

```sh
python -m loopedminicpm.fetch --out upstream
python -m loopedminicpm.data --source upstream/data --out banks.json
python -m loopedminicpm.experiment --target upstream/teacher --data banks.json --out run \
  --steps 40 --lr 0.0002 --blend 0.05 --rms-limit 0.05 --kl full --kl-weight 4 \
  --nll-offset 6 --math-offset 8 --math-cases 8 --max-new 224
python -m loopedminicpm.draft --target upstream/teacher --adapter run \
  --official-draft upstream/draft --data banks.json --out run \
  --steps 48 --width 7 --eval-per-dataset 4 --max-new 48 --proposals 3 --verifier batched
python -m loopedminicpm.draft --target upstream/teacher --adapter run \
  --official-draft upstream/draft --data banks.json --out run \
  --eval-only --eval-per-dataset 4 --max-new 48 --proposals 3 --verifier sequential
```

The artifact contract binds the draft weights and config to this exact loop adapter. The code is Apache 2.0; see [NOTICE](NOTICE) for upstream model and dataset attribution.
