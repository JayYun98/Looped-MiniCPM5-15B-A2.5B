# Looped-MiniCPM5-15B-A2.5B

[Hugging Face weights and model card](https://huggingface.co/jayyun98/Looped-MiniCPM5-15B-A2.5B)

This project reuses four middle blocks of OpenBMB's MiniCPM5-15B-A2.5B on
Apple Silicon. The official 4-bit MLX base stays frozen. At T=2, blocks
10–13 run twice with separate KV cache slots and a 133,120-parameter mixer
combines their outputs. At T=1, the runtime uses the original forward path.

## Training code

| Stage | Source | What it does |
| --- | --- | --- |
| Prepare public inputs | [fetch.py](loopedminicpm/fetch.py), [data.py](loopedminicpm/data.py) | Fetch the pinned base, official draft, GSM8K and sanitized MBPP. Separate target training, draft calibration, and test examples. |
| Train the base loop | [experiment.py](loopedminicpm/experiment.py), [model.py](loopedminicpm/model.py) | 40 updates to the loop mixer. The loss combines answer cross entropy and KL against the stock model. |
| Continue the official DSpark | [draft.py](loopedminicpm/draft.py), [decode.py](loopedminicpm/decode.py) | 48 updates to the feature projector using greedy targets from the frozen loop. The other 61 draft tensors were unchanged. |
| Train the R4 reasoning overlay | [reasoning.py](loopedminicpm/reasoning.py), [reasoning_outcome_data.py](loopedminicpm/reasoning_outcome_data.py), [reasoning_outcome.py](loopedminicpm/reasoning_outcome.py) | Continue from R3 with code that passed execution tests. Compare SFT with a preference loss on incorrect code. |
| Continue R6 and test R7 | [reasoning_expand.py](loopedminicpm/reasoning_expand.py), [loopcd.py](loopedminicpm/loopcd.py), [reasoning_hidden.py](loopedminicpm/reasoning_hidden.py) | R6 adds 304 SFT updates at each depth. R7 tests hidden guidance on frozen R4 weights. |

## LiveCodeBench results

Each row uses a separate set of problems. The runs used greedy decoding with
the pinned 4-bit MLX base on an Apple M5 Pro. The six-second limit includes
prefill. All runs capped generation at 768 tokens.

| Comparison | Correct by 768 tokens | Correct by 6 seconds |
| --- | ---: | ---: |
| [R4](REASONING_OUTCOME_RESULTS.md#original-sealed-confirmation) · 24 held-out v6 problems: T=1 → T=2 trained on the same data | 14/24 → 15/24 | 12/24 → 14/24 |
| [R6](REASONING_EXPANSION_RESULTS.md#fresh-livecodebench-v5-screen) · 12 new v5 problems: T=1 → T=2, each after 304 additional SFT updates | 3/12 → 5/12 | 3/12 → 3/12 |
| [R7](REASONING_HIDDEN_RESULTS.md#fresh-livecodebench-v5-screen) · 12 new v5 problems: plain T=2 → [LoopCD-Hidden](https://arxiv.org/abs/2610.02185) at T=2 on the same R4 weights | 2/12 → 2/12 | 2/12 → 2/12 |

The R4 arms used the same data, adapter size, and number of updates, with
adapters attached at different locations. See the
[per-problem confirmation scores](research/evidence/r4/confirmation-scores.json).

On the R6 screen, the earlier R4 T=2 solved 4/12, all within six seconds.
The expanded T=2 added one solve but completed one fewer by the deadline.
In R7, Hidden solved the same two problems as plain T=2 while total
generation time rose from 60.83 to 68.00 seconds.

In the [base loop and draft pilot](research/RESULTS.md), the loop matched the
stock model on 5/8 GSM8K prompts. Sequential DSpark preserved greedy outputs
on 8/8 requests and took 5.63 seconds in total versus 4.64 seconds for the
loop alone. The batched verifier differed on one of eight requests.

## Run on Apple Silicon

From the repository root, use Python 3.12 and the pinned requirements. The
[MLX LM revision](https://github.com/ml-explore/mlx-lm/pull/2124) provides the
MiniCPM5 and DSpark implementations used here. The base download is 9.2 GB;
the paired draft is about 857 MB.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m loopedminicpm.fetch --only target --out upstream

REPO=jayyun98/Looped-MiniCPM5-15B-A2.5B
MODEL_DIR="$PWD/artifacts/Looped-MiniCPM5-15B-A2.5B"
hf download "$REPO" adapter.safetensors loop_config.json --local-dir "$MODEL_DIR"
python -m loopedminicpm.generate --target upstream/teacher --adapter "$MODEL_DIR" \
  'Explain why 7 × 8 is 56 in one sentence.'
```

Use `--passes 1` for the stock target. To use the paired draft, first run
`hf download "$REPO" --include 'draft/*' --local-dir "$MODEL_DIR"`, then add
`--draft "$MODEL_DIR/draft"` to the generation command. The default verifier
uses single-token target execution.

The optional R4 checkpoint uses the native thinking template and changes
the target that the bundled DSpark is bound to. Run R4 without `--draft`:

```sh
hf download "$REPO" --include 'experiments/r4-sft-t2/*' --local-dir "$MODEL_DIR"
python -m loopedminicpm.generate --target upstream/teacher --adapter "$MODEL_DIR" \
  --reasoning "$MODEL_DIR/experiments/r4-sft-t2" --max-new 768 \
  'Write a Python function that counts occurrences in a list.'
```

For a target-only comparison, `--loopcd-hidden 0.3` enables the R7 method.
The earlier `--loopcd 0.3` flag uses logit guidance with a second suffix pass.
Both options require T=2 and run without a draft.

## Reproduce training

### Base loop and paired DSpark

These are the release settings. Use a clean `run/` directory. The data
builder selects disjoint rows for the two training stages and pilot test.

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

The first draft command fits and exports the projector and records the
batched comparison. The second records the sequential verifier used by
default. The draft's manifest binds it to the exact target adapter.

### R4 code supervision and R6 continuation

Build the parent using the [R1 dataset preparation](research/REASONING_REPRO.md)
and the [R3 mixed coding recipe](research/REASONING_MIX_REPRO.md). The
[R4 reproduction guide](research/REASONING_OUTCOME_REPRO.md) shows how to
collect continuations from the same reference plan and grade them in an
offline container. Both R4 training arms used 16 verified positives plus
eight replay problems for two epochs. The command below reproduces the
48-update SFT arm after preparing `pairs.json` in `$R4`:

```sh
BASE="$PWD/upstream/teacher"
LOOP="$PWD/run"
python -m loopedminicpm.reasoning_outcome --target "$BASE" --adapter "$LOOP" \
  --parent "$R3/mixed-t2/step-80" --data "$R4/pairs.json" \
  --arm sft --passes 2 --out "$R4/sft"
```

`$R3` and `$R4` are the work directories from the linked recipes. R6 uses
136 new verified problems and 16 replay problems for two epochs in the
same order at both depths. See the [R6 training commands](research/REASONING_SCALE_PLAN.md#r6-local-comparison-if-r5-does-not-advance)
and the [R7 decoding recipe](research/REASONING_HIDDEN_PLAN.md). The source
code, pinned inputs, and per-problem evaluation receipts are linked from the
[research records](research/). See [NOTICE](NOTICE) for code and data attribution.
