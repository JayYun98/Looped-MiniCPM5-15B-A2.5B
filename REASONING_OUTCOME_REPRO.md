# Reproduce R4 code outcome continuation

Complete the [R3 preparation](REASONING_MIX_REPRO.md) and use its pinned
base, original loop, and 80-step mixed checkpoint. `R3` denotes that
experiment's work directory, `WORK` a new directory, and `PREVIOUS` the
parent of `R3`. Run from the source directory with `PYTHONPATH="$PWD"`.

```sh
mkdir -p "$WORK"
python -m loopedminicpm.reasoning_outcome_data collect --target "$BASE" --adapter "$LOOP" \
  --mixed "$R3/corpus/examples.json" --source "$R3/candidates.json" --reference "$R3/judge.json" \
  --parent "$R3/mixed-t2/step-80" --out "$WORK/pool"
docker run --rm --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --pids-limit 32 --memory 768m --cpus 2 --cap-drop ALL --security-opt no-new-privileges \
  --user 65534:65534 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/exp \
  --mount "type=bind,src=$PWD/loopedminicpm,dst=/exp/loopedminicpm,readonly" \
  --mount "type=bind,src=$R3/candidates.json,dst=/source.json,readonly" \
  --mount "type=bind,src=$WORK/pool,dst=/collection,readonly" \
  loopedminicpm-lcb-judge:py312-np226 python -m loopedminicpm.reasoning_outcome_data judge \
  --source /source.json --collection /collection > "$WORK/judge.json"
python -m loopedminicpm.reasoning_outcome_data build --target "$BASE" --mixed "$R3/corpus/examples.json" \
  --source "$R3/candidates.json" --collection "$WORK/pool" --receipt "$WORK/judge.json" --out "$WORK/pairs.json"
for arm in sft orpo; do
  python -m loopedminicpm.reasoning_outcome --target "$BASE" --adapter "$LOOP" \
    --parent "$R3/mixed-t2/step-80" --data "$WORK/pairs.json" --arm "$arm" --out "$WORK/$arm"
done
```

Freeze the screen before generation. `LOOPCD` and `DIRECT` are the
directories holding the first and second LiveCodeBench cohorts. `LCB`
contains `test5.jsonl` and `test6.jsonl` from the same pinned release commit.
Download `test6.jsonl` and the tester using the [LoopCD reproduction
instructions](LOOPCD_RESULTS.md#reproduce), then fetch the v5 increment:

```sh
DATA_REV=0fe84c3912ea0c4d4a78037083943e8f0c4dd505
curl -fL "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/$DATA_REV/test5.jsonl" \
  -o "$LCB/test5.jsonl"
python -m loopedminicpm.reasoning_outcome_eval freeze --raw "$LCB/test5.jsonl" --v6 "$LCB/test6.jsonl" \
  --source "$R3/candidates.json" --mixed "$R3/corpus/examples.json" --out "$WORK/screen-cohort" \
  --exclude "$LOOPCD/cohort/cohort.json" --exclude "$DIRECT/confirm-cohort/cohort.json" \
  --exclude "$PREVIOUS/cohorts/screen/cohort.json" --exclude "$PREVIOUS/cohorts/confirm/cohort.json" \
  --exclude "$R3/screen-cohort/cohort.json"
python -m loopedminicpm.reasoning_outcome_eval generate --target "$BASE" --adapter "$LOOP" \
  --data "$WORK/pairs.json" --cohort "$WORK/screen-cohort" --out "$WORK/screen" \
  --parent "$R3/mixed-t2/step-80" --sft "$WORK/sft/step-48" --orpo "$WORK/orpo/step-48" \
  --mode parent --mode sft --mode orpo
```

The reported collection yielded 16 training pairs and eight replay rows,
or 48 updates over two epochs. If collection differs, inspect the receipts
before choosing the actual final step for both arms. Score `$WORK/screen`
with the [offline LiveCodeBench Docker command](REASONING_REPRO.md), then:

```sh
python -m loopedminicpm.reasoning_outcome_eval summarize --cohort "$WORK/screen-cohort" \
  --run "$WORK/screen" --out "$WORK/screen.json"
```

If the positive-only arm clears its gate, train the matched one-pass
control with the same data order and 80+48 updates:

```sh
python -m loopedminicpm.reasoning train --target "$BASE" --adapter "$LOOP" \
  --data "$R3/corpus/examples.json" --site attention --passes 1 --steps 80 --out "$WORK/matched-t1-parent"
python -m loopedminicpm.reasoning_outcome --target "$BASE" --adapter "$LOOP" \
  --parent "$WORK/matched-t1-parent/step-80" --data "$WORK/pairs.json" --arm sft --passes 1 \
  --out "$WORK/matched-t1"
python -m loopedminicpm.reasoning_outcome_eval generate --target "$BASE" --adapter "$LOOP" \
  --data "$WORK/pairs.json" --cohort "$WORK/screen-cohort" --out "$WORK/depth-screen" \
  --sft "$WORK/sft/step-48" --sft-t1 "$WORK/matched-t1/step-48" --matched-parent "$WORK/matched-t1-parent/step-80" \
  --mode sft --mode sft_t1 --mode stock_t1 --mode stock_t2
```

Score `$WORK/depth-screen` with the same Docker command and run:

```sh
python -m loopedminicpm.reasoning_outcome_eval depth --cohort "$WORK/screen-cohort" \
  --run "$WORK/depth-screen" --out "$WORK/depth-screen.json"
```

The screen tests a two-solve advantage and at least one more Medium solve
over matched T=1, no loss against either untreated depth within 768
tokens, and no loss against any control by six seconds. If it passes,
repeat the exact four arms on `$PREVIOUS/cohorts/confirm` using
`--depth-approval "$WORK/depth-screen.json"`. Confirmation requires the
same checkpoint manifests and a four-solve advantage. Keep all paired
outputs and report regressions by interface and difficulty.

Run the experimental SFT T=2 checkpoint outside the scoring harness. This
uses native thinking and prints the answer after the first thinking boundary:

```sh
python -m loopedminicpm.generate --target "$BASE" --adapter "$LOOP" \
  --reasoning "$WORK/sft/step-48" --max-new 768 --json \
  'Write a Python function to count the occurrences of each integer in a list.'
```

For the matched one-pass control, use `--passes 1 --reasoning "$WORK/matched-t1/step-48"`.
The original v0.2 draft is bound to the target without this overlay and
cannot be loaded with either checkpoint.
