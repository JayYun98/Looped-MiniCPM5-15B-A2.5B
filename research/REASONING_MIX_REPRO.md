# Reproduce the R3 interface mix

Start with the pinned MLX environment and completed R2 run from
[the R1 and R2 reproduction guide](REASONING_REPRO.md). Use absolute
paths for `WORK`, `BASE`, `LOOP`, `LCB`, and `R1`
(the prior run directory with its corpus and cohort files).
The prior R2 checkpoint is `$R1/exit-t2/step-80`.
Download only the official function training JSONL:

```sh
mkdir -p "$WORK"
export PYTHONPATH="$PWD"
hf download newfacade/LeetCodeDataset LeetCodeDataset-train.jsonl --repo-type dataset \
  --revision 215604aeed660029df7de2fea5a4d7b6ed476a08 --local-dir "$WORK/source"
python -m loopedminicpm.reasoning_mix_data shortlist --raw "$WORK/source/LeetCodeDataset-train.jsonl" \
  --lcb "$LCB/test6.jsonl" --out "$WORK/candidates.json"
docker run --rm --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --pids-limit 32 --memory 768m --cpus 2 --cap-drop ALL --security-opt no-new-privileges \
  --user 65534:65534 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/exp \
  --mount "type=bind,src=$PWD/loopedminicpm,dst=/exp/loopedminicpm,readonly" \
  --mount "type=bind,src=$WORK/candidates.json,dst=/candidates.json,readonly" \
  loopedminicpm-lcb-judge:py312-np226 python -m loopedminicpm.reasoning_mix_data judge \
  --input /candidates.json > "$WORK/judge.json"
python -m loopedminicpm.reasoning_mix_data build --candidates "$WORK/candidates.json" \
  --judge "$WORK/judge.json" --control "$R1/corpus/examples.json" --target "$BASE" --out "$WORK/corpus"
python -m loopedminicpm.reasoning_mix_eval freeze --raw "$LCB/test6.jsonl" --out "$WORK/screen-cohort" \
  --exclude "$R1/cohort/cohort.json" --exclude "$R1/confirm-cohort/cohort.json" \
  --exclude "$R1/cohorts/screen/cohort.json" --exclude "$R1/cohorts/confirm/cohort.json"
python -m loopedminicpm.reasoning train --target "$BASE" --adapter "$LOOP" \
  --data "$WORK/corpus/examples.json" --passes 2 --site exit --steps 80 --out "$WORK/mixed-t2"
COHORT="$WORK/screen-cohort"
RUN="$WORK/screen-pair"
python -m loopedminicpm.reasoning_mix_eval generate --target "$BASE" --adapter "$LOOP" \
  --data "$WORK/corpus/examples.json" --cohort "$COHORT" --out "$RUN" \
  --control "$R1/exit-t2/step-80" --t2 "$WORK/mixed-t2/step-80" \
  --mode stdio_t2 --mode mixed_t2
```

Score `$RUN` with the [offline LiveCodeBench Docker command](REASONING_REPRO.md)
using the new `$COHORT` and the same pinned tester. Then summarize:

```sh
python -m loopedminicpm.reasoning_mix_eval summarize --cohort "$COHORT" \
  --run "$RUN" --out "$WORK/screen-pair.json"
```

Use the original exclusions or reproduce them with the same parent directory
names in the prior guide. Reference test wall timeouts can vary across
machines; compare the source, corpus, and cohort hashes before comparing
checkpoints. The [R3 plan](REASONING_MIX_PLAN.md) records the evaluation gate.
