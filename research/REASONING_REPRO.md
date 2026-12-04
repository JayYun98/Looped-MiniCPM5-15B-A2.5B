# Reproduce the R1 reasoning pilot

Use the pinned [MLX environment](../requirements.txt), MiniCPM base and v0.2 loop
from [the main experiment](../README.md). From the repository root, set
`WORK`, `BASE`, and `LOOP` to absolute paths. Keep `WORK` outside release
files. For LiveCodeBench, use the [pinned data, tester, and offline image
setup](LOOPCD_RESULTS.md#reproduce). Set `LCB` to its work directory; it needs
`test6.jsonl` and `public/lcb_runner/evaluation/testing_util.py`.

```sh
export PYTHONPATH="$PWD"
mkdir -p "$WORK"
python - "$WORK" <<'PY'
from hashlib import file_digest
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
from loopedminicpm.data import write_json
from loopedminicpm.reasoning_data import REPO, REVISION, SUBSET

work = Path(sys.argv[1])
root = work / "source"
snapshot_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                  allow_patterns=[f"{SUBSET}/*.parquet"], local_dir=root, token=False)
files = {}
for path in sorted((root / SUBSET).glob("*.parquet")):
    with path.open("rb") as f:
        files[str(path.relative_to(root))] = dict(
            bytes=path.stat().st_size, sha256=file_digest(f, "sha256").hexdigest())
write_json(work / "source.json", dict(repo=REPO, revision=REVISION, files=files))
PY
python -m loopedminicpm.reasoning_data shortlist --source "$WORK/source.json" \
  --shards "$WORK/source" --out "$WORK/shortlist.json"
docker run --rm --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --pids-limit 32 --memory 768m --cpus 2 --cap-drop ALL --security-opt no-new-privileges \
  --user 65534:65534 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/exp \
  --mount "type=bind,src=$PWD/loopedminicpm,dst=/exp/loopedminicpm,readonly" \
  --mount "type=bind,src=$WORK/shortlist.json,dst=/shortlist.json,readonly" \
  loopedminicpm-lcb-judge:py312-np226 python -m loopedminicpm.reasoning_data judge \
  --input /shortlist.json > "$WORK/reference.json"
python -m loopedminicpm.reasoning build --target "$BASE" --shortlist "$WORK/shortlist.json" \
  --judge "$WORK/reference.json" --out "$WORK/corpus"
python -m loopedminicpm.lcb select --raw "$LCB/test6.jsonl" --out "$WORK/cohort"
python -m loopedminicpm.direct_eval freeze --raw "$LCB/test6.jsonl" \
  --exclude "$WORK/cohort" --out "$WORK/confirm-cohort"
python -m loopedminicpm.reasoning_eval freeze --raw "$LCB/test6.jsonl" \
  --exclude "$WORK/cohort/cohort.json" --exclude "$WORK/confirm-cohort/cohort.json" --out "$WORK/cohorts"
for depth in 1 2; do
  python -m loopedminicpm.reasoning train --target "$BASE" --adapter "$LOOP" \
    --data "$WORK/corpus/examples.json" --passes "$depth" --out "$WORK/t${depth}"
done
COHORT="$WORK/cohorts/screen"
RUN="$WORK/screen-trained"
python -m loopedminicpm.reasoning_eval generate --target "$BASE" --adapter "$LOOP" \
  --cohort "$COHORT" --t1 "$WORK/t1/step-160" --t2 "$WORK/t2/step-160" \
  --mode trained_t1 --mode trained_t2 --out "$RUN"
docker run --rm --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --pids-limit 32 --memory 768m --cpus 1 --cap-drop ALL --security-opt no-new-privileges \
  --user 65534:65534 --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/exp:/judge \
  --mount "type=bind,src=$PWD/loopedminicpm,dst=/exp/loopedminicpm,readonly" \
  --mount "type=bind,src=$LCB/public,dst=/judge,readonly" \
  --mount "type=bind,src=$COHORT,dst=/cohort,readonly" \
  --mount "type=bind,src=$RUN,dst=/run,readonly" loopedminicpm-lcb-judge:py312-np226 sh -ec \
  'python -m loopedminicpm.direct_eval score --cohort /cohort --run /run --out /tmp/score.json >&2; cat /tmp/score.json' \
  > "$RUN/scores-inflight.json" && mv "$RUN/scores-inflight.json" "$RUN/scores.json"
python -m loopedminicpm.reasoning_eval summarize --cohort "$COHORT" --run "$RUN" \
  --out "$WORK/screen-paired.json"
```

Only if the paired threshold passes, run `generate` again with
`--mode stock_t1 --mode stock_t2`, score that new directory, and pass both runs
to `summarize`. A promotion on screen unlocks the separate confirm cohort.
Don't run the reference judge directly on the host. CPU timeouts can vary the
selected source rows; compare the corpus and cohort IDs in the run receipts
before treating two results as exact reproductions.

For the R2 repeat-exit trial after an R1 screen failure:

```sh
python -m loopedminicpm.reasoning train --target "$BASE" --adapter "$LOOP" \
  --data "$WORK/corpus/examples.json" --passes 2 --site exit --steps 80 --out "$WORK/exit-t2"
```

Check the 80-step validation loss against [the R2 screen rule](REASONING_EXIT_PLAN.md).
If it passes, repeat the screen commands with a fresh run directory,
`--t1 "$WORK/t1/step-80"` and `--t2 "$WORK/exit-t2/step-80"`.
