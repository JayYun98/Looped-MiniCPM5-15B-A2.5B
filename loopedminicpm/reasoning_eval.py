"""Freeze unused LiveCodeBench cohorts and evaluate the native thinking adapters."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from .data import write_json
from .lcb import DATA_REVISION, DATA_SHA256, DEADLINE, JUDGE_REVISION, MAX_NEW, case_id, digest, render

KEY = "loopedminicpm-reasoning-r1"
MODES = {"trained_t1": (1, True), "trained_t2": (2, True), "stock_t1": (1, False), "stock_t2": (2, False)}
MONTHS = ("2025-01", "2025-02", "2025-03")


def order(key, value):
    return hashlib.sha256(f"{KEY}:{key}:{value}".encode()).digest()


def freeze(a):
    if a.out.exists() or digest(a.raw) != DATA_SHA256:
        raise ValueError("Need a new directory and the pinned LiveCodeBench v6 increment")
    excluded = set()
    for path in a.exclude:
        items = {r["id"] for r in json.loads(path.read_text())["items"]}
        excluded.update(items)
    if len(excluded) != 36:
        raise ValueError("Supply both previously evaluated cohorts")
    with a.raw.open() as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != 175 or not excluded <= {case_id(r) for r in rows}:
        raise ValueError("Unexpected increment or exclusion set")
    cohorts = {"screen": [], "confirm": []}
    for month in MONTHS:
        for difficulty in ("easy", "medium"):
            strata = sorted(
                (r for r in rows if r["contest_date"].startswith(month) and r["difficulty"] == difficulty
                 and case_id(r) not in excluded),
                key=lambda r: order("select", case_id(r)),
            )
            if len(strata) < 6:
                raise ValueError(f"Need six unused cases for {month}/{difficulty}")
            cohorts["screen"].extend(strata[:2])
            cohorts["confirm"].extend(strata[2:6])
    if set(map(case_id, cohorts["screen"])).intersection(map(case_id, cohorts["confirm"])):
        raise ValueError("Research cohorts cannot share problems")
    for name, items in cohorts.items():
        items.sort(key=lambda row: order("run", case_id(row)))
        dest = a.out / name
        dest.mkdir(parents=True, exist_ok=False)
        write_json(dest / "prompts.json", [dict(id=case_id(r), **{k: r[k] for k in (
            "question_content", "starter_code", "difficulty", "contest_date", "question_id", "platform",
        )}) for r in items])
        write_json(dest / "judge-cases.json", {case_id(r): {k: r[k] for k in (
            "public_test_cases", "private_test_cases", "metadata",
        )} for r in items})
        write_json(dest / "cohort.json", dict(
            name=name, key=KEY, data_revision=DATA_REVISION, raw_sha256=DATA_SHA256,
            judge_revision=JUDGE_REVISION, excluded_cohorts={p.parent.name: digest(p) for p in a.exclude},
            prompts_sha256=digest(dest / "prompts.json"), judge_cases_sha256=digest(dest / "judge-cases.json"),
            items=[dict(id=case_id(r), difficulty=r["difficulty"], date=r["contest_date"]) for r in items],
        ))
        print("FROZEN", name, len(items), digest(dest / "cohort.json"), flush=True)


def generate(a):
    if len(a.mode) != len(set(a.mode)):
        raise ValueError("Need distinct evaluation arms")
    arms = {}
    for mode in a.mode:
        depth, tuned = MODES[mode]
        path = getattr(a, f"t{depth}") if tuned else None
        if tuned and path is None:
            raise ValueError(f"Missing --t{depth} for the requested trained arm")
        arms[mode] = (depth, path)

    def verify(metadata):
        if len(metadata) == 2:
            left, right = metadata.values()
            if any(left[k] != right[k] for k in ("data_sha256", "step", "seed", "lr")):
                raise ValueError("Trained arms differ in their dataset, optimizer, or update count")

    evaluate_arms(a, arms, KEY, verify)


def evaluate_arms(a, arms, key, verify, *, decoding=None):
    import mlx.core as mx

    from .experiment import settings
    from .loopcd import generate as greedy
    from .reasoning import SEED, applied, close_token, load, restore
    from .short_plan import prompt as thinking_prompt

    manifest = json.loads((a.cohort / "cohort.json").read_text())
    prompts = a.cohort / "prompts.json"
    rows = json.loads(prompts.read_text())
    if (manifest.get("key") != key or digest(prompts) != manifest["prompts_sha256"] or
            [(r["id"], r["difficulty"]) for r in rows] != [(r["id"], r["difficulty"]) for r in manifest["items"]]):
        raise ValueError("Evaluation prompts do not match the precommitted cohort")
    settings(SEED)
    target, tok = load(a.target, a.adapter)
    close = close_token(tok)
    overlays, metadata = {}, {}
    for mode, (depth, path) in arms.items():
        if path is not None:
            overlay, metadata[mode] = restore(target, a.adapter, path, depth)
            overlays[mode] = overlay.freeze()
    verify(metadata)
    modes = list(arms)
    if decoding is not None and decoding.keys() - arms.keys():
        raise ValueError("Found decoding settings for an unknown evaluation arm")
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / "settings.json", dict(modes=modes, cohort_sha256=digest(a.cohort / "cohort.json"),
               cap=MAX_NEW, deadline=DEADLINE, thinking="native", overlays=metadata,
               loop_sha256=digest(a.adapter / "adapter.safetensors"),
               mlx=mx.__version__, device=mx.device_info()["device_name"],
               **({"decoding": decoding} if decoding else {})))

    def produce(mode, prompt, cap):
        depth, _ = arms[mode]
        target.passes = depth
        prefix = thinking_prompt(tok, prompt)
        with applied(target, overlays.get(mode)):
            trace = greedy(target, prefix, tok.eos_token_ids, cap, profile=True,
                           **(decoding or {}).get(mode, {}))
        tokens = trace["tokens"]
        begin = tokens.index(close) + 1 if close in tokens else None
        cut = sum(t <= DEADLINE for t in trace["token_seconds"])

        def visible(end):
            return "" if begin is None or end <= begin else tok.decode(tokens[begin:end], skip_special_tokens=True)

        return dict(**trace, prompt_tokens=len(prefix), thinking_tokens=begin or len(tokens),
                    closed_thinking=begin is not None, completion=visible(len(tokens)),
                    deadline_completion=visible(cut), deadline_tokens=cut)

    for mode in modes:
        produce(mode, "Write a short Python function to add two integers.", 8)
    with (a.out / "generations.jsonl").open("x", buffering=1) as f:
        for i, row in enumerate(rows):
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                trace = produce(mode, render(row), MAX_NEW)
                f.write(json.dumps(dict(id=row["id"], difficulty=row["difficulty"], mode=mode, **trace)) + "\n")
                print("REASONING_EVAL", row["id"], mode, len(trace["tokens"]), trace["closed_thinking"],
                      round(trace["seconds"], 2), flush=True)


def summarize(a):
    cohort_file = a.cohort / "cohort.json"
    manifest = json.loads(cohort_file.read_text())
    ids = {r["id"] for r in manifest["items"]}
    by_arm = {}
    for path in a.run:
        cfg = json.loads((path / "settings.json").read_text())
        if (cfg["cohort_sha256"], cfg["cap"], cfg["deadline"], cfg["thinking"]) != (
            digest(cohort_file), MAX_NEW, DEADLINE, "native",
        ):
            raise ValueError("Incompatible scoring settings")
        scores = json.loads((path / "scores.json").read_text())
        with (path / "generations.jsonl").open() as f:
            traces = [json.loads(line) for line in f]
        for mode in cfg["modes"]:
            if mode in by_arm:
                raise ValueError("Repeated mode")
            grades = [x for x in scores if x["mode"] == mode]
            texts = [x for x in traces if x["mode"] == mode]
            if len(grades) != len(ids) or {r["id"] for r in grades} != ids or len(texts) != len(ids):
                raise ValueError("Only complete paired results can be summarized")
            by_arm[mode] = dict(
                solved=sorted(g["id"] for g in grades if g["fixed_token"]["passed"]),
                medium=sorted(g["id"] for g in grades if g["fixed_token"]["passed"] and g["difficulty"] == "medium"),
                within_6s=sorted(g["id"] for g in grades if g["fixed_time"]["passed"]),
                closed_thinking=sum(t["closed_thinking"] for t in texts),
                median_tokens=statistics.median(g["tokens"] for g in grades),
                median_seconds=statistics.median(g["seconds"] for g in grades),
                total_seconds=sum(g["seconds"] for g in grades),
            )
    one, two = by_arm["trained_t1"], by_arm["trained_t2"]
    n = len(ids)
    first = len(two["solved"]) - len(one["solved"]) >= {"screen": 2, "confirm": 4}[manifest["name"]]
    first = first and len(two["medium"]) > len(one["medium"])
    stock_arms = [by_arm.get(s) for s in ("stock_t1", "stock_t2")]
    promoted = first and all(s is not None and len(two["solved"]) >= len(s["solved"]) for s in stock_arms)
    result = dict(cohort=manifest["name"], n=n, by_arm=by_arm, paired_threshold=first,
                  stock_comparison_complete=all(s is not None for s in stock_arms), promotes=promoted,
                  t2_only=sorted(set(two["solved"]) - set(one["solved"])),
                  t1_only=sorted(set(one["solved"]) - set(two["solved"])))
    write_json(a.out, result)
    print("SUMMARY", manifest["name"], {k: (len(v["solved"]), len(v["within_6s"])) for k, v in by_arm.items()},
          "paired_threshold", first, "promotes", promoted, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    for name in ("raw", "out"):
        f.add_argument("--" + name, type=Path, required=True)
    f.add_argument("--exclude", type=Path, action="append", required=True)
    g = sub.add_parser("generate")
    for name in ("target", "adapter", "cohort", "out"):
        g.add_argument("--" + name, type=Path, required=True)
    for name in ("t1", "t2"):
        g.add_argument("--" + name, type=Path)
    g.add_argument("--mode", choices=MODES, action="append", required=True)
    s = sub.add_parser("summarize")
    for name in ("cohort", "out"):
        s.add_argument("--" + name, type=Path, required=True)
    s.add_argument("--run", type=Path, action="append", required=True)
    a = p.parse_args()
    {"freeze": freeze, "generate": generate, "summarize": summarize}[a.command](a)


if __name__ == "__main__":
    main()
