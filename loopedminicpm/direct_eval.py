"""Freeze an unused LCB cohort and compare Direct overlays with answer seeding."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .data import write_json
from .lcb import DATA_SHA256, DEADLINE, MAX_NEW, case_id, digest, render

MODES = {
    "stock": (1, False, False),
    "stock_prefix": (1, False, True),
    "loop": (2, False, False),
    "loop_prefix": (2, False, True),
    "stock_sft": (1, True, False),
    "stock_sft_prefix": (1, True, True),
    "loop_sft": (2, True, False),
    "loop_sft_prefix": (2, True, True),
    "stock_think": (1, False, False),
    "loop_think": (2, False, False),
    "loop_sft_think": (2, True, False),
}
HOLDOUT_MONTHS = ("2025-01", "2025-02", "2025-03")
THINK_MODES = {"stock_think", "loop_think", "loop_sft_think"}


def freeze_confirmation(raw, exclude, out):
    if digest(raw) != DATA_SHA256:
        raise ValueError("Use the pinned LiveCodeBench v6 increment")
    old = json.loads((exclude / "cohort.json").read_text())
    excluded = {row["id"] for row in old["items"]}
    with raw.open() as src:
        candidate = [row for line in src if case_id(row := json.loads(line)) not in excluded]
    chosen = []
    for month in HOLDOUT_MONTHS:
        for difficulty in ("easy", "medium"):
            rows = [r for r in candidate if r["contest_date"].startswith(month) and r["difficulty"] == difficulty]
            rows.sort(key=lambda r: hashlib.sha256(f"minicpm-direct-confirm-v1:{case_id(r)}".encode()).digest())
            if len(rows) < 4:
                raise ValueError(f"Not enough unused {month}/{difficulty} questions")
            chosen.extend(rows[:4])
    chosen.sort(key=lambda r: hashlib.sha256(f"direct-order:{case_id(r)}".encode()).digest())
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "prompts.json", [dict(id=case_id(r), **{k: r[k] for k in (
        "question_content", "starter_code", "difficulty", "contest_date", "question_id", "platform",
    )}) for r in chosen])
    write_json(out / "judge-cases.json", {case_id(r): {k: r[k] for k in (
        "public_test_cases", "private_test_cases", "metadata",
    )} for r in chosen})
    write_json(out / "cohort.json", dict(
        key="minicpm-direct-confirm-v1", raw_sha256=DATA_SHA256, excluded_sha256=digest(exclude / "cohort.json"),
        prompts_sha256=digest(out / "prompts.json"), judge_cases_sha256=digest(out / "judge-cases.json"),
        items=[dict(id=case_id(r), difficulty=r["difficulty"]) for r in chosen],
    ))
    print("DIRECT HOLDOUT", len(chosen), digest(out / "cohort.json"), flush=True)


def generate(a):
    import mlx.core as mx

    from .data import prompt_ids
    from .direct import FENCE
    from .experiment import settings
    from .loopcd import generate as greedy
    from .model import enabled, load_target, read_overlay, require_plain_loop
    from .short_plan import PLAN_TOKENS, generate as short_plan, prompt as plan_prompt

    manifest = json.loads((a.cohort / "cohort.json").read_text())
    prompt_file = a.cohort / "prompts.json"
    if digest(prompt_file) != manifest["prompts_sha256"]:
        raise ValueError("Cohort prompt checksum mismatch")
    rows = json.loads(prompt_file.read_text())
    if {r["id"] for r in rows} != {r["id"] for r in manifest["items"]}:
        raise ValueError("Cohort prompt IDs mismatch")
    if len(set(a.mode)) != len(a.mode):
        raise ValueError("Do not repeat a condition")
    require_plain_loop(a.adapter)
    settings(1429)
    target, tok = load_target(a.target, a.adapter)
    overlays = {}
    for depth, path in ((1, a.t1), (2, a.t2)):
        if any(MODES[m][:2] == (depth, True) for m in a.mode):
            if path is None:
                raise ValueError(f"Supply --t{depth} for the selected SFT modes")
            overlays[depth] = read_overlay(target, path, a.adapter, depth).freeze()
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / "settings.json", dict(
        modes=a.mode, cohort_sha256=digest(a.cohort / "cohort.json"),
        loop_sha256=digest(a.adapter / "adapter.safetensors"), cap=MAX_NEW, deadline=DEADLINE,
        mlx=mx.__version__, device=mx.device_info()["device_name"],
        thinking_cap=PLAN_TOKENS if THINK_MODES.intersection(a.mode) else None,
        overlays={f"t{i}": digest(p / "direct.safetensors") for i, p in ((1, a.t1), (2, a.t2)) if i in overlays},
    ))
    eos, fence_tokens = tok.eos_token_ids, tok.encode(FENCE, add_special_tokens=False)

    def run(mode, text, cap):
        depth, adapted, seeded = MODES[mode]
        target.passes = depth
        thinking = mode in THINK_MODES
        ids = plan_prompt(tok, text) if thinking else prompt_ids(tok, text)
        prefix = ids + fence_tokens if seeded else ids
        with enabled(target, overlays[depth] if adapted else None):
            trace = short_plan(target, tok, prefix, cap) if thinking else greedy(target, prefix, eos, cap, profile=True)
        cut = sum(t <= DEADLINE for t in trace["token_seconds"])
        extra = FENCE if seeded else ""
        start = trace.get("answer_start", 0)
        visible = lambda end: "" if start is None else extra + tok.decode(trace["tokens"][start:end], skip_special_tokens=True)
        return dict(**trace, prompt_tokens=len(prefix), completion=visible(len(trace["tokens"])),
                    deadline_tokens=cut, deadline_completion=visible(cut))

    warm = "Write a short Python function to add two integers."
    for m in a.mode:
        run(m, warm, 8)
    with (a.out / "generations.jsonl").open("x", buffering=1) as sink:
        for i, row in enumerate(rows):
            text = render(row)
            j = i % len(a.mode)
            for mode in a.mode[j:] + a.mode[:j]:
                item = run(mode, text, MAX_NEW)
                sink.write(json.dumps(dict(id=row["id"], difficulty=row["difficulty"], mode=mode, **item)) + "\n")
                print("DIRECT_LCB", row["id"], mode, len(item["tokens"]), round(item["seconds"], 2),
                      item["finish"], flush=True)


def score(a):
    from .lcb_judge import extract_code, grade, sample_for
    from .reasoning_data import require_sandbox

    require_sandbox()
    sys.set_int_max_str_digits(50000)
    manifest = json.loads((a.cohort / "cohort.json").read_text())
    config = json.loads((a.run / "settings.json").read_text())
    cases_file = a.cohort / "judge-cases.json"
    if config["cohort_sha256"] != digest(a.cohort / "cohort.json") or digest(cases_file) != manifest["judge_cases_sha256"]:
        raise ValueError("Judge and generation cohort do not match")
    cases = json.loads(cases_file.read_text())
    with (a.run / "generations.jsonl").open() as src:
        rows = [json.loads(line) for line in src]
    keys = {(item["id"], item["difficulty"], m) for item in manifest["items"] for m in config["modes"]}
    if len(rows) != len(keys) or {(r["id"], r["difficulty"], r["mode"]) for r in rows} != keys:
        raise ValueError("Need a complete paired comparison")
    cache, result = {}, []
    for row in rows:
        grades = {}
        sample, count = sample_for(cases[row["id"]])
        for name, field in (("fixed_token", "completion"), ("fixed_time", "deadline_completion")):
            code = extract_code(row[field])
            key = (row["id"], code)
            if key not in cache:
                cache[key] = grade(sample, code, count)
            grades[name] = cache[key]
        result.append(dict(id=row["id"], mode=row["mode"], difficulty=row["difficulty"], seconds=row["seconds"],
                           tokens=len(row["tokens"]), finish=row["finish"], deadline_tokens=row["deadline_tokens"],
                           **grades))
        print(row["id"], row["mode"], grades["fixed_token"]["passed"], grades["fixed_time"]["passed"], flush=True)
    write_json(a.out, result)


def math_check(a):
    from .data import prompt_ids
    from .experiment import _answer, greedy, matches_number, settings
    from .model import enabled, load_target, read_overlay, require_plain_loop

    require_plain_loop(a.adapter)
    settings(1429)
    model, tok = load_target(a.target, a.adapter)
    config = json.loads(a.banks.read_text())
    rows = [r for r in config["test"] if r["dataset"] == "gsm8k"][20:32]
    if len(rows) != 12 or len(a.mode) != len(set(a.mode)):
        raise ValueError("Use the fixed twelve math questions and distinct modes")
    checkpoints = {1: a.t1, 2: a.t2}
    overlays = {}
    for mode in a.mode:
        depth, trained, seeded = MODES[mode]
        if seeded or mode in THINK_MODES:
            raise ValueError("Use the default math chat turn across conditions")
        if trained and depth not in overlays:
            if checkpoints[depth] is None:
                raise ValueError(f"Supply --t{depth} for {mode}")
            overlays[depth] = read_overlay(model, checkpoints[depth], a.adapter, depth).freeze()
    records = []
    for i, row in enumerate(rows):
        prefix = prompt_ids(tok, row["prompt"])
        j = i % len(a.mode)
        for mode in a.mode[j:] + a.mode[:j]:
            model.passes, trained, _ = MODES[mode]
            with enabled(model, overlays[model.passes] if trained else None):
                ids, seconds = greedy(model, prefix, tok.eos_token_ids, 224)
            answer = _answer(tok.decode(ids))
            passed = matches_number(answer, row["answer"])
            records.append(dict(id=row["id"], mode=mode, passed=passed, new_tokens=len(ids), seconds=seconds))
            print("DIRECT_MATH", row["id"], mode, passed, len(ids), flush=True)
    write_json(a.out, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    choose = sub.add_parser("freeze")
    for k in ("raw", "exclude", "out"):
        choose.add_argument(f"--{k}", required=True, type=Path)
    run = sub.add_parser("generate")
    for k in ("target", "adapter", "cohort", "out"):
        run.add_argument(f"--{k}", required=True, type=Path)
    for k in ("t1", "t2"):
        run.add_argument(f"--{k}", type=Path)
    run.add_argument("--mode", action="append", choices=list(MODES), required=True)
    judge = sub.add_parser("score")
    for k in ("cohort", "run", "out"):
        judge.add_argument(f"--{k}", required=True, type=Path)
    math = sub.add_parser("math")
    for k in ("target", "adapter", "banks", "out"):
        math.add_argument(f"--{k}", required=True, type=Path)
    for k in ("t1", "t2"):
        math.add_argument(f"--{k}", type=Path)
    math.add_argument("--mode", action="append", choices=list(MODES), required=True)
    a = parser.parse_args()
    if a.action == "freeze":
        freeze_confirmation(a.raw, a.exclude, a.out)
    elif a.action == "generate":
        generate(a)
    elif a.action == "score":
        score(a)
    else:
        math_check(a)


if __name__ == "__main__":
    main()
