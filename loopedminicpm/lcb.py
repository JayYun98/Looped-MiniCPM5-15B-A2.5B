"""Freeze the LiveCodeBench v6 cohort and produce paired local greedy traces."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

from .data import write_json

DATA_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
DATA_SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
JUDGE_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
MODES = ("stock", "lora", "loop_init", "loop", "loopcd")
MONTHS = ("2025-02", "2025-03", "2025-04")
COHORT_KEY = "loopedminicpm-loopcd-lcb-v1"
MAX_NEW = 768
DEADLINE = 6.0
STRENGTH = 0.3
PLAUSIBILITY = 0.1


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def case_id(row):
    return f"{row['platform']}:{row['question_id']}"


def select(raw, out):
    raw_sha256 = digest(raw)
    if raw_sha256 != DATA_SHA256:
        raise ValueError("Expected the pinned LiveCodeBench v6 increment (test6.jsonl)")
    all_items = [json.loads(line) for line in raw.open()]
    if len(all_items) != 175 or len({case_id(row) for row in all_items}) != 175:
        raise ValueError("Expected the 175 unique rows of the LiveCodeBench v6 increment")
    selected = []
    for month in MONTHS:
        for difficulty in ("easy", "medium"):
            group = [r for r in all_items if r["contest_date"].startswith(month) and r["difficulty"] == difficulty]
            group.sort(key=lambda row: hashlib.sha256(f"{COHORT_KEY}:{case_id(row)}".encode()).digest())
            if len(group) < 2:
                raise ValueError(f"Not enough rows in {month}/{difficulty}")
            selected.extend(group[:2])
    # Interleave strata for running; commit IDs before any generation.
    selected.sort(key=lambda row: hashlib.sha256(f"run-order:{case_id(row)}".encode()).digest())
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "prompts.json", [dict(id=case_id(row), **{key: row[key] for key in (
        "question_id", "question_content", "starter_code", "difficulty", "contest_date", "platform",
    )}) for row in selected])
    write_json(out / "judge-cases.json", {case_id(row): {key: row[key] for key in (
        "public_test_cases", "private_test_cases", "metadata",
    )} for row in selected})
    write_json(out / "cohort.json", dict(data_revision=DATA_REVISION, judge_revision=JUDGE_REVISION,
               selection_key=COHORT_KEY, raw_sha256=raw_sha256, prompts_sha256=digest(out / "prompts.json"),
               judge_cases_sha256=digest(out / "judge-cases.json"),
               items=[dict(id=case_id(row), date=row["contest_date"], difficulty=row["difficulty"]) for row in selected]))
    print("LCB cohort", [(case_id(row), row["difficulty"]) for row in selected], flush=True)


def render(row):
    if row["starter_code"].strip():
        condition = "Implement the function using this exact starter signature. Do not read standard input.\n\n" + row["starter_code"]
    else:
        condition = "Write a complete program. Read the input from standard input and print the required output."
    return ("Solve the following competitive programming problem. Return only the complete Python 3 solution "
            "inside one ```python code block.\n\n" + row["question_content"].strip() + "\n\n" + condition)


def select_run(items, length_check):
    if not length_check:
        return items, MODES, MAX_NEW
    medium = [row for row in items if row["difficulty"] == "medium"]
    return medium[:2], ("loop", "loopcd"), 2048


@contextmanager
def variant(target, mode, trained, initial, original, lora, attention):
    before = target.passes, target.mixer, attention.o_proj
    if before[2] is not original:
        raise ValueError("Previous LoRA condition was not restored")
    try:
        target.passes = 1 if mode in ("stock", "lora") else 2
        target.mixer = initial if mode == "loop_init" else trained
        attention.o_proj = lora if mode == "lora" else original
        yield STRENGTH if mode == "loopcd" else 0.0
    finally:
        target.passes, target.mixer, attention.o_proj = before


def run(a):
    import mlx.core as mx

    from .data import prompt_ids
    from .experiment import settings
    from .loopcd import generate
    from .lora_control import attention_at_exit, load_lora
    from .model import Mixer, load_target

    cohort = json.loads((a.cohort / "cohort.json").read_text())
    prompts_path = a.cohort / "prompts.json"
    if digest(prompts_path) != cohort["prompts_sha256"]:
        raise ValueError("Frozen prompt cohort does not match its manifest")
    prompts = json.loads(prompts_path.read_text())
    if len(prompts) != 12 or [r["id"] for r in prompts] != [r["id"] for r in cohort["items"]]:
        raise ValueError("Unexpected LiveCodeBench problem set")
    prompts, modes, max_new = select_run(prompts, a.length_check)
    a.out.mkdir(parents=True, exist_ok=True)
    config = dict(cohort_sha256=digest(a.cohort / "cohort.json"), adapter_sha256=digest(a.adapter / "adapter.safetensors"),
                  lora_sha256=digest(a.lora) if "lora" in modes else None, max_new=max_new, deadline=DEADLINE, modes=list(modes),
                  loopcd=dict(strength=STRENGTH, plausibility=PLAUSIBILITY), python="3.12", mlx=mx.__version__,
                  device=mx.device_info()["device_name"])
    cfg_path, trace_path = a.out / "decode-settings.json", a.out / "generations.jsonl"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != config:
        raise ValueError("Tracing settings changed; use a new output directory")
    write_json(cfg_path, config)
    visited = set()
    if trace_path.exists():
        with trace_path.open() as f:
            for line in f:
                row = json.loads(line)
                k = (row["id"], row["mode"])
                if k in visited:
                    raise ValueError("Duplicate generation in trace")
                visited.add(k)
    settings(242)
    target, tokenizer = load_target(a.target, a.adapter)
    trained = target.mixer
    initial = Mixer(target.args.hidden_size, target.spec)
    attention = attention_at_exit(target)
    original = attention.o_proj
    lora = load_lora(target, a.lora) if "lora" in modes else None
    eos = set(tokenizer.eos_token_ids)
    warm = prompt_ids(tokenizer, "Write a Python function that doubles an integer.")
    for mode in modes:
        with variant(target, mode, trained, initial, original, lora, attention) as strength:
            generate(target, warm, eos, 8, strength=strength)

    with trace_path.open("a", buffering=1) as sink:
        for i, row in enumerate(prompts):
            ids = prompt_ids(tokenizer, render(row))
            # Rotate condition order across questions so coldness is not tied to one arm.
            shift = i % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                if (row["id"], mode) in visited:
                    continue
                with variant(target, mode, trained, initial, original, lora, attention) as strength:
                    trace = generate(target, ids, eos, max_new, strength=strength, plausibility=PLAUSIBILITY, profile=True)
                full = tokenizer.decode(trace["tokens"], skip_special_tokens=True)
                cut = sum(time <= DEADLINE for time in trace["token_seconds"])
                timed = tokenizer.decode(trace["tokens"][:cut], skip_special_tokens=True)
                item = dict(id=row["id"], difficulty=row["difficulty"], mode=mode, prompt_tokens=len(ids),
                            **trace, completion=full, deadline_completion=timed, deadline_tokens=cut)
                sink.write(json.dumps(item, ensure_ascii=False) + "\n")
                print("LCB", row["id"], mode, len(trace["tokens"]), round(trace["seconds"], 2), trace["finish"],
                      "guided", trace["changed"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    routes = p.add_subparsers(dest="action", required=True)
    choose = routes.add_parser("select")
    choose.add_argument("--raw", type=Path, required=True)
    choose.add_argument("--out", type=Path, required=True)
    generate = routes.add_parser("generate")
    for name in ("target", "adapter", "cohort", "out"):
        generate.add_argument(f"--{name}", type=Path, required=True)
    generate.add_argument("--lora", type=Path)
    generate.add_argument("--length-check", action="store_true", help="Run the two-case output-length diagnostic")
    a = p.parse_args()
    if a.action == "select":
        select(a.raw, a.out)
    else:
        if not a.length_check and a.lora is None:
            p.error("The five-condition run requires --lora")
        run(a)


if __name__ == "__main__":
    main()
