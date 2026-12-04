"""Measure the effect of adding function-signature tasks to the exit adapter."""

import argparse
import json
import statistics
from pathlib import Path

from .data import write_json
from .lcb import DATA_REVISION, DATA_SHA256, DEADLINE, JUDGE_REVISION, MAX_NEW, case_id, digest
from .reasoning_eval import KEY as ORIGINAL_KEY, evaluate_arms
from .reasoning_mix_data import BASELINE_DATA, RECIPE, rank

LOCKED = "462ac4b81cd63b99efc20cb06ad2aec763b7f10cc5f652b1c3079957309f5ce6"
ARMS = {"stdio_t2": (2, "control"), "mixed_t2": (2, "t2"), "mixed_t1": (1, "t1"),
        "stock_t1": (1, None), "stock_t2": (2, None)}


def interface(row):
    return "function" if row["starter_code"].strip() else "stdio"


def freeze(a):
    if digest(a.raw) != DATA_SHA256:
        raise ValueError("Need the pinned LiveCodeBench v6 increment")
    excluded = set()
    for path in a.exclude:
        excluded.update(r["id"] for r in json.loads(path.read_text())["items"])
    if len(a.exclude) != 4 or len(excluded) != 72 or LOCKED not in {digest(p) for p in a.exclude}:
        raise ValueError("Exclude both old evaluations, the R1/R2 screen, and the original lock")
    rows = [json.loads(line) for line in a.raw.open()]
    if len(rows) != 175 or not excluded <= {case_id(r) for r in rows}:
        raise ValueError("Unexpected evaluation universe")
    picked = []
    for kind in ("function", "stdio"):
        for difficulty, n in (("easy", 1), ("medium", 5)):
            eligible = [r for r in rows if case_id(r) not in excluded and
                        interface(r) == kind and r["difficulty"] == difficulty]
            if len(eligible) < n:
                raise ValueError(f"Shortfall for {kind}/{difficulty}")
            picked.extend(sorted(eligible, key=lambda r: rank("choose:" + case_id(r)))[:n])
    picked.sort(key=lambda r: rank("order:" + case_id(r)))
    a.out.mkdir(parents=True, exist_ok=False)
    prompts = a.out / "prompts.json"
    cases = a.out / "judge-cases.json"
    write_json(prompts, [dict(id=case_id(r), **{k: r[k] for k in (
        "question_content", "starter_code", "difficulty", "contest_date", "question_id", "platform",
    )}) for r in picked])
    write_json(cases, {case_id(r): {k: r[k] for k in ("public_test_cases", "private_test_cases", "metadata")}
                       for r in picked})
    write_json(a.out / "cohort.json", dict(
        name="mix-screen", key=RECIPE, data_revision=DATA_REVISION, raw_sha256=DATA_SHA256,
        judge_revision=JUDGE_REVISION, excluded_cohorts={p.parent.name: digest(p) for p in a.exclude},
        prompts_sha256=digest(prompts), judge_cases_sha256=digest(cases),
        items=[dict(id=case_id(r), difficulty=r["difficulty"], interface=interface(r)) for r in picked],
    ))
    print("FUNCTION_SCREEN_FROZEN", len(picked), digest(a.out / "cohort.json"), flush=True)


def cohort_key(path):
    p = path / "cohort.json"
    manifest = json.loads(p.read_text())
    if digest(p) == LOCKED:
        return ORIGINAL_KEY, manifest
    if manifest.get("key") != RECIPE or manifest.get("name") != "mix-screen":
        raise ValueError("Unexpected screen or confirmation cohort")
    return RECIPE, manifest


def generate(a):
    from .reasoning import LR, SEED

    if len(set(a.mode)) != len(a.mode):
        raise ValueError("Need distinct evaluation arms")
    key, _ = cohort_key(a.cohort)
    data = json.loads(a.data.read_text())
    if data.get("recipe") != RECIPE or data.get("control_data_sha256") != BASELINE_DATA:
        raise ValueError("Use the fixed mixed corpus")
    ds = digest(a.data)
    arms = {}
    for m in a.mode:
        depth, arg = ARMS[m]
        p = getattr(a, arg) if arg else None
        if arg and p is None:
            raise ValueError(f"Missing --{arg} for {m}")
        arms[m] = (depth, p)

    def verify(metadata):
        for mode, cfg in metadata.items():
            expected = BASELINE_DATA if mode == "stdio_t2" else ds
            site = "attention" if mode == "mixed_t1" else "exit"
            if (cfg["data_sha256"], cfg.get("site", "attention"), cfg["step"], cfg["seed"], cfg["lr"]) != (
                    expected, site, 80, SEED, LR):
                raise ValueError(f"Incompatible checkpoint: {mode}")

    evaluate_arms(a, arms, key, verify)


def summarize(a):
    key, manifest = cohort_key(a.cohort)
    if digest(a.cohort / "prompts.json") != manifest["prompts_sha256"]:
        raise ValueError("Prompts do not match the frozen cohort")
    rows = json.loads((a.cohort / "prompts.json").read_text())
    interfaces = {r["id"]: interface(r) for r in rows}
    ids = {(r["id"], r["difficulty"]) for r in manifest["items"]}
    cohort_sha = digest(a.cohort / "cohort.json")
    arms = {}
    run_identity = None
    for run in a.run:
        cfg = json.loads((run / "settings.json").read_text())
        if (cfg["cohort_sha256"], cfg["cap"], cfg["deadline"], cfg["thinking"]) != (
                cohort_sha, MAX_NEW, DEADLINE, "native"):
            raise ValueError("Incompatible scoring settings")
        identity = (cfg["mlx"], cfg["device"], cfg["loop_sha256"])
        if run_identity and run_identity != identity:
            raise ValueError("Runs use different environments or loop weights")
        run_identity = identity
        grades = json.loads((run / "scores.json").read_text())
        traces = [json.loads(line) for line in (run / "generations.jsonl").open()]
        for arm in cfg["modes"]:
            if arm in arms:
                raise ValueError("Repeated mode")
            g = {(r["id"], r["difficulty"]): r for r in grades if r["mode"] == arm}
            t = {(r["id"], r["difficulty"]): r for r in traces if r["mode"] == arm}
            if g.keys() != ids or t.keys() != ids:
                raise ValueError("Need fully paired results")
            arms[arm] = {}
            for group in ("all", "function", "stdio"):
                sample = [pair for pair in sorted(ids) if group == "all" or interfaces[pair[0]] == group]
                arms[arm][group] = dict(
                    n=len(sample), solved=sum(g[i]["fixed_token"]["passed"] for i in sample),
                    medium=sum(g[i]["fixed_token"]["passed"] and i[1] == "medium" for i in sample),
                    within_6s=sum(g[i]["fixed_time"]["passed"] for i in sample),
                    closed=sum(t[i]["closed_thinking"] for i in sample),
                    median_tokens=statistics.median(g[i]["tokens"] for i in sample),
                    median_seconds=statistics.median(g[i]["seconds"] for i in sample),
                    solved_ids=[i[0] for i in sample if g[i]["fixed_token"]["passed"]],
                )
    candidate = arms["mixed_t2"]
    control = arms.get("stdio_t2")
    t1 = arms.get("mixed_t1")
    domain_pass = bool(
        control and candidate["function"]["solved"] - control["function"]["solved"] >= 2
        and candidate["all"]["solved"] >= control["all"]["solved"]
        and candidate["all"]["within_6s"] >= control["all"]["within_6s"]
    )
    depth_pass = bool(
        t1 and candidate["all"]["solved"] - t1["all"]["solved"] >= (4 if key == ORIGINAL_KEY else 2)
        and candidate["all"]["medium"] > t1["all"]["medium"]
    )
    stocks_pass = all(name in arms and candidate["all"]["solved"] >= arms[name]["all"]["solved"]
                      for name in ("stock_t1", "stock_t2"))
    result = dict(cohort=manifest["name"], by_arm=arms, domain_pass=domain_pass, depth_pass=depth_pass,
                  stocks_pass=stocks_pass,
                  ready_for_lock=(key == RECIPE and domain_pass and depth_pass and stocks_pass),
                  paid_gate=(key == ORIGINAL_KEY and depth_pass and stocks_pass))
    write_json(a.out, result)
    print("FUNCTION_MIX_SUMMARY", manifest["name"],
          {arm: (r["function"]["solved"], r["all"]["solved"], r["all"]["within_6s"]) for arm, r in arms.items()},
          "domain", domain_pass, "depth", depth_pass, "stocks", stocks_pass, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    for arg in ("raw", "out"):
        f.add_argument("--" + arg, required=True, type=Path)
    f.add_argument("--exclude", required=True, type=Path, action="append")
    f.set_defaults(run_action=freeze)
    g = sub.add_parser("generate")
    for arg in ("data", "target", "adapter", "cohort", "out"):
        g.add_argument("--" + arg, required=True, type=Path)
    for arg in ("control", "t1", "t2"):
        g.add_argument("--" + arg, type=Path)
    g.add_argument("--mode", required=True, action="append", choices=ARMS)
    g.set_defaults(run_action=generate)
    s = sub.add_parser("summarize")
    for arg in ("cohort", "out"):
        s.add_argument("--" + arg, required=True, type=Path)
    s.add_argument("--run", required=True, type=Path, action="append")
    s.set_defaults(run_action=summarize)
    a = p.parse_args()
    a.run_action(a)


if __name__ == "__main__":
    main()
