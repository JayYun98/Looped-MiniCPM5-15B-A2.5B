"""Freeze and score an independent LiveCodeBench screen for R4."""

import argparse
import json
import statistics
from pathlib import Path

from .data import write_json
from .direct_data import UNSUITABLE
from .lcb import DATA_REVISION, DATA_SHA256, DEADLINE, JUDGE_REVISION, MAX_NEW, case_id, digest
from .reasoning_eval import KEY as ORIGINAL_KEY, evaluate_arms
from .reasoning_mix_data import DECLARED, shingles
from .reasoning_mix_eval import LOCKED, interface
from .reasoning_outcome_data import KEY, MIXED_CORPUS, PARENT, mixed, order

V5_SHA = "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214"
DEV = "33ee95eb63db0716d8af52a01ff2058ae3902341ba0465ea2bb90f42ab7828be"
MODES = ("parent", "sft", "orpo", "stock_t1", "stock_t2")
DEPTH_MODES = ("sft", "sft_t1", "stock_t1", "stock_t2")
SCREEN = "39265cc1d38444b18c7b1f3ca71a7549eb9c9a0012fb641c25e5e27830c5bc8d"
ROUTE_KEY = "loopedminicpm-routing-r5"
ROUTE_SCREEN = "fc3ab1ca903945e415539c6aa69701ac1a8d2e70d4db40d87efe5c8404e5278c"
ROUTE_ARMS = ("sft", "orpo", "sft_t1")
EXPANSION_KEY = "loopedminicpm-expansion-r6"
EXPANSION_SCREEN = "67774700e77f2c7e216b9c1c2a0b704cf429b8748e5c5393b5da0c006eed7206"
HIDDEN_KEY = "loopedminicpm-hidden-guidance-r7"


def freeze(a):
    if digest(a.raw) != V5_SHA or digest(a.v6) != DATA_SHA256:
        raise ValueError("Use the pinned v5 and v6 source increments")
    source_ids = {case_id(json.loads(line)) for line in a.v6.open()}
    excluded = set()
    hashes = {digest(p) for p in a.exclude}
    for path in a.exclude:
        excluded.update(r["id"] for r in json.loads(path.read_text())["items"])
    if len(hashes) != 5 or not {LOCKED, DEV} <= hashes or len(excluded) != 84 or not excluded <= source_ids:
        raise ValueError("Need the four original cohorts plus the R3 screen")
    if a.prior_screen is not None:
        if digest(a.prior_screen) != SCREEN:
            raise ValueError("Need the fixed R4 screen for the routing exclusions")
        source_ids.update(r["id"] for r in json.loads(a.prior_screen.read_text())["items"])
    if a.prior_route is not None:
        if a.prior_screen is None or digest(a.prior_route) != ROUTE_SCREEN:
            raise ValueError("Expansion must exclude both of the previous v5 cohorts")
        source_ids.update(r["id"] for r in json.loads(a.prior_route.read_text())["items"])
    if a.prior_expansion is not None:
        if a.prior_route is None or digest(a.prior_expansion) != EXPANSION_SCREEN:
            raise ValueError("Hidden guidance must exclude all three prior v5 comparisons")
        source_ids.update(r["id"] for r in json.loads(a.prior_expansion.read_text())["items"])
    if digest(a.source) != mixed(a.mixed)["function_candidates_sha256"]:
        raise ValueError("Use the original LeetCode candidate source for overlap checks")
    training = json.loads(a.source.read_text())["candidates"]
    methods = {r["method"] for r in training}
    training_shingles = [shingles(x["prompt"].split("\n\n", 1)[-1].split("\n\nImplement the function", 1)[0])
                         for x in training]

    def eligible(row):
        if not "2024-10-01" <= row["contest_date"][:10] <= "2024-12-31" or case_id(row) in source_ids:
            return False
        if UNSUITABLE.search(row["question_content"]):
            return False
        if interface(row) == "function":
            if methods.intersection(DECLARED.findall(row["starter_code"])):
                return False
            sh = shingles(row["question_content"])
            for reference in training_shingles:
                n = len(sh & reference)
                if n >= 15 and n >= .65 * min(len(sh), len(reference)):
                    return False
        return True

    universe = [json.loads(line) for line in a.raw.open()]
    if len(universe) != 167 or len({case_id(row) for row in universe}) != 167:
        raise ValueError("Unexpected v5 source")
    rows = [r for r in universe if eligible(r)]
    chosen = []
    scope, key = "screen", KEY
    if a.prior_screen is not None:
        scope, key = "route-screen", ROUTE_KEY
    if a.prior_route is not None:
        scope, key = "expansion-screen", EXPANSION_KEY
    if a.prior_expansion is not None:
        scope, key = "hidden-guide-screen", HIDDEN_KEY
    for kind in ("function", "stdio"):
        for level, n in (("easy", 2), ("medium", 4)):
            candidates = [r for r in rows if interface(r) == kind and r["difficulty"] == level]
            if len(candidates) < n:
                raise ValueError(f"Need {n} clean cases in {kind}/{level}")
            chosen.extend(sorted(candidates, key=lambda r: order(scope, case_id(r)))[:n])
    chosen.sort(key=lambda r: order(scope + "-order", case_id(r)))
    a.out.mkdir(parents=True, exist_ok=False)
    prompts, tests = a.out / "prompts.json", a.out / "judge-cases.json"
    write_json(prompts, [dict(id=case_id(r), **{k: r[k] for k in (
        "question_content", "starter_code", "difficulty", "contest_date", "question_id", "platform",
    )}) for r in chosen])
    write_json(tests, {case_id(r): {k: r[k] for k in ("public_test_cases", "private_test_cases", "metadata")}
                       for r in chosen})
    route = dict(prior_screen_sha256=SCREEN) if a.prior_screen is not None else {}
    expansion = dict(prior_route_sha256=ROUTE_SCREEN) if a.prior_route is not None else {}
    hidden = dict(prior_expansion_sha256=EXPANSION_SCREEN) if a.prior_expansion is not None else {}
    write_json(a.out / "cohort.json", dict(name=f"{scope}-v5" if route else "outcome-screen-v5",
               key=key, raw_sha256=V5_SHA,
               **route, **expansion, **hidden,
               data_revision=DATA_REVISION, judge_revision=JUDGE_REVISION, excluded_cohort_sha256=sorted(hashes),
               v6_exclusion_sha256=DATA_SHA256, excluded_source_sha256=digest(a.source),
               prompts_sha256=digest(prompts), judge_cases_sha256=digest(tests),
               items=[dict(id=case_id(r), difficulty=r["difficulty"], interface=interface(r)) for r in chosen]))
    print("OUTCOME_SCREEN_FROZEN", len(chosen), digest(a.out / "cohort.json"), flush=True)


def route_cohort(manifest):
    return (manifest.get("key"), manifest.get("prior_screen_sha256"), manifest.get("raw_sha256")) == (
        ROUTE_KEY, SCREEN, V5_SHA
    )


def generate(a):
    manifest_path = a.cohort / "cohort.json"
    cohort_sha = digest(manifest_path)
    key = ORIGINAL_KEY if cohort_sha == LOCKED else KEY
    if cohort_sha not in {SCREEN, LOCKED}:
        if (cohort_sha != ROUTE_SCREEN or not route_cohort(json.loads(manifest_path.read_text())) or
                set(a.mode) != set(ROUTE_ARMS)):
            raise ValueError("Use a frozen comparison cohort and the declared arms")
        key = ROUTE_KEY
    locked_approval = None
    if cohort_sha == LOCKED:
        if set(a.mode) != set(DEPTH_MODES) or a.depth_approval is None:
            raise ValueError("Need all matched arms and a passed depth screen to open confirmation")
        locked_approval = json.loads(a.depth_approval.read_text())
        if (locked_approval["cohort"], locked_approval["depth_gate"]) != (SCREEN, True):
            raise ValueError("The R4 depth screen did not advance this candidate")

    from .reasoning import FILES, LR as PARENT_LR, SEED
    from .reasoning_outcome import EPOCHS, LR, ORPO_WEIGHT, read_corpus

    if len(set(a.mode)) != len(a.mode):
        raise ValueError("Need distinct evaluation arms")
    pairs, _, replay = read_corpus(a.data)
    expected_step = (len(pairs) + len(replay)) * EPOCHS
    data = digest(a.data)
    arms = {m: (1 if m.endswith("_t1") else 2, getattr(a, m, None)) for m in a.mode}
    if any(not m.startswith("stock_") and p is None for m, (_, p) in arms.items()):
        raise ValueError("Missing declared model checkpoint")
    parent_t1 = None
    if "sft_t1" in a.mode:
        if a.matched_parent is None:
            raise ValueError("Provide the matched one-pass stage-one checkpoint")
        cfg = json.loads((a.matched_parent / FILES[0]).read_text())
        parent_t1 = digest(a.matched_parent / FILES[1])
        if tuple(cfg[k] for k in ("weights_sha256", "passes", "data_sha256", "step", "seed", "lr")) != (
            parent_t1, 1, MIXED_CORPUS, 80, SEED, PARENT_LR
        ) or cfg.get("site", "attention") != "attention":
            raise ValueError("Mismatched one-pass stage-one checkpoint")
    def verify(metadata):
        for name, cfg in metadata.items():
            depth = arms[name][0]
            parent = PARENT if depth == 2 else parent_t1
            objective = "sft" if name == "sft_t1" else name
            if cfg.get("site", "attention") != ("exit" if depth == 2 else "attention"):
                raise ValueError("Wrong trainable site for the selected depth")
            if name == "parent":
                if (cfg["weights_sha256"], cfg["data_sha256"], cfg["step"]) != (PARENT, MIXED_CORPUS, 80):
                    raise ValueError("Use the exact R3 parent")
            elif tuple(cfg[k] for k in ("recipe", "parent_sha256", "data_sha256", "lr", "seed", "step", "epoch",
                                        "objective", "preference_weight")) != (
                KEY, parent, data, LR, SEED, expected_step, EPOCHS, objective, ORPO_WEIGHT if name == "orpo" else 0.
            ):
                raise ValueError(f"Mismatched R4 checkpoint: {name}")
            if locked_approval and cfg != locked_approval["checkpoint_settings"][name]:
                raise ValueError("Confirmation weights differ from the ones that passed the depth screen")

    evaluate_arms(a, arms, key, verify)


def measure(a, extra_cohort=None):
    path = a.cohort / "cohort.json"
    manifest = json.loads(path.read_text())
    identity = digest(path)
    if identity not in {LOCKED, SCREEN, ROUTE_SCREEN, extra_cohort}:
        raise ValueError("Use a frozen comparison cohort")
    expected = {r["id"]: r for r in manifest["items"]}
    prompt_path = a.cohort / "prompts.json"
    if digest(prompt_path) != manifest["prompts_sha256"]:
        raise ValueError("Prompts differ from the precommitted cohort")
    interfaces = {p["id"]: interface(p) for p in json.loads(prompt_path.read_text())}
    cfg = json.loads((a.run / "settings.json").read_text())
    if (cfg["cohort_sha256"], cfg["cap"], cfg["deadline"], cfg["thinking"]) != (identity, MAX_NEW, DEADLINE, "native"):
        raise ValueError("Use the fixed native-thinking scoring settings")
    grades = json.loads((a.run / "scores.json").read_text())
    generations = [json.loads(line) for line in (a.run / "generations.jsonl").open()]
    keyed = lambda row: (row["id"], row["mode"], row["difficulty"])
    g, t = ({keyed(row): row for row in rows} for rows in (grades, generations))
    complete = {(i, m, r["difficulty"]) for i, r in expected.items() for m in cfg["modes"]}
    if g.keys() != complete or t.keys() != complete or len(grades) != len(generations) or len(grades) != len(complete):
        raise ValueError("Missing or duplicated scored cases")
    stats = {}
    for mode in cfg["modes"]:
        stats[mode] = {}
        for group in ("all", "function", "stdio"):
            cases = [k for k in sorted(complete) if k[1] == mode and
                     (group == "all" or interfaces[k[0]] == group)]
            stats[mode][group] = dict(
                n=len(cases), solved=sum(g[k]["fixed_token"]["passed"] for k in cases),
                medium=sum(g[k]["fixed_token"]["passed"] and k[2] == "medium" for k in cases),
                within_6s=sum(g[k]["fixed_time"]["passed"] for k in cases),
                closed=sum(t[k]["closed_thinking"] for k in cases),
                median_tokens=statistics.median(g[k]["tokens"] for k in cases),
                median_seconds=statistics.median(g[k]["seconds"] for k in cases),
                solved_ids=[k[0] for k in cases if g[k]["fixed_token"]["passed"]],
                timed_solved_ids=[k[0] for k in cases if g[k]["fixed_time"]["passed"]],
            )
    return identity, cfg, stats


def summarize(a):
    identity, cfg, stats = measure(a)
    if identity != SCREEN:
        raise ValueError("The objective comparison uses the R4 development screen")
    parent, sft, orpo = (stats[m] for m in MODES[:3])
    preference = (orpo["function"]["solved"] - sft["function"]["solved"] >= 2 and
                  orpo["all"]["solved"] > max(sft["all"]["solved"], parent["all"]["solved"]) and
                  orpo["all"]["within_6s"] >= max(sft["all"]["within_6s"], parent["all"]["within_6s"]))
    sft_candidate = (sft["all"]["solved"] - parent["all"]["solved"] >= 2 and
                     sft["all"]["within_6s"] >= parent["all"]["within_6s"])
    write_json(a.out, dict(cohort=identity, by_arm=stats, preference_gate=preference,
                           sft_gate=sft_candidate, checkpoint_settings=cfg["overlays"]))
    print("OUTCOME_SCREEN", {m: (r["function"]["solved"], r["all"]["solved"], r["all"]["within_6s"])
                             for m, r in stats.items()}, preference, sft_candidate, flush=True)


def depth(a):
    identity, cfg, stats = measure(a)
    if identity not in {LOCKED, SCREEN} or set(stats) != set(DEPTH_MODES):
        raise ValueError("Need the four complete depth comparison arms")
    two, one, stock, loop = (stats[m]["all"] for m in DEPTH_MODES)
    gain = two["solved"] - one["solved"]
    gate = (gain >= (4 if identity == LOCKED else 2) and two["medium"] > one["medium"] and
            two["solved"] >= max(stock["solved"], loop["solved"]) and
            two["within_6s"] >= max(one["within_6s"], stock["within_6s"], loop["within_6s"]))
    write_json(a.out, dict(cohort=identity, by_arm=stats, depth_gate=gate, gain_over_tuned_one_pass=gain,
               paired_wins=sorted(set(two["solved_ids"]) - set(one["solved_ids"])),
               paired_losses=sorted(set(one["solved_ids"]) - set(two["solved_ids"])),
               checkpoint_settings=cfg["overlays"]))
    print("OUTCOME_DEPTH", {m: (r["all"]["solved"], r["all"]["medium"], r["all"]["within_6s"])
                            for m, r in stats.items()}, "passes", gate, flush=True)


def route(a):
    path = a.cohort / "cohort.json"
    if digest(path) != ROUTE_SCREEN or not route_cohort(json.loads(path.read_text())):
        raise ValueError("Use the independent routing screen")
    identity, cfg, stats = measure(a)
    if set(stats) != set(ROUTE_ARMS):
        raise ValueError("Need the three complete routing comparison arms")
    policy = dict(function="orpo", stdio="sft")
    selected = {interface: stats[arm][interface] for interface, arm in policy.items()}
    groups = selected.values()
    joined = {k: sum(g[k] for g in groups) for k in ("n", "solved", "medium", "within_6s", "closed")}
    for field in ("solved_ids", "timed_solved_ids"):
        joined[field] = sorted(i for g in groups for i in g[field])
    if joined["n"] != 12 or any(g["n"] != 6 for g in groups):
        raise ValueError("Need a balanced twelve-case routing screen")
    sft, orpo, t1 = (stats[arm]["all"] for arm in ROUTE_ARMS)
    gate = (joined["solved"] >= t1["solved"] + 2 and joined["medium"] > t1["medium"] and
            joined["solved"] > max(sft["solved"], orpo["solved"]) and joined["within_6s"] >= t1["within_6s"] and
            joined["within_6s"] > sft["within_6s"])
    stats["routed"] = dict(**selected, all=joined)
    write_json(a.out, dict(cohort=identity, by_arm=stats, policy=policy, route_gate=gate,
                           procedure="select_observed_output_by_interface", checkpoint_settings=cfg["overlays"]))
    print("OUTCOME_ROUTE", {m: (s["all"]["solved"], s["all"]["medium"], s["all"]["within_6s"])
                           for m, s in stats.items()}, "passes", gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for func, required in ((freeze, ("raw", "v6", "source", "mixed", "out")),
                           (generate, ("target", "adapter", "data", "cohort", "out")),
                           (summarize, ("cohort", "run", "out")), (depth, ("cohort", "run", "out")),
                           (route, ("cohort", "run", "out"))):
        p = sub.add_parser(func.__name__)
        for name in required:
            p.add_argument("--" + name, required=True, type=Path)
        if func is freeze:
            p.add_argument("--exclude", action="append", required=True, type=Path)
            p.add_argument("--prior-screen", type=Path)
            p.add_argument("--prior-route", type=Path)
            p.add_argument("--prior-expansion", type=Path)
        if func is generate:
            p.add_argument("--mode", action="append", required=True, choices=MODES + ("sft_t1",))
            for name in MODES[:3]:
                p.add_argument("--" + name, type=Path)
            for name in ("sft-t1", "matched-parent", "depth-approval"):
                p.add_argument("--" + name, type=Path)
        p.set_defaults(run_action=func)
    a = parser.parse_args()
    a.run_action(a)


if __name__ == "__main__":
    main()
