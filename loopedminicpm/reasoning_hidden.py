"""Compare hidden guidance with both R4 depths and the existing logit rule."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .data import write_json
from .lcb import digest
from .reasoning_expand import R4_DATA, R4_SFT
from .reasoning_outcome_eval import HIDDEN_KEY, measure

SCREEN = "34769b28754e5a6bc486f2b783815150393adfcab02602c43dbf2e9068c9f686"
DEPTHS = dict(sft_t1=1, sft_t2=2, logit_t2=2, hidden_t2=2)
DECODING = dict(logit_t2=dict(strength=.3), hidden_t2=dict(hidden_strength=.3))


def validate_metadata(checkpoints):
    if set(checkpoints) != DEPTHS.keys():
        raise ValueError("Use all four specified R4 arms")
    for name, depth in DEPTHS.items():
        cfg = checkpoints[name]
        if tuple(cfg[k] for k in ("weights_sha256", "data_sha256", "passes", "step", "objective")) != (
            R4_SFT[depth], R4_DATA, depth, 48, "sft"
        ):
            raise ValueError("Use the same exact R4 SFT checkpoints for all guidance arms")
    if any(checkpoints[name] != checkpoints["sft_t2"] for name in DECODING):
        raise ValueError("Only decoding may differ across the T=2 arms")


def evaluate(a):
    if digest(a.cohort / "cohort.json") != SCREEN:
        raise ValueError("Use the untouched R7 guidance screen")
    from .reasoning_eval import evaluate_arms

    arms = {name: (depth, a.t1 if depth == 1 else a.t2) for name, depth in DEPTHS.items()}
    evaluate_arms(a, arms, HIDDEN_KEY, validate_metadata, decoding=DECODING)


def summarize(a):
    identity, cfg, stats = measure(a, extra_cohort=SCREEN)
    if identity != SCREEN or set(stats) != DEPTHS.keys() or cfg.get("decoding") != DECODING:
        raise ValueError("Use the fixed R7 guidance methods and complete screen")
    validate_metadata(cfg["overlays"])
    t1, t2, hidden = (stats[m]["all"] for m in ("sft_t1", "sft_t2", "hidden_t2"))
    gate = (hidden["solved"] >= max(t1["solved"], t2["solved"]) + 2 and hidden["medium"] > t2["medium"] and
            hidden["within_6s"] >= max(t1["within_6s"], t2["within_6s"]))
    rows = [json.loads(line) for line in (a.run / "generations.jsonl").open()]
    reference = {r["id"]: r["tokens"] for r in rows if r["mode"] == "sft_t2"}
    path_changes = Counter(r["mode"] for r in rows if r["tokens"] != reference[r["id"]])
    durations = {m: sum(r["seconds"] for r in rows if r["mode"] == m) for m in DEPTHS}
    totals = {m: sum(len(r["tokens"]) for r in rows if r["mode"] == m) for m in DEPTHS}
    write_json(a.out, dict(cohort=identity, by_arm=stats, decoding=DECODING, guidance_gate=gate,
                           paths_different_from_t2={m: path_changes[m] for m in DEPTHS},
                           generation_seconds=durations, generated_tokens=totals, checkpoint_settings=cfg["overlays"]))
    print("HIDDEN_GUIDANCE_SCREEN", {m: (s["all"]["solved"], s["all"]["medium"], s["all"]["within_6s"])
                                     for m, s in stats.items()}, "passes", gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for func, options in ((evaluate, ("target", "adapter", "t1", "t2", "cohort", "out")),
                          (summarize, ("cohort", "run", "out"))):
        p = sub.add_parser(func.__name__)
        for option in options:
            p.add_argument("--" + option, type=Path, required=True)
        p.set_defaults(handler=func)
    a = parser.parse_args()
    a.handler(a)


if __name__ == "__main__":
    main()
