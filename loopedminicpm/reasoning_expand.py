"""Prepare and continue a reasoning checkpoint on a larger verified SFT mix."""

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

from .data import write_json
from .lcb import digest
from .reasoning_mix_data import BASELINE_DATA
from .reasoning_outcome_data import MIXED_CORPUS, mixed, order
from .reasoning_outcome_eval import EXPANSION_KEY, EXPANSION_SCREEN, LOCKED, measure

EXPAND = "loopedminicpm-verified-sft-continuation-v1"
R4_DATA = "e27c95b6a26e5e9cf835f3f263f0d8ad026a310f65e353a31102c8787f6f37d3"
R4_POOL = "a82b851ff57dd9353cf0b539c23cae001f64636e4812ef1fa430aa16e4a9f8dd"
R4_SFT = {1: "2d465e100a4b138eac6c6f9baced051e31e4442d1dbdcf3dbd30a57f99ddf6ac",
          2: "b928d5d098f611794ac3e48fc6a3137ea8f6054db237d7f149a1272158411368"}
EXPAND_DATA = "52071936803e703feb27a54130a50e3eab88e7c3b05f37c7c1ad741af46a9d72"
QUOTAS = {"easy": (24, 4), "medium": (64, 8), "early": (32, 4), "later": (16, 4)}
LR = 0.00007
EPOCHS = 2
EVAL_STEPS = EPOCHS * (sum(t for t, _ in QUOTAS.values()) + 16)


def load_json(path):
    return json.loads(path.read_text())


def build(a):
    from mlx_lm.utils import load_config, load_tokenizer

    from .model import BASE_REVISION
    from .reasoning import MAX_SEQ, encoding

    r1, r3, r4 = a.r1, a.r3, a.r4
    prior1, prior3 = r1 / "corpus/examples.json", r3 / "corpus/examples.json"
    prior4, pool = r4 / "pairs.json", r4 / "pool/manifest.json"
    if (digest(prior1), digest(prior3), digest(prior4), digest(pool)) != (BASELINE_DATA, MIXED_CORPUS, R4_DATA, R4_POOL):
        raise ValueError("The four prior selection inputs differ from the verified campaign")
    if (a.target / ".upstream-revision").read_text().strip() != BASE_REVISION:
        raise ValueError("Use the pinned MiniCPM tokenizer")
    corpus1, corpus3, corpus4 = load_json(prior1), mixed(prior3), load_json(prior4)
    excluded = {row["id"] for corpus in (corpus1, corpus3) for split in ("train", "validation") for row in corpus[split]}
    excluded.update(row["id"] for row in load_json(pool)["items"])
    sources = [
        (r1 / "shortlist.json", r1 / "reference.json", corpus1["shortlist_sha256"], corpus1["judge_sha256"],
         "stdio", "results", "group"),
        (r3 / "candidates.json", r3 / "judge.json", corpus3["function_candidates_sha256"],
         corpus3["function_judge_sha256"], "function", "verdicts", "difficulty"),
    ]
    tokenizer = load_tokenizer(a.target, eos_token_ids=load_config(a.target).get("eos_token_id"))
    rows = {group: [] for group in QUOTAS}
    for source, judge, source_sha, judge_sha, interface, verdict_key, group_key in sources:
        if digest(source) != source_sha or digest(judge) != judge_sha:
            raise ValueError("Train sources must match the verified reference receipts")
        verdicts = load_json(judge)
        candidates = load_json(source)["candidates"]
        if verdicts["input_sha256"] != source_sha or {r["id"] for r in candidates} != verdicts[verdict_key].keys():
            raise ValueError("Missing or wrong verification labels")
        for row in candidates:
            if row["id"] not in excluded and verdicts[verdict_key][row["id"]] == "passed":
                group = row[group_key]
                tokenized = encoding(tokenizer, dict(row, group=group))
                if tokenized:
                    rows[group].append(dict(tokenized, interface=interface))
    train, val = [], []
    for group, (t, v) in QUOTAS.items():
        sub = sorted(rows[group], key=lambda row: order("expansion", row["id"]))
        if len(sub) < t + v:
            raise ValueError(f"Usable verified {group} rows: {len(sub)}; need {t + v}")
        train.extend(sub[v:v + t])
        val.extend(sub[:v])
    replay = [dict(event["chosen"], interface="function") for event in corpus4["train"]]
    if len({row["id"] for row in train + val + replay}) != len(train) + len(val) + len(replay):
        raise ValueError("Expanded corpus crosses groups or splits")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    write_json(a.out, dict(recipe=EXPAND, source_receipts={kind: [source_sha, judge_sha]
               for _, _, source_sha, judge_sha, kind, _, _ in sources}, source_training_exclusions=len(excluded),
               base_revision=BASE_REVISION, max_seq=MAX_SEQ, parents={str(k): v for k, v in R4_SFT.items()},
               train=train, validation=val, replay=replay, eligible={k: len(g) for k, g in rows.items()}))
    print("EXPANSION_DATA", dict(Counter(r["group"] for r in train)), len(val), len(replay), digest(a.out), flush=True)


def train(a):
    if digest(a.data) != EXPAND_DATA:
        raise ValueError("Use the exact expanded corpus")
    parent = load_json(a.parent / "reasoning.json")
    if (parent["weights_sha256"], parent["objective"], parent["data_sha256"], parent["step"]) != (
        R4_SFT[a.passes], "sft", R4_DATA, 48
    ):
        raise ValueError("Use the verified R4 parent for the selected depth")
    if a.confirmation is not None:
        receipt = load_json(a.confirmation)
        if (receipt["cohort"], receipt["depth_gate"], receipt["checkpoint_settings"]["sft"]) != (LOCKED, True, parent):
            raise ValueError("Paid continuation requires the original passed T=2 confirmation")

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from .experiment import settings
    from .model import BASE_REVISION, pinned_base_weights
    from .reasoning import MAX_SEQ, SEED, applied, load, loss_parts, nll, restore, save

    start = time.perf_counter()
    data = load_json(a.data)
    cfg = (data["recipe"], data["base_revision"], data["max_seq"], data["parents"])
    if cfg != (EXPAND, BASE_REVISION, MAX_SEQ, {str(k): v for k, v in R4_SFT.items()}):
        raise ValueError("Mismatch with the expansion data contract")
    train_set, replay, val = (data[k] for k in ("train", "replay", "validation"))
    if len({r["id"] for r in train_set + replay + val}) != (len(train_set) + len(replay) + len(val)) or (
        Counter(r["group"] for r in train_set) != {g: t for g, (t, _) in QUOTAS.items()} or
        Counter(r["group"] for r in val) != {g: v for g, (_, v) in QUOTAS.items()} or len(replay) != 16
    ):
        raise ValueError("Unexpected split sizes or repeated rows")
    settings(SEED)
    pinned_base_weights(a.target)
    target, _ = load(a.target, a.adapter, a.passes)
    overlay, cfg = restore(target, a.adapter, a.parent, a.passes)
    if cfg != parent:
        raise ValueError("Parent checkpoint changed during loading")
    total = EPOCHS * (len(train_set) + len(replay))
    if a.steps is not None and not 1 <= a.steps <= total:
        raise ValueError("Requested step count exceeds the frozen two-epoch schedule")
    stop = a.steps or total
    a.out.mkdir(parents=True, exist_ok=False)
    with applied(target, overlay):
        baseline = nll(target, val)
    print("EXPANSION_START", a.passes, stop, baseline, flush=True)
    opt = optim.AdamW(learning_rate=LR, weight_decay=0.)

    def objective(_module, row):
        think, code = loss_parts(target, row)
        return .4 * think + .6 * code

    update = nn.value_and_grad(overlay, objective)
    meta = dict(recipe=EXPAND, data_sha256=digest(a.data), parent_sha256=R4_SFT[a.passes], seed=SEED, lr=LR)
    step, receipts = 0, {}
    with (a.out / "updates.jsonl").open("x", buffering=1) as log:
        for epoch in range(1, EPOCHS + 1):
            reshuffled = list(train_set)
            random.Random(SEED + epoch).shuffle(reshuffled)
            for i, item in enumerate(replay, 1):
                reshuffled.insert(i * (len(train_set) + len(replay)) // len(replay) - 1, item)
            for row in reshuffled:
                step += 1
                with applied(target, overlay):
                    loss, grads = update(overlay, row)
                    grads, norm = optim.clip_grad_norm(grads, 1.)
                    value, g = mx.stack([loss, norm]).tolist()
                    if not math.isfinite(value) or not math.isfinite(g) or g <= 0.:
                        raise ValueError(f"Bad update {step}: {value} / {g}")
                    opt.update(overlay, grads)
                    mx.eval(overlay.trainable_parameters(), opt.state)
                log.write(json.dumps(dict(id=row["id"], step=step, loss=value, grad_norm=g,
                                          seconds=time.perf_counter() - start)) + "\n")
                if step == 1 or step % 16 == 0:
                    print("EXPANSION_UPDATE", step, value, flush=True)
                if step in {1, 32, total // 2, stop}:
                    pending = a.out / f"pending-step-{step}"
                    save(target, overlay, a.adapter, pending, dict(**meta, step=step, epoch=epoch))
                    pending.rename(a.out / f"step-{step}")
                    if step != 1 or stop == 1:
                        with applied(target, overlay):
                            receipts[str(step)] = nll(target, val)
                if step == stop:
                    break
            if step == stop:
                break
    _, reloaded = restore(target, a.adapter, a.out / f"step-{stop}", a.passes)
    write_json(a.out / "run.json", dict(**meta, passes=a.passes, steps=stop, checkpoint_validation=receipts,
               initial_validation=baseline, weights_sha256=reloaded["weights_sha256"],
               seconds=time.perf_counter() - start, peak_gib=mx.get_peak_memory() / 2**30))


def evaluate(a):
    from .reasoning import SEED
    from .reasoning_eval import evaluate_arms

    if digest(a.cohort / "cohort.json") != EXPANSION_SCREEN:
        raise ValueError("Use the independent frozen R6 cohort")
    schedules = []
    for checkpoint in (a.t1, a.t2):
        rows = [json.loads(line) for line in (checkpoint.parent / "updates.jsonl").open()]
        if [r["step"] for r in rows] != list(range(1, EVAL_STEPS + 1)):
            raise ValueError("Both training update traces must be complete")
        schedules.append([r["id"] for r in rows])
    if schedules[0] != schedules[1]:
        raise ValueError("The two expanded models trained in a different sample order")
    print("EXPANSION_MATCHED_SCHEDULE", len(schedules[0]), len(set(schedules[0])), flush=True)
    arms = dict(parent_t2=(2, a.parent), expanded_t1=(1, a.t1), expanded_t2=(2, a.t2))

    def check(metadata):
        parent = metadata["parent_t2"]
        if (parent["weights_sha256"], parent["data_sha256"], parent["step"]) != (R4_SFT[2], R4_DATA, 48):
            raise ValueError("Use the exact R4 T=2 control")
        for name in ("expanded_t1", "expanded_t2"):
            cfg = metadata[name]
            depth = arms[name][0]
            if tuple(cfg[k] for k in ("recipe", "data_sha256", "parent_sha256", "step", "epoch", "seed", "lr")) != (
                EXPAND, EXPAND_DATA, R4_SFT[depth], EVAL_STEPS, EPOCHS, SEED, LR
            ):
                raise ValueError("Compare both depths at the same precommitted continuation step")

    evaluate_arms(a, arms, EXPANSION_KEY, check)


def summarize(a):
    identity, cfg, stats = measure(a, extra_cohort=EXPANSION_SCREEN)
    if identity != EXPANSION_SCREEN or set(stats) != {"expanded_t1", "expanded_t2", "parent_t2"}:
        raise ValueError("Need the complete frozen expansion screen")
    t1, t2, parent = (stats[m]["all"] for m in ("expanded_t1", "expanded_t2", "parent_t2"))
    depth_gate = (t2["solved"] >= t1["solved"] + 2 and t2["medium"] > t1["medium"] and t2["within_6s"] >= t1["within_6s"])
    continuation_gate = t2["solved"] >= parent["solved"] + 2 and t2["within_6s"] >= parent["within_6s"]
    write_json(a.out, dict(cohort=identity, by_arm=stats, step=EVAL_STEPS, depth_gate=depth_gate,
                           continuation_gate=continuation_gate, checkpoint_settings=cfg["overlays"]))
    print("EXPANSION_SCREEN", {m: (r["all"]["solved"], r["all"]["medium"], r["all"]["within_6s"])
                               for m, r in stats.items()}, depth_gate, continuation_gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, paths in ((build, ("target", "r1", "r3", "r4", "out")),
                          (train, ("target", "adapter", "parent", "data", "out")),
                          (evaluate, ("target", "adapter", "parent", "t1", "t2", "cohort", "out")),
                          (summarize, ("cohort", "run", "out"))):
        p = sub.add_parser(action.__name__)
        for name in paths:
            p.add_argument("--" + name, type=Path, required=True)
        if action is train:
            p.add_argument("--passes", type=int, choices=(1, 2), default=2)
            p.add_argument("--steps", type=int)
            p.add_argument("--confirmation", type=Path)
        p.set_defaults(handler=action)
    a = parser.parse_args()
    a.handler(a)


if __name__ == "__main__":
    main()
