"""Compare positive-only and code preference updates from a fixed R3 parent."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from .data import write_json
from .experiment import settings, sft_logits
from .lcb import digest
from .model import BASE_REVISION, pinned_base_weights
from .reasoning import LR as PARENT_LR, MAX_SEQ, SEED, applied, load, restore, save
from .reasoning_outcome_data import KEY, MIXED_CORPUS, PARENT

LR = 1e-4
ORPO_WEIGHT = .15
EPOCHS = 2
ARMS = ("sft", "orpo")


def odds(logp):
    # log(p / (1-p)), using an accurate denominator for p near one.
    lp = mx.minimum(logp, -1e-6)
    return lp - mx.log(-mx.expm1(lp))


def mean_nll(target, ids, start):
    return nn.losses.cross_entropy(sft_logits(target, ids, start), mx.array(ids[start:]), reduction="none")


def measure_pair(target, event):
    row = event["chosen"]
    start, r = row["boundary"], row["reasoning_tokens"]
    positives = mean_nll(target, row["ids"], start)
    think, positive = positives[:r].mean(), positives[r:].mean()
    reject = mean_nll(target, event["rejected"], start + r).mean() if "rejected" in event else None
    return think, positive, reject


def metrics(target, events):
    vals = []
    for event in events:
        think, positive, reject = measure_pair(target, event)
        gap = odds(-positive) - odds(-reject)
        vals.append(mx.stack([think, positive, reject, gap]).tolist())
    means = [sum(column) / len(vals) for column in zip(*vals, strict=True)]
    return dict(zip(("think_nll", "chosen_code_nll", "rejected_code_nll", "mean_log_odds_gap"), means,
                    strict=True), prefer_chosen=sum(gap > 0 for *_, gap in vals), n=len(vals))


def read_corpus(path):
    data = json.loads(path.read_text())
    if tuple(data[k] for k in ("key", "mixed", "parent", "base_revision", "max_seq")) != (
        KEY, MIXED_CORPUS, PARENT, BASE_REVISION, MAX_SEQ
    ):
        raise ValueError("Code outcome corpus identity mismatch")
    train, val, replay = (data[k] for k in ("train", "validation", "replay"))
    all_rows = [e["chosen"] for e in train + val] + replay
    if len(train) < 12 or len(val) < 4 or len(replay) != len(train) // 2:
        raise ValueError(f"Need 12/4 train/validation pairs and floor(train/2) replay rows; got {len(train)}/{len(val)}")
    if len({r["id"] for r in all_rows}) != len(all_rows) or any(r["interface"] != "stdio" for r in replay):
        raise ValueError("Invalid replay or split overlap")
    for event in train + val + [{"chosen": r} for r in replay]:
        row = event["chosen"]
        chosen = row["ids"]
        boundary = row["boundary"]
        code_start = boundary + row["reasoning_tokens"]
        if not 0 < boundary < code_start < len(chosen) <= MAX_SEQ:
            raise ValueError("Malformed chosen sequence")
        if "rejected" in event:
            rejected = event["rejected"]
            if (event["verdict"] != "mismatch" or not 8 <= event["cases"] <= 16 or
                    not code_start < len(rejected) <= MAX_SEQ or chosen[:code_start] != rejected[:code_start] or
                    chosen[code_start:] == rejected[code_start:]):
                raise ValueError("Malformed verified preference pair")
    return train, val, replay


def train(a):
    started = time.perf_counter()
    train_pairs, val, replay = read_corpus(a.data)
    settings(SEED)
    pinned_base_weights(a.target)
    target, _ = load(a.target, a.adapter, a.passes)
    overlay, cfg = restore(target, a.adapter, a.parent, a.passes)
    site = "exit" if a.passes == 2 else "attention"
    if (cfg["data_sha256"], cfg.get("site", "attention"), cfg["step"], cfg["seed"], cfg["lr"]) != (
        MIXED_CORPUS, site, 80, SEED, PARENT_LR
    ) or (a.passes == 2 and cfg["weights_sha256"] != PARENT) or (a.passes == 1 and a.arm != "sft"):
        raise ValueError("Use the matched R3 parent and approved objective for the selected depth")
    params = dict(tree_flatten(overlay.trainable_parameters()))
    names = ({"down.weight", "up.weight"} if a.passes == 2 else
             {f"projections.{i}.{part}.weight" for i in range(target.spec.width) for part in ("down", "up")})
    if params.keys() != names or sum(v.size for v in params.values()) != 393216:
        raise ValueError("Both arms must train only the declared 393,216 projection parameters")
    a.out.mkdir(parents=True, exist_ok=False)
    sample = val[0]["chosen"]
    preview = mx.array([sample["ids"][:sample["boundary"]]])
    with applied(target, overlay):
        baseline = metrics(target, val)
        preview_parent = target(preview)[0, -1]
        mx.eval(preview_parent)
    print("OUTCOME_BASELINE", a.arm, baseline, flush=True)
    opt = optim.AdamW(learning_rate=LR, weight_decay=0.)
    scoring = ORPO_WEIGHT if a.arm == "orpo" else 0.

    def objective(_module, event):
        include_rejected = scoring > 0. and "rejected" in event
        think, pos, neg = measure_pair(target, event if include_rejected else {"chosen": event["chosen"]})
        ce = .4 * think + .6 * pos
        return ce + scoring * nn.softplus(odds(-neg) - odds(-pos)) if include_rejected else ce

    vg = nn.value_and_grad(overlay, objective)
    id_data = digest(a.data)
    meta = dict(recipe=KEY, parent_sha256=cfg["weights_sha256"], data_sha256=id_data, lr=LR, seed=SEED,
                objective=a.arm, preference_weight=scoring)
    step = 0
    epoch_metrics = {}
    train_tokens = 0
    training_started = time.perf_counter()
    with (a.out / "updates.jsonl").open("x", buffering=1) as f:
        for epoch in range(1, EPOCHS + 1):
            pairs = list(train_pairs)
            random.Random(SEED + epoch).shuffle(pairs)
            schedule = []
            for i, pair in enumerate(pairs):
                schedule.append(pair)
                if i % 2:
                    schedule.append({"chosen": replay[i // 2]})
            for event in schedule:
                step += 1
                with applied(target, overlay):
                    loss, grads = vg(overlay, event)
                    grads, norm = optim.clip_grad_norm(grads, 1.)
                    value, gradient = mx.stack([loss, norm]).tolist()
                    if not math.isfinite(value) or not math.isfinite(gradient) or gradient <= 0.:
                        raise ValueError(f"Invalid update {step}: {value}, {gradient}")
                    opt.update(overlay, grads)
                    mx.eval(overlay.trainable_parameters(), opt.state)
                tokens = len(event["chosen"]["ids"]) + (len(event.get("rejected", [])) if scoring else 0)
                train_tokens += tokens
                f.write(json.dumps(dict(id=event["chosen"]["id"], step=step, epoch=epoch, tokens=tokens,
                                        loss=value, grad_norm=gradient)) + "\n")
                if step == 1 or step % 12 == 0:
                    print("OUTCOME_UPDATE", a.arm, step, round(value, 5), flush=True)
            save(target, overlay, a.adapter, a.out / f"step-{step}", dict(**meta, step=step, epoch=epoch))
            with applied(target, overlay):
                epoch_metrics[str(epoch)] = metrics(target, val)
            print("OUTCOME_CHECKPOINT", a.arm, step, epoch_metrics[str(epoch)], flush=True)
    restored, final_cfg = restore(target, a.adapter, a.out / f"step-{step}", a.passes)
    with applied(target, overlay):
        live = target(preview)[0, -1]
        mx.eval(live)
    with applied(target, restored):
        reloaded = target(preview)[0, -1]
        equal = mx.array_equal(live, reloaded).item()
        moved = not mx.array_equal(preview_parent, reloaded).item()
    if not equal or not moved:
        raise ValueError("Final checkpoint did not reproduce the trained logits")
    write_json(a.out / "run.json", dict(**meta, passes=a.passes, steps=step, epochs=EPOCHS, parent_nll=baseline,
               checkpoints=epoch_metrics, checkpoint_weights_sha256=final_cfg["weights_sha256"],
               train_pairs=len(train_pairs), validation_pairs=len(val), replay=len(replay),
               params=sum(v.size for v in params.values()), forward_tokens=train_tokens, reload_exact=equal,
               moved_from_parent=moved, training_and_checkpoint_seconds=time.perf_counter() - training_started,
               seconds=time.perf_counter() - started, peak_gib=mx.get_peak_memory() / 2**30,
               mlx=mx.__version__, device=mx.device_info()["device_name"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "adapter", "parent", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--passes", type=int, choices=(1, 2), default=2)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
