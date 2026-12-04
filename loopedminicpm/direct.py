"""Direct coding continuation with a frozen MiniCPM readout and recurrent mixer."""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from .data import supervised_ids, write_json
from .experiment import nll, settings, sft_logits, teacher_topk, topk_kl
from .model import (BASE_REVISION, DIRECT_FILES, DIRECT_LAYERS, DIRECT_RANK, LOOP_FILES,
                    DirectOverlay, enabled, load_target, read_overlay, sha256)

FENCE = "```python\n"


def save(model, overlay, loop_dir, out, step):
    out.mkdir(parents=True, exist_ok=True)
    for name in LOOP_FILES:
        shutil.copyfile(loop_dir / name, out / name)
    params = dict(tree_flatten(overlay.trainable_parameters()))
    mx.save_safetensors(str(out / DIRECT_FILES[1]), params)
    write_json(out / DIRECT_FILES[0], dict(
        schema=1, base_revision=BASE_REVISION, passes=model.passes, rank=DIRECT_RANK, layers=list(DIRECT_LAYERS), step=step,
        loop_sha256={name: sha256(loop_dir / name) for name in LOOP_FILES},
        weights_sha256=sha256(out / DIRECT_FILES[1]),
    ))
    reread = dict(tree_flatten(read_overlay(model, out, loop_dir, model.passes).trainable_parameters()))
    if not all(mx.array_equal(params[k], reread[k]).item() for k in params):
        raise RuntimeError("Reload changed the trained Direct weights")


def train(a):
    code = json.loads(a.data.read_text())
    banks = json.loads(a.banks.read_text())
    settings(a.seed)
    model, tokenizer = load_target(a.target, a.adapter, passes=a.passes)
    model.mixer.freeze()
    overlay = DirectOverlay(model)

    def prepared(rows):
        out = []
        for row in rows:
            ids, boundary = supervised_ids(tokenizer, row)
            if len(ids) <= a.max_seq:
                out.append((row, ids, boundary))
        return out

    rng = random.Random(a.seed)
    groups = [prepared([r for r in code["train"] if r["interface"] == k]) for k in ("function", "stdio")]
    for group in groups:
        rng.shuffle(group)
    if min(map(len, groups)) < math.ceil((a.steps - a.steps // 4) / 2):
        raise ValueError(f"Too few complete training sequences: {list(map(len, groups))}")
    sft_rows = (item for pair in zip(*groups) for item in pair)
    math_rows = prepared([r for r in banks["train"] if r["dataset"] == "gsm8k"])
    rng.shuffle(math_rows)
    math_source = iter(math_rows)
    val = prepared(code["validation"])
    if (len({r[0]["id"] for r in val}) != len(val) or len(val) < 12
            or {r[0]["interface"] for r in val} != {"function", "stdio"}):
        raise ValueError("Need twelve or more unique validation contexts covering both code interfaces")

    # Zero initialization must preserve actual logits, including the quantized base projection.
    _, ids, boundary = val[0]
    prompt = mx.array([ids[:boundary]])
    plain = model(prompt)[0, -1]
    mx.eval(plain)
    with enabled(model, overlay):
        if not mx.array_equal(plain, model(prompt)[0, -1]).item():
            raise RuntimeError("Direct initialization changed logits")
    params = dict(tree_flatten(overlay.trainable_parameters()))
    expected = {f"projections.{i}.{p}.weight" for i in range(len(DIRECT_LAYERS)) for p in ("up", "down")}
    if params.keys() != expected or len(math_rows) < a.steps // 4:
        raise ValueError("Unexpected trainable tensors or retention shortage")
    baseline = nll(model, val, a.passes)["nll"]
    optimizer = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)

    def objective(module, ids, boundary, labels, teacher):
        logits = sft_logits(model, ids, boundary)
        if teacher is not None:
            return 2.0 * topk_kl(logits, *teacher) + 0.15 * nn.losses.cross_entropy(logits, labels, reduction="mean")
        losses = nn.losses.cross_entropy(logits, labels, reduction="none")
        weights = mx.where(mx.arange(losses.size) < 8, 2.0, 1.0)
        return (losses * weights).sum() / weights.sum()

    value_and_grad = nn.value_and_grad(overlay, objective)
    records, checkpoints = [], {}
    started = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "updates.jsonl").open("x", buffering=1) as log:
        for step in range(1, a.steps + 1):
            retain = step % 4 == 0
            row, ids, boundary = next(math_source if retain else sft_rows)
            labels, ref = mx.array(ids[boundary:]), None
            if retain:
                ref = teacher_topk(sft_logits(model, ids, boundary), k=64)
                mx.eval(ref)
            with enabled(model, overlay):
                loss, grads = value_and_grad(overlay, ids, boundary, labels, ref)
                grads, norm = optim.clip_grad_norm(grads, 1.0)
                value, grad_norm = loss.item(), norm.item()
                if not math.isfinite(value) or not math.isfinite(grad_norm) or grad_norm <= 0:
                    raise RuntimeError(f"Invalid Direct update at {step}: {value}, {grad_norm}")
                optimizer.update(overlay, grads)
                mx.eval(overlay.trainable_parameters(), optimizer.state)
            item = dict(step=step, id=row["id"], retention=retain, total_tokens=len(ids), target_tokens=labels.size,
                        loss=value, grad_norm=grad_norm, wall=time.perf_counter() - started)
            records.append(item)
            log.write(json.dumps(item) + "\n")
            if step == 1 or step % 24 == 0:
                print("DIRECT_TRAIN", a.passes, step, round(value, 4), round(item["wall"], 2), flush=True)
            if step in {a.steps // 2, a.steps}:
                dest = a.out / f"step-{step}"
                save(model, overlay, a.adapter, dest, step)
                with enabled(model, overlay):
                    checkpoints[str(step)] = nll(model, val, a.passes)["nll"]
                print("DIRECT_CHECKPOINT", a.passes, step, round(checkpoints[str(step)], 4), flush=True)
    write_json(a.out / "run.json", dict(
        passes=a.passes, steps=a.steps, lr=a.lr, seed=a.seed, max_seq=a.max_seq, params=sum(t.size for t in params.values()),
        update_counts=dict(code=sum(not row["retention"] for row in records), retention=a.steps // 4),
        seconds=time.perf_counter() - started, baseline_nll=baseline, checkpoint_nll=checkpoints, validation=len(val),
        data_sha256=sha256(a.data), banks_sha256=sha256(a.banks), peak_gib=mx.get_peak_memory() / 2**30,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "adapter", "data", "banks", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--max-seq", type=int, default=640)
    parser.add_argument("--seed", type=int, default=1429)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--passes", type=int, choices=(1, 2), required=True)
    a = parser.parse_args()
    if a.steps < 8 or a.max_seq < 16 or not math.isfinite(a.lr) or a.lr <= 0:
        parser.error("Use at least eight steps and positive sequence and optimizer limits")
    if any((a.adapter / name).exists() for name in DIRECT_FILES):
        parser.error("Use the original loop checkpoint as the Direct initialization")
    train(a)


if __name__ == "__main__":
    main()
