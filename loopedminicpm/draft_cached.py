"""Continue DSpark using exact cached v2 response tokens and teacher features."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.dspark import load_draft

from .data import write_json
from .draft import TAPS, FeatureProjector, direct_binding, draft_logits
from .draft_projector import projector_binding, reconstruct, save_projector
from .experiment import settings, topk_kl
from .model import BASE_REVISION, load_target, pinned_base_weights, sha256


def verified_capture(root, adapter, target_dir):
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest["kind"], manifest["schema_version"], manifest["profile"], manifest["ledger"]) != (
        "loopedminicpm_draft_v2_capture", 1, "teacher-profile.json", "teacher-results.jsonl",
    ):
        raise ValueError("Use the exact-token MiniCPM draft capture")
    profile_path, ledger_path = root / manifest["profile"], root / manifest["ledger"]
    if sha256(profile_path) != manifest["profile_sha256"] or sha256(ledger_path) != manifest["ledger_sha256"]:
        raise ValueError("Capture provenance checksum mismatch")
    profile = json.loads(profile_path.read_text())
    loop_parts = {name: sha256(adapter / name) for name in ("loop_config.json", "adapter.safetensors")}
    binding = profile["target_binding"]
    if (binding["base_revision"] != BASE_REVISION or binding["base_config_sha256"] != sha256(target_dir / "config.json")
            or binding.get("base_weights_sha256") != pinned_base_weights(target_dir)
            or binding["adapter_files"] != loop_parts | (direct_binding(adapter) or {})
            or profile["capture"]["taps"] != TAPS or profile["decode_settings"]["depth"] != 2):
        raise ValueError("Capture is for another target")
    for name, expected in profile["tokenizer_files"].items():
        if sha256(target_dir / name) != expected:
            raise ValueError("Capture is for another tokenizer")
    eos = set(profile["decode_settings"]["eos_token_ids"])
    keep_prefixes = profile["capture"].get("keep_prefixes", False)
    limit = profile["decode_settings"]["max_new"]
    done = {}
    with ledger_path.open() as ledger:
        for line in ledger:
            row = json.loads(line)
            ids = row.get("output_ids", [])
            if row["finish_reason"] == "stop":
                if not ids or ids[-1] not in eos or any(tok in eos for tok in ids[:-1]) or len(ids) > limit:
                    raise ValueError("Completed capture must contain exactly one terminating EOS")
            elif keep_prefixes and row["finish_reason"] == "length":
                if len(ids) != limit or any(tok in eos for tok in ids):
                    raise ValueError("Capped capture must contain the whole sampled prefix without EOS")
            else:
                continue
            if row["id"] in done:
                raise ValueError("Repeated exact teacher output")
            done[row["id"]] = row
    if done.keys() != manifest["captures"].keys():
        raise ValueError("Feature shards and completed events differ")
    return manifest, profile, done


def train_events(root, manifest, ledger, profile):
    groups = {}
    events = {"train": [], "validation": []}
    for key, info in manifest["captures"].items():
        row, split = ledger[key], info["split"]
        if (groups.setdefault(info["group_id"], split) != split or info["split"] != row["split"]
                or info["group_id"] != row["group_id"] or info["request_sha256"] != row["request_sha256"]
                or row["profile_sha256"] != manifest["profile_sha256"]):
            raise ValueError("Capture group or profile differs from the exact-token ledger")
        if split not in events:
            continue
        expected_path = f"features/{hashlib.sha256(key.encode()).hexdigest()}.safetensors"
        if info["feature_path"] != expected_path:
            raise ValueError("Unexpected feature path")
        path = root / expected_path
        if sha256(path) != info["feature_sha256"]:
            raise ValueError(f"Feature shard checksum mismatch: {key}")
        block = mx.load(str(path))
        prefix, output = row["prefix_ids"], row["output_ids"]
        p, n = len(prefix), len(output)
        k = profile["capture"]["top_k"]
        if (block["prefix_ids"].tolist() != prefix or block["output_ids"].tolist() != output
                or info["prefix_tokens"] != p or info["output_tokens"] != n
                or block["features"].shape != (1, p + n - 1, profile["capture"]["feature_width"])
                or block["top_ids"].shape != (n, k) or block["top_logp"].shape != (n, k)):
            raise ValueError(f"Features do not match exact teacher token spans: {key}")
        if n >= 2:
            events[split].append((key, p, n, block))
    if min(map(len, events.values())) < 4:
        raise ValueError("Need at least four usable, independent events in each train and validation split")
    return events


def anchor(event, pos, width):
    _, p, n, block = event
    width = min(width, n - pos - 1)
    if pos < 0 or width < 1:
        raise ValueError("The selected anchor must precede a teacher token")
    output = block["output_ids"]
    rows = slice(pos + 1, pos + width + 1)
    return (block["features"][:, :p + pos], output[pos:pos + width], output[rows],
            block["top_ids"][rows], block["top_logp"][rows])


def measure(target, draft, projector, events, width):
    good, tries, accepted = 0, 0, 0
    for event in events:
        for pos in sorted({0, (event[2] - 2) // 2}):
            f, prev, y, _, _ = anchor(event, pos, width)
            pred = mx.argmax(draft_logits(target, draft, projector, f, prev), axis=-1)
            correct = (pred == y).tolist()
            good += sum(correct)
            tries += len(correct)
            accepted += next((i for i, ok in enumerate(correct) if not ok), len(correct))
    return dict(correct=good, targets=tries, accepted_prefix=accepted)


def run(a):
    settings(a.seed)
    binding = projector_binding(a.official, a.adapter)
    manifest, profile, ledger = verified_capture(a.capture, a.adapter, a.target)
    capture_sha = sha256(a.capture / "manifest.json")
    events = train_events(a.capture, manifest, ledger, profile)
    target, _ = load_target(a.target, a.adapter)
    draft = load_draft(a.official, target.base).freeze().eval()
    if draft.args.target_layer_ids != TAPS or a.width > draft.args.block_size:
        raise ValueError("Unexpected draft tap or proposal layout")
    projector = FeatureProjector(draft.fc.weight)
    optimizer = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)

    def objective(module, features, previous, outcomes, top_ids, top_logp):
        logits = draft_logits(target, draft, module, features, previous)
        return 0.25 * nn.losses.cross_entropy(logits, outcomes, reduction="mean") + topk_kl(logits, top_ids, top_logp)

    loss_and_grad = nn.value_and_grad(projector, objective)
    baseline = measure(target, draft, projector, events["validation"], a.width)
    snapshots = sorted({min(a.steps, 64), min(a.steps, 256), min(a.steps, 1024), a.steps})
    chooser = random.Random(a.seed)
    order = events["train"][:]
    best_key, best_step = None, 0
    checkpoint_metrics = {}
    a.out.mkdir(parents=True, exist_ok=False)
    checkpoint = a.out / "projector.safetensors"
    first = time.perf_counter()
    with (a.out / "updates.jsonl").open("x", buffering=1) as log:
        for step in range(1, a.steps + 1):
            i = (step - 1) % len(order)
            if i == 0:
                chooser.shuffle(order)
            event = order[i]
            pos = 0 if step % 4 == 0 else chooser.randrange(event[2] - 1)
            args = anchor(event, pos, a.width)
            loss, grads = loss_and_grad(projector, *args)
            grads, norm = optim.clip_grad_norm(grads, 1.0)
            value, grad_norm = loss.item(), norm.item()
            if not math.isfinite(value) or not math.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError(f"Invalid cached draft update at step {step}: {value}, {grad_norm}")
            optimizer.update(projector, grads)
            mx.eval(projector.parameters(), optimizer.state)
            log.write(json.dumps(dict(step=step, event=event[0], anchor=pos, targets=args[1].size, loss=value,
                                     grad_norm=grad_norm, seconds=time.perf_counter() - first)) + "\n")
            if step in snapshots:
                m = measure(target, draft, projector, events["validation"], a.width)
                print("CACHED_DRAFT", step, m, round(time.perf_counter() - first, 2), flush=True)
                checkpoint_metrics[step] = m
                key = (m["accepted_prefix"], m["correct"])
                if best_key is None or key > best_key:
                    best_key, best_step = key, step
                    save_projector(checkpoint, projector.weight.astype(projector.weight_dtype), binding,
                                   step=step, capture_sha256=capture_sha)
    step_seconds = time.perf_counter() - first
    exported = None if a.projector_only else reconstruct(checkpoint, a.official, a.adapter, a.out / "draft", binding)
    write_json(a.out / "run.json", dict(
        steps=a.steps, best_step=best_step, validation_baseline=baseline, validation=checkpoint_metrics,
        train_events=len(events["train"]), validation_events=len(events["validation"]), step_seconds=step_seconds,
        lr=a.lr, seed=a.seed, width=a.width, peak_gib=mx.get_peak_memory() / 2**30, export=exported,
        capture_sha256=capture_sha, projector_sha256=sha256(checkpoint),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("target", "adapter", "capture", "official", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1429)
    parser.add_argument("--width", type=int, default=7)
    parser.add_argument("--lr", type=float, default=0.00001)
    parser.add_argument("--projector-only", action="store_true", help="Save the projector for off-host reconstruction")
    a = parser.parse_args()
    if min(a.steps, a.width) < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        parser.error("Use valid optimizer and block limits")
    run(a)


if __name__ == "__main__":
    main()
