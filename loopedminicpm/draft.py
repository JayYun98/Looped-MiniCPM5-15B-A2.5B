"""Continue the official DSpark feature projector against the trained loop."""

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
from mlx_lm.dspark import load_draft
from mlx_lm.models.cache import KVCache

from .data import prompt_ids, supervised_ids, write_json
from .decode import decode, prefill
from .experiment import settings, teacher_topk, topk_kl
from .model import DRAFT_ID, DRAFT_REVISION, load_target, sha256

TAPS = [1, 7, 13, 19, 25]


def direct_binding(adapter_dir):
    files = ("direct_config.json", "direct.safetensors")
    present = [(adapter_dir / name).is_file() for name in files]
    if not any(present):
        return None
    if not all(present):
        raise ValueError("Incomplete Direct target checkpoint")
    return {name: sha256(adapter_dir / name) for name in files}


def read_origin(path):
    if (path / ".upstream-revision").read_text().strip() != DRAFT_REVISION:
        raise ValueError("Use the pinned official DSpark checkpoint from fetch")


class FeatureProjector(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.weight = initial.astype(mx.float32)
        self.weight_dtype = initial.dtype

    def __call__(self, features):
        return features @ self.weight.astype(self.weight_dtype).T


def draft_logits(target, draft, projector, features, previous):
    args = draft.args
    offset = features.shape[1]
    context = draft.hidden_norm(projector(features))
    start = int(not args.sample_from_anchor)
    block = mx.concatenate([previous[:1], mx.full((args.block_size + start - 1,), args.mask_token_id, dtype=previous.dtype)])
    hidden = target.model.embed_tokens(block[None, :])
    for layer in draft.layers:
        entry = KVCache()
        entry.keys, entry.values = layer.self_attn.project_kv(context, 0)
        entry.offset = offset
        hidden = layer(hidden, None, entry)
    logits = target.project_logits(draft.norm(hidden[0, start : start + previous.size]))
    return (logits + draft.markov_head(previous)).astype(mx.float32)


def rollout(target, prefix, eos, width):
    """Capture committed context and the teacher's sequential greedy continuation."""
    cache = target.make_cache()
    logits, features = prefill(target, mx.array(prefix), cache, TAPS)
    anchor = mx.argmax(logits).item()
    previous, outcomes, rows = [], [], []
    for _ in range(width):
        if anchor in eos:
            break
        previous.append(anchor)
        logits = target(mx.array([[anchor]]), cache=cache)[0, -1]
        anchor = mx.argmax(logits).item()
        outcomes.append(anchor)
        rows.append(logits)
    if not previous:
        return None
    previous, outcomes = mx.array(previous), mx.array(outcomes)
    top_ids, top_logp = teacher_topk(mx.stack(rows), k=64)
    mx.eval(features, previous, outcomes, top_ids, top_logp)
    return features, previous, outcomes, top_ids, top_logp


def compare_tokens(reference, observed):
    for i, (left, right) in enumerate(zip(reference, observed)):
        if left != right:
            return dict(index=i, target=left, spec=right)
    if len(reference) != len(observed):
        return dict(index=min(len(reference), len(observed)), target_length=len(reference), spec_length=len(observed))
    return None


def export(draft_dir, trained_dir, adapter_dir, weight):
    trained_dir.mkdir(parents=True, exist_ok=True)
    weights, metadata = mx.load(str(draft_dir / "model.safetensors"), return_metadata=True)
    old = weights["fc.weight"]
    weights["fc.weight"] = weight.astype(old.dtype)
    if mx.array_equal(old, weights["fc.weight"]).item():
        raise ValueError("Continuation did not survive checkpoint dtype conversion")
    mx.save_safetensors(str(trained_dir / "model.safetensors"), weights, metadata)
    shutil.copyfile(draft_dir / "config.json", trained_dir / "config.json")
    reread = mx.load(str(trained_dir / "model.safetensors"))
    if reread.keys() != weights.keys() or any(not mx.array_equal(tensor, reread[key]).item() for key, tensor in weights.items()):
        raise ValueError("Exported DSpark tensors differ from the intended weights")
    contract = dict(schema_version=1, source_model=DRAFT_ID, source_revision=DRAFT_REVISION,
                    taps=TAPS, updated_tensors=["fc.weight"], target_passes=2,
                    target_config_sha256=sha256(adapter_dir / "loop_config.json"),
                    target_adapter_sha256=sha256(adapter_dir / "adapter.safetensors"),
                    weights_sha256=sha256(trained_dir / "model.safetensors"),
                    config_sha256=sha256(trained_dir / "config.json"))
    if (binding := direct_binding(Path(adapter_dir))) is not None:
        contract["target_direct_files_sha256"] = binding
    write_json(trained_dir / "target_contract.json", contract)
    return dict(contract=contract, tensor_count=len(reread), frozen_tensors=len(reread) - 1,
                weight_dtype=str(old.dtype), changed_weights=int(mx.sum(old != reread["fc.weight"]).item()),
                max_weight_delta=mx.max(mx.abs(old.astype(mx.float32) - reread["fc.weight"].astype(mx.float32))).item())


def load_continued(path, target, adapter_dir):
    path, adapter_dir = Path(path), Path(adapter_dir)
    contract = json.loads((path / "target_contract.json").read_text())
    if (contract["schema_version"], contract["target_passes"], contract["taps"], contract["source_revision"]) != (1, target.passes, TAPS, DRAFT_REVISION):
        raise ValueError("Incompatible draft, target depth or feature taps")
    if contract.get("target_direct_files_sha256") != direct_binding(adapter_dir):
        raise ValueError("Draft contract does not match the target's Direct overlay")
    for name, file in (
        ("target_config_sha256", adapter_dir / "loop_config.json"),
        ("target_adapter_sha256", adapter_dir / "adapter.safetensors"),
        ("weights_sha256", path / "model.safetensors"),
        ("config_sha256", path / "config.json"),
    ):
        if sha256(file) != contract[name]:
            raise ValueError(f"Draft contract does not match {file.name}")
    draft = load_draft(path, target.base)
    if draft.args.target_layer_ids != TAPS:
        raise ValueError("Wrong DSpark feature taps")
    return draft


def train(target, tokenizer, draft, banks, a):
    eos = set(tokenizer.eos_token_ids)
    data = list(banks["calibration"])
    rng = random.Random(a.seed)
    rng.shuffle(data)
    projector = FeatureProjector(draft.fc.weight)
    optimizer = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)

    def objective(module, features, previous, outcomes, top_ids, top_logp):
        logits = draft_logits(target, draft, module, features, previous)
        return 0.25 * nn.losses.cross_entropy(logits, outcomes, reduction="mean") + topk_kl(logits, top_ids, top_logp)

    loss_and_grad = nn.value_and_grad(projector, objective)
    records = []
    started = time.perf_counter()
    for row in data:
        ids, boundary = supervised_ids(tokenizer, row)
        max_offset = min(64, len(ids) - boundary - 1)
        position = boundary + (rng.randint(1, max_offset) if len(records) % 2 and max_offset >= 1 else 0)
        if position > a.max_prefix:
            continue
        example = rollout(target, ids[:position], eos, a.width)
        if example is None:
            continue
        loss, grads = loss_and_grad(projector, *example)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        value, grad_norm = loss.item(), norm.item()
        if not math.isfinite(value) or not math.isfinite(grad_norm) or grad_norm <= 0:
            raise RuntimeError(f"Invalid projector update: {value}, {grad_norm}")
        optimizer.update(projector, grads)
        mx.eval(projector.parameters(), optimizer.state)
        step = len(records) + 1
        records.append(dict(step=step, id=row["id"], prefix=position, anchor_targets=example[1].size,
                            loss=value, gradient_norm=grad_norm))
        if step in (1, a.steps) or step % 8 == 0:
            print("DRAFT_TRAIN", step, round(value, 5), "elapsed", round(time.perf_counter() - started, 2), flush=True)
        if step == a.steps:
            break
    if len(records) != a.steps:
        raise ValueError(f"Only {len(records)} eligible calibration examples")
    return projector.weight, dict(records=records, train_seconds=time.perf_counter() - started,
                                  train_peak_gib=mx.get_peak_memory() / 2**30,
                                  parameter_count=projector.weight.size)


def evaluate(target, tokenizer, official, continued, banks, a):
    eos = set(tokenizer.eos_token_ids)
    holdout = []
    for dataset in ("gsm8k", "mbpp"):
        holdout.extend([row for row in banks["test"] if row["dataset"] == dataset][:a.eval_per_dataset])
    records = []
    _ = decode(target, prompt_ids(tokenizer, "Count from 1 to 8."), eos, 4)
    _ = decode(target, prompt_ids(tokenizer, "Count from 1 to 8."), eos, 4,
               draft=official, proposals=a.proposals, verifier=a.verifier)
    for i, row in enumerate(holdout):
        ids = prompt_ids(tokenizer, row["prompt"])
        base = decode(target, ids, eos, a.max_new)
        result = dict(id=row["id"], prompt_tokens=len(ids), target_only=base)
        pair = [("official", official), ("continued", continued)]
        for name, draft in pair if i % 2 == 0 else reversed(pair):
            scored = decode(target, ids, eos, a.max_new, draft=draft, proposals=a.proposals, verifier=a.verifier)
            scored["first_mismatch"] = compare_tokens(base["tokens"], scored["tokens"])
            result[name] = scored
        print("SPEC", row["id"], [(name, result[name]["accepted"], result[name]["proposed"], result[name]["first_mismatch"]) for name in ("official", "continued")], flush=True)
        records.append(result)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--official-draft", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=0.00001)
    parser.add_argument("--max-prefix", type=int, default=224)
    parser.add_argument("--width", type=int, default=7)
    parser.add_argument("--eval-per-dataset", type=int, default=4)
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--proposals", type=int, default=3)
    parser.add_argument("--verifier", choices=("sequential", "batched"), default="sequential")
    parser.add_argument("--seed", type=int, default=243)
    parser.add_argument("--eval-only", action="store_true")
    a = parser.parse_args()
    if (min(a.steps, a.eval_per_dataset, a.max_new, a.max_prefix, a.width, a.proposals, a.lr) <= 0
            or a.eval_per_dataset > 32):
        parser.error("Use positive training and evaluation limits")

    settings(a.seed)
    read_origin(a.official_draft)
    target, tokenizer = load_target(a.target, a.adapter)
    official = load_draft(a.official_draft, target.base).freeze()
    if official.args.target_layer_ids != TAPS or max(a.width, a.proposals) > official.args.block_size:
        raise ValueError("Incompatible official layout or proposal limit")
    banks = json.loads(a.data.read_text())
    result_path = a.out / "draft-results.json"
    trained_dir = a.out / "draft"
    if a.eval_only:
        evidence = json.loads(result_path.read_text())
    else:
        weight, evidence = train(target, tokenizer, official, banks, a)
        evidence["export"] = export(a.official_draft, trained_dir, a.adapter, weight)
        evidence["recipe"] = dict(seed=a.seed, steps=a.steps, lr=a.lr, width=a.width,
                                  max_prefix=a.max_prefix, data_sha256=sha256(a.data))
        write_json(result_path, evidence)
    continued = load_continued(trained_dir, target, a.adapter)
    evaluations = evidence.setdefault("evaluations", {})
    if "heldout" in evidence:
        evaluations["batched"] = dict(settings=evidence.pop("evaluation"), requests=evidence.pop("heldout"))
    records = evaluate(target, tokenizer, official, continued, banks, a)
    evaluations[a.verifier] = dict(settings=dict(proposals=a.proposals, per_dataset=a.eval_per_dataset, max_new=a.max_new),
                                   requests=records)
    write_json(result_path, evidence)
    if a.verifier == "sequential" and any(record["continued"]["first_mismatch"] is not None for record in records):
        raise SystemExit("Sequential DSpark parity failed; see draft-results.json")


if __name__ == "__main__":
    main()
