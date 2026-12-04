"""Train a capacity-matched single-pass attention LoRA on the same SFT rows."""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from .data import supervised_ids, write_json
from .experiment import settings, sft_logits
from .model import load_target, sha256

RANK = 22


class AttentionLoRA(nn.Module):
    def __init__(self, original, input_size, output_size):
        super().__init__()
        self.original = original.freeze()
        self.down = nn.Linear(input_size, RANK, bias=False)
        self.up = nn.Linear(RANK, output_size, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)

    def __call__(self, x):
        base = self.original(x)
        return (base.astype(mx.float32) + self.up(self.down(x.astype(mx.float32)))).astype(base.dtype)


def attention_at_exit(target):
    return target.layers[target.spec.end - 1].self_attn


def new_lora(target):
    args = target.args
    return AttentionLoRA(attention_at_exit(target).o_proj, args.num_attention_heads * args.head_dim, args.hidden_size)


def load_lora(target, path):
    projection = new_lora(target)
    weights = mx.load(str(path))
    expected = dict(tree_flatten(projection.trainable_parameters()))
    if weights.keys() != expected.keys() or any(value.shape != expected[key].shape for key, value in weights.items()):
        raise ValueError("Wrong one-pass LoRA tensor layout")
    projection.load_weights(list(weights.items()), strict=False)
    mx.eval(projection.trainable_parameters())
    return projection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--banks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    run = json.loads((a.adapter / "target-results.json").read_text())
    recipe = run["recipe"]
    if recipe["kl"] != "full" or recipe["data_sha256"] != sha256(a.banks):
        raise ValueError("The reference run must use full KL and the same data bank")
    bank = {row["id"]: row for row in json.loads(a.banks.read_text())["train"]}
    settings(recipe["seed"])
    model, tok = load_target(a.target, a.adapter, passes=1)
    attn = attention_at_exit(model)
    lora = new_lora(model)
    original = lora.original
    params = dict(tree_flatten(lora.trainable_parameters()))
    if params.keys() != {"down.weight", "up.weight"}:
        raise ValueError("Only the low-rank attention weights may be trained")

    def objective(module, ids, boundary, ref_logp):
        logits = sft_logits(model, ids, boundary, 1)
        ce = nn.losses.cross_entropy(logits, mx.array(ids[boundary:]), reduction="mean")
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        kl = (mx.exp(ref_logp) * (ref_logp - lp)).sum(axis=-1).mean()
        return ce + recipe["kl_weight"] * kl

    optimizer = optim.AdamW(learning_rate=recipe["lr"], weight_decay=0.0)
    loss_grad = nn.value_and_grad(lora, objective)
    started = time.perf_counter()
    records = []
    for sample in run["training"]:
        ids, boundary = supervised_ids(tok, bank[sample["id"]])
        if (len(ids), len(ids) - boundary) != (sample["input_tokens"], sample["answer_tokens"]):
            raise ValueError("LoRA and loop training sequences differ")
        attn.o_proj = original
        ref = sft_logits(model, ids, boundary, 1)
        ref = ref - mx.logsumexp(ref, axis=-1, keepdims=True)
        mx.eval(ref)
        attn.o_proj = lora
        loss, grads = loss_grad(lora, ids, boundary, ref)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        value, grad = loss.item(), norm.item()
        if not math.isfinite(value) or not math.isfinite(grad) or grad <= 0:
            raise RuntimeError(f"Invalid LoRA update at step {sample['step']}")
        optimizer.update(lora, grads)
        mx.eval(lora.trainable_parameters(), optimizer.state)
        records.append(dict(id=sample["id"], loss=value, gradient_norm=grad))
        if sample["step"] % 10 == 0:
            print("LoRA", sample["step"], round(value, 4), flush=True)

    attn.o_proj = original
    weights = dict(tree_flatten(lora.trainable_parameters()))
    if not mx.any(weights["up.weight"]).item():
        raise RuntimeError("LoRA output matrix did not update")
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "lora.safetensors"
    mx.save_safetensors(str(checkpoint), weights)
    reload = dict(tree_flatten(load_lora(model, checkpoint).trainable_parameters()))
    if not all(mx.array_equal(weights[k], reload[k]).item() for k in weights):
        raise ValueError("LoRA reload changed the checkpoint")
    write_json(a.out / "lora-results.json", dict(seconds=time.perf_counter() - started,
                parameters=sum(weight.size for weight in weights.values()), records=records,
                max_abs_up=mx.max(mx.abs(weights["up.weight"])).item(),
                data_sha256=sha256(a.banks), weights_sha256=sha256(checkpoint),
                module=f"layers.{model.spec.end - 1}.self_attn.o_proj", recipe=recipe))


if __name__ == "__main__":
    main()
