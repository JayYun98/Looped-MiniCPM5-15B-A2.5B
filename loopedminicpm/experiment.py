"""Train the recurrent mixer and compare it with native MiniCPM5 on held-out data."""

import argparse
import json
import math
import random
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.models.cache import trim_prompt_cache
from mlx.utils import tree_flatten

from .data import prompt_ids, supervised_ids, write_json
from .model import LoopSpec, load_target, save_adapter, sha256


def settings(seed):
    mx.random.seed(seed)
    mx.set_cache_limit(512 * 1024**2)


def batch_candidates(tokenizer, rows, limit):
    for row in rows:
        ids, boundary = supervised_ids(tokenizer, row)
        if boundary > 0 and boundary + 1 < len(ids) <= limit:
            yield row, ids, boundary


def measure_runtime(model, tokenizer):
    text = "What is 2 + 2? Answer only with the number."
    x = mx.array([prompt_ids(tokenizer, text)])
    native = model.base(x)
    one, _ = model.forward_hidden(x, passes=1)
    model.passes = 2
    loop = model(x)
    mx.eval(native, one, loop)
    baseline_exact = bool(mx.array_equal(native, model.project_logits(one).astype(mx.float32)).item())
    loop_delta = mx.max(mx.abs(native - loop)).item()
    assert baseline_exact and loop_delta > 0, "One-pass parity or loop effect failed"

    cache = model.make_cache()
    taps = (1, 7, 13, 19, 25)
    logits, features = model.capture(x, cache, taps, last_only=True)
    _ = logits[0, -1].tolist()
    prefix = x[0].tolist()
    assert len(cache) == len(model.layers) + model.spec.width
    assert len({id(slot) for slot in cache}) == len(cache)
    assert all(slot.offset == len(prefix) for slot in cache)
    assert all(f.shape == (1, len(prefix), model.args.hidden_size) for f in features)

    checked = 0
    for _ in range(4):
        token = mx.argmax(logits[0, -1]).item()
        prefix.append(token)
        logits = model(mx.array([[token]]), cache=cache)
        replay = model(mx.array([prefix]))[:, -1:]
        assert mx.argmax(logits[0, -1]).item() == mx.argmax(replay[0, -1]).item(), "Cached/replay argmax mismatch"
        checked += 1

    expected = mx.argmax(logits[0, -1]).item()
    speculative = mx.array([[expected, (expected + 1) % model.args.vocab_size]])
    _ = model(speculative, cache=cache)[0, -1].tolist()
    trim_prompt_cache(cache, 2)
    assert all(slot.offset == len(prefix) for slot in cache), "Rollback did not trim all logical passes"
    cached = model(mx.array([[expected]]), cache=cache)
    replay = model(mx.array([prefix + [expected]]))[:, -1:]
    assert mx.argmax(cached[0, -1]).item() == mx.argmax(replay[0, -1]).item(), "Rollback/replay argmax mismatch"
    return dict(native_one_pass_exact=baseline_exact, untrained_loop_max_logit_delta=loop_delta, kv_slots=len(cache), cache_replay_argmax_probes=checked + 1, taps=list(taps))


def sft_logits(model, ids, boundary, passes=None):
    hidden, _ = model.forward_hidden(mx.array([ids[:-1]]), passes=passes)
    return model.project_logits(hidden[0, boundary - 1 :]).astype(mx.float32)


def teacher_topk(logits, k=32):
    idx = mx.argpartition(-logits, kth=k - 1, axis=-1)[..., :k]
    selected = mx.take_along_axis(logits, idx, axis=-1)
    return idx, selected - mx.logsumexp(selected, axis=-1, keepdims=True)


def topk_kl(logits, idx, ref_logp):
    values = mx.take_along_axis(logits, idx, axis=-1)
    logp = values - mx.logsumexp(values, axis=-1, keepdims=True)
    return (mx.exp(ref_logp) * (ref_logp - logp)).sum(axis=-1).mean()


def nll(model, examples, passes):
    items = []
    for row, ids, boundary in examples:
        logits = sft_logits(model, ids, boundary, passes)
        labels = mx.array(ids[boundary:])
        value = nn.losses.cross_entropy(logits, labels, reduction="sum").item()
        items.append(dict(id=row["id"], tokens=len(ids) - boundary, nll_sum=value))
    return dict(nll=sum(r["nll_sum"] for r in items) / sum(r["tokens"] for r in items), items=items)


def snapshot_weights(module):
    return [(key, mx.array(value)) for key, value in tree_flatten(module.parameters())]


def train(model, tokenizer, banks, out, *, steps, max_seq, lr, seed, kl, kl_weight, nll_offset):
    shuffled = list(batch_candidates(tokenizer, banks["train"], max_seq))
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < steps:
        raise ValueError(f"Only {len(shuffled)} distinct examples fit max sequence length {max_seq}")
    holdout = []
    for kind in ("gsm8k", "mbpp"):
        holdout += list(batch_candidates(tokenizer, [row for row in banks["test"] if row["dataset"] == kind], max_seq))[nll_offset:nll_offset + 6]
    if len(holdout) != 12:
        raise ValueError("Expected six held-out examples per dataset")
    evidence = {"e0": measure_runtime(model, tokenizer)}
    print("RUNTIME", json.dumps(evidence["e0"]), flush=True)
    evidence["nll"] = {"native": nll(model, holdout, 1), "untrained_t2": nll(model, holdout, 2)}
    print("PRE", {k: v["nll"] for k, v in evidence["nll"].items()}, flush=True)
    initial = snapshot_weights(model.mixer)
    trainable = {key for key, _ in tree_flatten(model.trainable_parameters())}
    if trainable != {f"mixer.{name}" for name, _ in initial}:
        raise RuntimeError("Training would change weights outside the loop mixer")
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.0)

    def objective(current, ids, boundary, ref_idx, ref_logp):
        logits = sft_logits(current, ids, boundary, 2)
        labels = mx.array(ids[boundary:])
        ce = nn.losses.cross_entropy(logits, labels, reduction="mean")
        if kl == "full":
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            divergence = (mx.exp(ref_logp) * (ref_logp - logp)).sum(axis=-1).mean()
        else:
            divergence = topk_kl(logits, ref_idx, ref_logp)
        return ce + kl_weight * divergence

    update = nn.value_and_grad(model, objective)
    evidence["training"] = records = []
    started = time.perf_counter()
    for step, (row, ids, boundary) in enumerate(shuffled[:steps], 1):
        ref_logits = sft_logits(model, ids, boundary, 1)
        if kl == "full":
            ref_idx = None
            ref_logp = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
        else:
            ref_idx, ref_logp = teacher_topk(ref_logits)
        mx.eval(ref_logp, ref_idx) if ref_idx is not None else mx.eval(ref_logp)
        loss, grads = update(model, ids, boundary, ref_idx, ref_logp)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        mx.eval(loss, norm)
        value, grad = loss.item(), norm.item()
        if not math.isfinite(value) or not math.isfinite(grad) or grad == 0:
            raise RuntimeError(f"Invalid mixer update at step {step}: {value}, {grad}")
        opt.update(model, grads)
        mx.eval(model.mixer.parameters(), opt.state)
        records.append(dict(step=step, id=row["id"], input_tokens=len(ids), answer_tokens=len(ids) - boundary, loss=value, gradient_norm=grad))
        if step in (1, steps) or step % 8 == 0:
            print("SFT", step, round(value, 5), "elapsed", round(time.perf_counter() - started, 2), flush=True)
    evidence["train_seconds"] = time.perf_counter() - started
    evidence["train_peak_gib"] = mx.get_peak_memory() / 2**30
    final = snapshot_weights(model.mixer)
    evidence["parameter_count"] = sum(w.size for _, w in final)
    evidence["max_parameter_delta"] = max(mx.max(mx.abs(a - b)).item() for (_, a), (_, b) in zip(initial, final, strict=True))
    if evidence["max_parameter_delta"] <= 0:
        raise RuntimeError("Mixer parameters did not change")
    evidence["adapter"] = save_adapter(model, out)
    evidence["nll"]["trained_t2"] = nll(model, holdout, 2)
    model.mixer.load_weights(initial, strict=True)
    model.mixer.load_weights(str(out / "adapter.safetensors"), strict=True)
    evidence["reload_exact"] = all(mx.array_equal(a, b).item() for (_, a), (_, b) in zip(final, snapshot_weights(model.mixer), strict=True))
    assert evidence["reload_exact"], "Reloaded mixer differs from the trained weights"
    print("POST", {k: v["nll"] for k, v in evidence["nll"].items()}, flush=True)
    return evidence


def greedy(model, ids, eos, max_tokens):
    start = time.perf_counter()
    cache = model.make_cache()
    logits, _ = model.capture(mx.array([ids]), cache, (), last_only=True)
    tokens = []
    for i in range(max_tokens):
        token = mx.argmax(logits[0, -1]).item()
        tokens.append(token)
        if token in eos or i + 1 == max_tokens:
            break
        logits = model(mx.array([[token]]), cache=cache)
    return tokens, time.perf_counter() - start


def _answer(text):
    matches = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    return matches[-1].replace(",", "") if matches else None


def matches_number(extracted, reference):
    if extracted is None:
        return False
    try:
        return Decimal(extracted) == Decimal(reference.replace(",", ""))
    except InvalidOperation:
        return False


def math_eval(model, tokenizer, banks, n, max_tokens, offset):
    eos = set(tokenizer.eos_token_ids)
    rows = [r for r in banks["test"] if r["dataset"] == "gsm8k"][offset:offset+n]
    results = []
    for i, row in enumerate(rows):
        prefix = prompt_ids(tokenizer, row["prompt"])
        for depth in ((1, 2) if i % 2 == 0 else (2, 1)):
            model.passes = depth
            ids, seconds = greedy(model, prefix, eos, max_tokens)
            answer = _answer(tokenizer.decode(ids))
            correct = matches_number(answer, row["answer"])
            results.append(dict(id=row["id"], depth=depth, correct=correct, extracted=answer, expected=row["answer"], seconds=seconds, new_tokens=len(ids), capped=ids[-1] not in eos and len(ids)==max_tokens, token_ids=ids))
        print("MATH", row["id"], [(r["depth"], r["correct"], r["new_tokens"]) for r in results[-2:]], flush=True)
    model.passes = 2
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--max-seq", type=int, default=224)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--seed", type=int, default=242)
    p.add_argument("--blend", type=float, default=0.2)
    p.add_argument("--rms-limit", type=float, default=0.0)
    p.add_argument("--kl", choices=("full", "top32"), default="top32")
    p.add_argument("--kl-weight", type=float, default=0.05)
    p.add_argument("--nll-offset", type=int, default=0)
    p.add_argument("--math-cases", type=int, default=8)
    p.add_argument("--math-offset", type=int, default=0)
    p.add_argument("--max-new", type=int, default=192)
    a = p.parse_args()
    if (min(a.steps, a.max_seq, a.max_new) < 1 or min(a.math_offset, a.math_cases, a.nll_offset, a.kl_weight) < 0
            or a.math_offset + a.math_cases > 32 or a.lr <= 0):
        p.error("Invalid training or evaluation limits")
    settings(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    banks = json.loads(a.data.read_text())
    model, tok = load_target(a.target, spec=LoopSpec(initial_blend=a.blend, residual_rms_limit=a.rms_limit))
    print("TARGET", len(model.layers), mx.device_info()["device_name"], flush=True)
    evidence = train(model, tok, banks, a.out, steps=a.steps, max_seq=a.max_seq, lr=a.lr, seed=a.seed,
                     kl=a.kl, kl_weight=a.kl_weight, nll_offset=a.nll_offset)
    evidence["recipe"] = {"seed": a.seed, "steps": a.steps, "lr": a.lr, "max_seq": a.max_seq, "data_sha256": sha256(a.data), "math_cases": a.math_cases, "math_max_new": a.max_new,
                          "kl": a.kl, "kl_weight": a.kl_weight, "nll_offset": a.nll_offset, "math_offset": a.math_offset}
    write_json(a.out / "target-results.json", evidence)
    evidence["gsm8k"] = math_eval(model, tok, banks, a.math_cases, a.max_new, a.math_offset)
    write_json(a.out / "target-results.json", evidence)


if __name__ == "__main__":
    main()
