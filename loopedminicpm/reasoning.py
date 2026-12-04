"""Train and load matched one-pass and repeat-only MiniCPM reasoning adapters."""

import argparse
import json
import math
import random
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from .data import write_json
from .experiment import settings, sft_logits
from .model import (BASE_REVISION, BASE_WEIGHTS_SHA256, DIRECT_RANK, LOOP_FILES,
                    LoopedMiniCPM, Projection, load_target, pinned_base_weights,
                    require_plain_loop, sha256)
from .reasoning_data import REPO, REVISION
from .short_plan import prompt as thinking_prompt

FILES = ("reasoning.json", "reasoning.safetensors")
SEED = 4403
LR = 0.0003
MAX_SEQ = 960
EXIT_RANK = 96


class ReasoningTarget(LoopedMiniCPM):
    def _repeat_layer(self, index, hidden, mask, cache):
        overlay = self.repeat_overlay
        if overlay is None:
            return super()._repeat_layer(index, hidden, mask, cache)
        attention = self.layers[index].self_attn
        original = attention.o_proj
        try:
            attention.o_proj = overlay.projections[index - self.spec.start]
            return super()._repeat_layer(index, hidden, mask, cache)
        finally:
            attention.o_proj = original


class MiddleOverlay(nn.Module):
    def __init__(self, target):
        super().__init__()
        args = target.args
        self.projections = [Projection(target.layers[i].self_attn.o_proj, args.num_attention_heads * args.head_dim,
                                       args.hidden_size) for i in range(target.spec.start, target.spec.end)]


class ExitOverlay(nn.Module):
    """Send a learned repeat feature past the frozen mixer's RMS cap."""

    def __init__(self, target):
        super().__init__()
        self.frozen_mixer = target.mixer.freeze()
        d = target.args.hidden_size
        self.down = nn.Linear(d, EXIT_RANK, bias=False)
        self.up = nn.Linear(EXIT_RANK, d, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)

    def __call__(self, first, repeated):
        first32 = first.astype(mx.float32)
        delta = repeated.astype(mx.float32) - first32
        mixed = self.frozen_mixer(first, repeated).astype(mx.float32)
        return (mixed + self.up(self.down(delta))).astype(first.dtype)


def load(base_dir, loop_dir, passes=2):
    require_plain_loop(loop_dir)
    plain, tok = load_target(base_dir, loop_dir, passes=passes)
    target = ReasoningTarget(plain.base, plain.spec, passes=passes)
    target.repeat_overlay = None
    target.mixer = plain.mixer.freeze()
    return target, tok


@contextmanager
def applied(target, overlay):
    if overlay is None:
        yield
        return
    if isinstance(overlay, ExitOverlay):
        if target.passes != 2 or target.mixer is not overlay.frozen_mixer or target.repeat_overlay is not None:
            raise ValueError("The exit adapter needs an unmodified two-pass mixer")
        target.mixer = overlay
        try:
            yield
        finally:
            target.mixer = overlay.frozen_mixer
        return
    if target.passes == 2:
        if target.repeat_overlay is not None:
            raise ValueError("Cannot nest reasoning adapters")
        target.repeat_overlay = overlay
        try:
            yield
        finally:
            target.repeat_overlay = None
    elif target.passes == 1:
        attentions = [target.layers[i].self_attn for i in range(target.spec.start, target.spec.end)]
        before = [attn.o_proj for attn in attentions]
        try:
            for attn, projection in zip(attentions, overlay.projections, strict=True):
                attn.o_proj = projection
            yield
        finally:
            for attn, projection in zip(attentions, before, strict=True):
                attn.o_proj = projection
    else:
        raise ValueError("Depth must be one or two")


def layout(target, loop_dir, passes, site):
    contract = dict(schema=1, base_revision=BASE_REVISION, base_sha256=BASE_WEIGHTS_SHA256,
                loop_sha256={name: sha256(loop_dir / name) for name in LOOP_FILES}, passes=passes,
                layers=list(range(target.spec.start, target.spec.end)), rank=DIRECT_RANK)
    if site == "exit":
        if passes != 2:
            raise ValueError("The exit overlay requires two passes")
        contract.update(site=site, layers=[target.spec.end - 1], rank=EXIT_RANK)
    elif site != "attention":
        raise ValueError("Unknown reasoning checkpoint site")
    return contract


def save(target, overlay, loop_dir, path, metadata):
    path.mkdir(exist_ok=False)
    mx.save_safetensors(str(path / FILES[1]), dict(tree_flatten(overlay.trainable_parameters())))
    site = "exit" if isinstance(overlay, ExitOverlay) else "attention"
    write_json(path / FILES[0], dict(**layout(target, loop_dir, target.passes, site), **metadata,
                                    weights_sha256=sha256(path / FILES[1])))


def restore(target, loop_dir, path, passes):
    cfg = json.loads((path / FILES[0]).read_text())
    site = cfg.get("site", "attention")
    if any(cfg.get(k) != v for k, v in layout(target, loop_dir, passes, site).items()):
        raise ValueError("Reasoning checkpoint does not match the selected base, loop, and depth")
    if cfg["weights_sha256"] != sha256(path / FILES[1]):
        raise ValueError("Reasoning weights checksum mismatch")
    overlay = ExitOverlay(target) if site == "exit" else MiddleOverlay(target)
    weights = mx.load(str(path / FILES[1]))
    expected = dict(tree_flatten(overlay.trainable_parameters()))
    if weights.keys() != expected.keys() or any(weights[k].shape != v.shape or weights[k].dtype != v.dtype
                                                 for k, v in expected.items()):
        raise ValueError("Reasoning checkpoint tensor layout or dtype mismatch")
    overlay.load_weights(list(weights.items()), strict=False)
    mx.eval(overlay.trainable_parameters())
    return overlay, cfg


def close_token(tok):
    close = tok.encode("</think>", add_special_tokens=False)
    if len(close) != 1 or close[0] in tok.eos_token_ids:
        raise ValueError("Expected one dedicated thinking termination token")
    return close[0]


def encoding(tok, row):
    prompt = thinking_prompt(tok, row["prompt"])
    answer = "```python\n" + row["code"] + "\n```"
    messages = [{"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": answer, "reasoning_content": row["reason"]}]
    turn = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=True)
    ids = tok.encode(turn, add_special_tokens=False)
    n = len(prompt)
    if ids[:n] != prompt:
        # The BPE can join the open turn's trailing newline to leading whitespace.
        # Serve the exact same prompt IDs and then supervise the remaining native text.
        raw_prompt = tok.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        if not turn.startswith(raw_prompt):
            raise ValueError("Assistant example is not prefixed by the native inference template")
        ids = prompt + tok.encode(turn[len(raw_prompt):], add_special_tokens=False)
    response, close = ids[n:], close_token(tok)
    stop = next((i for i, t in enumerate(response) if t in tok.eos_token_ids), None)
    if stop is None or response[:stop].count(close) != 1:
        raise ValueError("Invalid thinking turn in the supervision data")
    index = response.index(close)
    if not 16 <= index <= 224 or not 14 <= stop - index <= 420 or n + stop + 1 > MAX_SEQ:
        return None
    return dict(id=row["id"], group=row["group"], ids=ids[:n + stop + 1], boundary=n,
                reasoning_tokens=index + 1)


def build(a):
    from mlx_lm.utils import load_config, load_tokenizer

    shortlist = json.loads(a.shortlist.read_text())
    screen = json.loads(a.judge.read_text())
    if shortlist["source"]["repo"] != REPO or shortlist["source"]["revision"] != REVISION:
        raise ValueError("Unexpected data source")
    if screen["input_sha256"] != sha256(a.shortlist) or set(screen["results"]) != {
        r["id"] for r in shortlist["candidates"]
    }:
        raise ValueError("Reference scores do not cover the candidate manifest")
    if (a.target / ".upstream-revision").read_text().strip() != BASE_REVISION:
        raise ValueError("Use the pinned tokenizer snapshot")
    tokenizer = load_tokenizer(a.target, eos_token_ids=load_config(a.target).get("eos_token_id"))
    groups = {"early": [], "later": []}
    idx = {}
    for row in shortlist["candidates"]:
        if screen["results"][row["id"]] == "passed" and (item := encoding(tokenizer, row)) is not None:
            groups[row["group"]].append(item)
            idx[row["id"]] = dict(id=row["id"], n_public=len(row["public"]),
                                  n_private=len(row["private"]), aliases=row["aliases"])
    if len(idx) < a.train + a.validation or len(idx) > 6000:
        raise ValueError(f"Insufficient verified sequences for the pilot: {len(idx)}")
    rng = random.Random(SEED)
    for rows in groups.values():
        rng.shuffle(rows)
    # Alternate task-index buckets without discarding the larger bucket.
    paired = [x for pair in zip(*groups.values()) for x in pair]
    shortest = min(len(g) for g in groups.values())
    paired.extend(item for g in groups.values() for item in g[shortest:])
    valid, train = paired[:a.validation], paired[a.validation:a.validation + a.train]
    rng.shuffle(train)
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / "examples.json", dict(train=train, validation=valid, source_revision=REVISION,
               base_revision=BASE_REVISION, max_seq=MAX_SEQ, shortlist_sha256=sha256(a.shortlist),
               judge_sha256=sha256(a.judge), filter_counts=shortlist["filter_counts"]))
    write_json(a.out / "selection.json", dict(
        n_available=len(paired), n_train=len(train), n_validation=len(valid),
        passed_tests={item["id"]: idx[item["id"]] for item in train + valid},
        split_groups={s: dict(Counter(item["group"] for item in rows))
                      for s, rows in (("train", train), ("validation", valid))},
        data_sha256=sha256(a.out / "examples.json"),
    ))
    print("CORPUS", len(paired), len(train), len(valid), sha256(a.out / "examples.json"), flush=True)


def loss_parts(target, example):
    ids, n = example["ids"], example["boundary"]
    logits = sft_logits(target, ids, n)
    values = nn.losses.cross_entropy(logits, mx.array(ids[n:]), reduction="none")
    r = example["reasoning_tokens"]
    return values[:r].mean(), values[r:].mean()


def nll(target, examples):
    totals = [0.0, 0.0]
    for row in examples:
        for i, v in enumerate(mx.stack(loss_parts(target, row)).tolist()):
            totals[i] += v
    return {key: value / len(examples) for key, value in zip(("reasoning", "code"), totals, strict=True)}


def train(a):
    started = time.perf_counter()
    settings(SEED)
    pinned_base_weights(a.target)
    target, _ = load(a.target, a.adapter, a.passes)
    corpus = json.loads(a.data.read_text())
    if (corpus["base_revision"], corpus["source_revision"], corpus["max_seq"]) != (BASE_REVISION, REVISION, MAX_SEQ):
        raise ValueError("Corpus identity mismatch")
    train_rows, val = corpus["train"], corpus["validation"]
    ids = [row["id"] for row in train_rows + val]
    if not val or len(set(ids)) != len(ids) or not 1 <= a.steps <= len(train_rows):
        raise ValueError("Pilot requires unique rows, a validation split, and at most one epoch")
    # Set the seed here so any future changes in base loading cannot change initialization.
    mx.random.seed(SEED)
    if a.site == "exit" and a.passes != 2:
        raise ValueError("Use two passes for the exit adapter")
    overlay = ExitOverlay(target) if a.site == "exit" else MiddleOverlay(target)
    params = dict(tree_flatten(overlay.trainable_parameters()))
    names = {f"projections.{i}.{part}.weight" for i in range(target.spec.width) for part in ("down", "up")}
    if a.site == "exit":
        names = {"down.weight", "up.weight"}
    if params.keys() != names:
        raise ValueError("Only the declared projection parameters may update")
    prompt = mx.array([val[0]["ids"][:val[0]["boundary"]]])
    native = target(prompt)[0, -1]
    mx.eval(native)
    with applied(target, overlay):
        if not mx.array_equal(native, target(prompt)[0, -1]).item():
            raise ValueError("The zero adapter changed native logits")
    a.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(seed=SEED, lr=LR, data_sha256=sha256(a.data))
    baseline = nll(target, val)
    print("REASONING_BASELINE", a.passes, a.site, baseline, time.perf_counter() - started, flush=True)
    opt = optim.AdamW(learning_rate=LR, weight_decay=0.0)

    def objective(module, row):
        think, code = loss_parts(target, row)
        return .4 * think + .6 * code

    grad = nn.value_and_grad(overlay, objective)
    checkpoint_nll = {}
    trained_start = time.perf_counter()
    with (a.out / "updates.jsonl").open("x", buffering=1) as f:
        for i, row in enumerate(train_rows[:a.steps], 1):
            with applied(target, overlay):
                value, grads = grad(overlay, row)
                grads, norm = optim.clip_grad_norm(grads, 1.0)
                loss, grad_norm = mx.stack([value, norm]).tolist()
                if not (math.isfinite(loss) and math.isfinite(grad_norm) and grad_norm > 0):
                    raise ValueError(f"Invalid update at {i}: {loss}, {grad_norm}")
                opt.update(overlay, grads)
                mx.eval(overlay.trainable_parameters(), opt.state)
            since_start = time.perf_counter() - trained_start
            f.write(json.dumps(dict(step=i, id=row["id"], loss=loss, grad_norm=grad_norm,
                                    total_tokens=len(row["ids"]), seconds=since_start)) + "\n")
            if i == 1 or i % 20 == 0:
                print("REASONING_UPDATE", a.passes, i, round(loss, 4), round(since_start, 2), flush=True)
            if i in {max(1, a.steps // 2), a.steps}:
                path = a.out / f"step-{i}"
                save(target, overlay, a.adapter, path, dict(**metadata, step=i))
                with applied(target, overlay):
                    checkpoint_nll[str(i)] = nll(target, val)
                print("REASONING_CHECKPOINT", a.passes, i, checkpoint_nll[str(i)], flush=True)
    restored, _ = restore(target, a.adapter, a.out / f"step-{a.steps}", a.passes)
    with applied(target, overlay):
        live_logits = target(prompt)[0, -1]
        mx.eval(live_logits)
    with applied(target, restored):
        reloaded_logits = target(prompt)[0, -1]
        cache = target.make_cache()
        hidden, _ = target.forward_hidden(prompt[:, :-1], cache)
        mx.eval(hidden, [slot.state for slot in cache])
        cached_logits = target(prompt[:, -1:], cache)[0, -1]
        cache_delta = mx.max(mx.abs(cached_logits - reloaded_logits)).item()
        equal = mx.array_equal(live_logits, reloaded_logits).item()
        moved = not mx.array_equal(native, reloaded_logits).item()
        cached_greedy_equal = mx.argmax(cached_logits).item() == mx.argmax(reloaded_logits).item()
        if not equal or not moved or not math.isfinite(cache_delta) or not cached_greedy_equal:
            raise ValueError("Reloaded adapter failed logit or cached greedy checks")
    write_json(a.out / "run.json", dict(**metadata, passes=a.passes, site=a.site, steps=a.steps, validation=len(val),
               params=sum(v.size for v in params.values()), nll_initial=baseline, nll_checkpoints=checkpoint_nll,
               peak_gib=mx.get_peak_memory() / 2**30, seconds=time.perf_counter() - started,
               zero_init_exact=True, reload_exact=equal, trained_logits_changed=moved,
               cached_greedy_equal=cached_greedy_equal, cached_logit_max_delta=cache_delta,
               mlx=mx.__version__, device=mx.device_info()["device_name"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    for name in ("target", "shortlist", "judge", "out"):
        b.add_argument("--" + name, type=Path, required=True)
    b.add_argument("--train", type=int, default=160)
    b.add_argument("--validation", type=int, default=16)
    t = sub.add_parser("train")
    for name in ("target", "adapter", "data", "out"):
        t.add_argument("--" + name, type=Path, required=True)
    t.add_argument("--passes", type=int, choices=(1, 2), required=True)
    t.add_argument("--site", choices=("attention", "exit"), default="attention")
    t.add_argument("--steps", type=int, default=160)
    a = p.parse_args()
    {"build": build, "train": train}[a.command](a)


if __name__ == "__main__":
    main()
