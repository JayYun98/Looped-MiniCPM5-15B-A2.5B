"""Greedy logit and hidden LoopCD for a shared middle span."""

import math
import time

import mlx.core as mx

from .decode import PREFILL


def loopcd_scores(expert, amateur, strength, plausibility):
    # log-softmax constants cancel for greedy ranking and the relative filter.
    keep = expert >= mx.max(expert, axis=-1, keepdims=True) + math.log(plausibility)
    return mx.where(keep, expert - strength * amateur, -mx.inf)


def generate(
    target, ids, eos, max_new, *, strength=0.0, plausibility=0.1, hidden_strength=0.0, profile=False,
):
    """Return a greedy trace. The optional times mark when each token was ready."""
    if not ids or max_new < 1:
        raise ValueError("A nonempty prompt and positive token limit are required")
    if not math.isfinite(strength) or strength < 0 or not 0 < plausibility <= 1:
        raise ValueError("Invalid LoopCD strength or plausibility")
    if (not math.isfinite(hidden_strength) or hidden_strength < 0 or
            (hidden_strength and (strength or target.passes != 2))):
        raise ValueError("Hidden guidance needs a finite strength and a two-pass target without logit guidance")

    started = time.perf_counter()
    guided = strength > 0
    cache = target.make_contrastive_cache() if guided else target.make_cache()
    prompt = mx.array(ids)[None, :]

    def forward(chunk):
        if guided:
            return target.contrastive_hidden(chunk, cache)
        if hidden_strength:
            hidden, _ = target.forward_hidden(chunk, cache, hidden_strength=hidden_strength)
            return hidden, None
        hidden, _ = target.forward_hidden(chunk, cache)
        return hidden, None

    # One common prompt split. Prefill does not need vocabulary projections.
    for start in range(0, len(ids) - 1, PREFILL):
        forward(prompt[:, start : min(start + PREFILL, len(ids) - 1)])
        mx.eval([slot.state for slot in cache])
    next_input = prompt[:, -1:]
    tokens, seconds = [], []
    changed = 0
    for _ in range(max_new):
        expert_hidden, amateur_hidden = forward(next_input)
        expert = target.project_logits(expert_hidden[0, -1:])[0].astype(mx.float32)
        if guided:
            amateur = target.project_logits(amateur_hidden[0, -1:])[0].astype(mx.float32)
            selected = mx.argmax(loopcd_scores(expert, amateur, strength, plausibility))
            if profile:
                token, expert_token = mx.stack([selected, mx.argmax(expert)]).tolist()
                changed += int(token != expert_token)
            else:
                token = selected.item()
        else:
            token = mx.argmax(expert).item()
        tokens.append(token)
        if profile:
            seconds.append(time.perf_counter() - started)
        if token in eos:
            break
        next_input = mx.array([[token]])
    return dict(tokens=tokens, seconds=time.perf_counter() - started,
                finish="eos" if tokens[-1] in eos else "length",
                token_seconds=seconds, changed=changed if profile else None)
