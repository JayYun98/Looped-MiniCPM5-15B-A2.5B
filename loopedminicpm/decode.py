"""Greedy reference and DSpark decoding with a common prefill split."""

import time
from contextlib import closing

import mlx.core as mx
from mlx_lm.dspark import DraftStats, generate_step

PREFILL = 128


class SequentialVerifier:
    """Keep upstream proposal/rollback, but verify using native decode shapes."""

    def __init__(self, target):
        self.target = target

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __call__(self, *args, **kwargs):
        return self.target(*args, **kwargs)

    def capture(self, inputs, cache, layers, last_only=False):
        if last_only or inputs.shape[1] == 1:
            return self.target.capture(inputs, cache, layers, last_only=last_only)
        rows, features = [], []
        for i in range(inputs.shape[1]):
            logits, taps = self.target.capture(inputs[:, i : i + 1], cache, layers)
            mx.eval(logits, taps)
            rows.append(logits)
            features.append(taps)
        return mx.concatenate(rows, axis=1), tuple(mx.concatenate(group, axis=1) for group in zip(*features, strict=True))


def prefill(target, tokens, cache, taps=()):
    parts = []
    for start in range(0, tokens.size - 1, PREFILL):
        end = min(start + PREFILL, tokens.size - 1)
        _, features = target.capture(tokens[None, start:end], cache, taps, last_only=True)
        mx.eval([slot.state for slot in cache], features)
        if taps:
            parts.append(mx.concatenate(features, axis=-1))
    logits, features = target.capture(tokens[None, -1:], cache, taps, last_only=True)
    if taps:
        parts.append(mx.concatenate(features, axis=-1))
    return logits[0, -1], mx.concatenate(parts, axis=1) if taps else None


def decode(target, ids, eos, cap, *, draft=None, proposals=3, verifier="sequential"):
    if not ids or cap < 1:
        raise ValueError("Decoding requires a nonempty prompt and positive cap")
    if verifier not in ("sequential", "batched"):
        raise ValueError(f"Unknown verification mode: {verifier}")
    started = time.perf_counter()
    tokens = mx.array(ids)
    result, emitted = [], 0
    stats = DraftStats()
    if draft is None:
        cache = target.make_cache()
        logits, _ = prefill(target, tokens, cache)
        for i in range(cap):
            token = mx.argmax(logits).item()
            result.append(token)
            if token in eos or i + 1 == cap:
                break
            logits = target(mx.array([[token]]), cache=cache)[0, -1]
    else:
        if verifier == "sequential":
            target = SequentialVerifier(target)
        stream = mx.default_stream(mx.default_device())
        with closing(generate_step(tokens, target, draft, stream, max_tokens=cap,
                                   num_draft_tokens=proposals, stats=stats, eos_token_ids=eos,
                                   prefill_step_size=PREFILL)) as steps:
            for token, _, from_draft in steps:
                result.append(token)
                emitted += int(from_draft)
    return dict(tokens=result, seconds=time.perf_counter() - started, rounds=stats.steps,
                proposed=stats.proposed, accepted=stats.accepted, emitted=emitted)
