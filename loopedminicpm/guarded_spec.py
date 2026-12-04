"""Experimental greedy DSpark verification with a logit margin guard."""

import math
import time

import mlx.core as mx
from mlx_lm.models.cache import KVCache, trim_prompt_cache

from .decode import SequentialVerifier, decode


def _path_margin(inputs, logits):
    """Smallest top-two gap through the first rejection or the bonus row."""
    scores = logits[0].astype(mx.float32)
    winners = mx.argmax(scores, axis=-1)
    best = mx.take_along_axis(scores, winners[:, None], axis=-1)[:, 0]
    others = mx.where(mx.arange(scores.shape[-1]) == winners[:, None], -mx.inf, scores)
    gap = best - mx.max(others, axis=-1)
    finite = mx.all(mx.isfinite(scores), axis=-1) & mx.isfinite(gap)

    # Row i matters when every proposal before i matches. The rejection row
    # itself supplies the correction token, and the final row can give a bonus.
    prefix = mx.concatenate([mx.array([1]), (winners[:-1] == inputs[0, 1:]).astype(mx.int32)])
    checked = mx.cumprod(prefix, axis=0) != 0
    return mx.min(mx.where(checked, mx.where(finite, gap, -mx.inf), mx.inf)).item()


class _GuardedVerifier(SequentialVerifier):
    def __init__(self, target, margin, diagnostics):
        super().__init__(target)
        self.margin = margin
        self.fallback_rounds = self.fallback_rows = 0
        self.diagnostics = (dict(batch_seconds=0.0, guard_seconds=0.0, fallback_seconds=0.0,
                                 round_min_gaps=[]) if diagnostics else None)

    def make_cache(self):
        cache = self.target.make_cache()
        if not cache or any(type(slot) is not KVCache for slot in cache):
            raise ValueError("Guarded verification requires append-only MLX KVCache slots")
        return cache

    def capture(self, inputs, cache, layers, last_only=False):
        width = inputs.shape[1]
        if last_only or width == 1:
            return super().capture(inputs, cache, layers, last_only=last_only)

        offset = cache[0].offset
        diag = self.diagnostics
        if diag is not None:
            mx.eval(inputs, [slot.state for slot in cache])
            started = time.perf_counter()
        logits, features = self.target.capture(inputs, cache, layers)
        if diag is not None:
            mx.eval(logits, features, [slot.state for slot in cache])
            guard_started = time.perf_counter()
            diag["batch_seconds"] += guard_started - started
        gap = _path_margin(inputs, logits)
        if diag is not None:
            replay_started = time.perf_counter()
            diag["guard_seconds"] += replay_started - guard_started
            diag["round_min_gaps"].append(gap if math.isfinite(gap) else None)
        if gap > self.margin:
            return logits, features

        # The batched call wrote the anchor as well as every proposal. Restore
        # every slot before replay; upstream trims the rejected suffix afterward.
        del logits, features
        if trim_prompt_cache(cache, width) != width or any(slot.offset != offset for slot in cache):
            raise RuntimeError("Guarded verification could not restore the target KV prefix")
        self.fallback_rounds += 1
        self.fallback_rows += width
        logits, features = super().capture(inputs, cache, layers)
        if diag is not None:
            mx.eval(logits, features, [slot.state for slot in cache])
            diag["fallback_seconds"] += time.perf_counter() - replay_started
        return logits, features


def guarded_decode(target, ids, eos, cap, *, draft, proposals=3, margin=0.25, diagnostics=False):
    """Decode with DSpark, replaying a batch when a checked gap is at most margin.

    The margin is in raw logit units. A tie or nonfinite checked row triggers
    replay. Use ``margin=math.inf`` to exercise rollback on every batch.
    ``fallback_rows`` includes the anchor and all proposals of replayed batches.
    Diagnostics synchronize timed regions; use the default for end-to-end timing.

    The guard is a heuristic. A wide gap can still flip, and KV written by an
    earlier accepted batch can differ from sequential KV. Test token parity on
    the exact target, draft, runtime and workload before using this path.
    """
    if draft is None or not isinstance(proposals, int) or proposals < 1:
        raise ValueError("Guarded decoding requires a draft and a positive proposal count")
    if not margin >= 0:
        raise ValueError("The logit margin must be nonnegative")
    verifier = _GuardedVerifier(target, margin, diagnostics)
    result = decode(verifier, ids, eos, cap, draft=draft, proposals=proposals, verifier="batched")
    result.update(fallback_rounds=verifier.fallback_rounds, fallback_rows=verifier.fallback_rows)
    if diagnostics:
        result["diagnostics"] = verifier.diagnostics
    return result
