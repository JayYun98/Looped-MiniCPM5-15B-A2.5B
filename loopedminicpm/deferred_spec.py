"""Try one synchronization per speculative round with single-token target shapes."""

import mlx.core as mx

from .decode import SequentialVerifier, decode


class DeferredVerifier(SequentialVerifier):
    def capture(self, inputs, cache, layers, last_only=False):
        if last_only or inputs.shape[1] == 1:
            return super().capture(inputs, cache, layers, last_only=last_only)
        rows, features = [], []
        for index in range(inputs.shape[1]):
            logits, taps = self.target.capture(inputs[:, index:index + 1], cache, layers)
            rows.append(logits)
            features.append(taps)
        # Let the verifier evaluate the graph once. Keep the same KV operations
        # and kernel input shapes as the ordinary sequential verifier.
        return mx.concatenate(rows, axis=1), tuple(
            mx.concatenate(group, axis=1) for group in zip(*features, strict=True)
        )


def deferred_decode(target, ids, eos, cap, *, draft, proposals):
    return decode(DeferredVerifier(target), ids, eos, cap, draft=draft,
                  proposals=proposals, verifier="batched")
