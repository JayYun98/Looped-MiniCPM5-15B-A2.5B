"""Check LoopCD against native depths and the continued DSpark route on the real MLX model."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from .data import prompt_ids
from .decode import PREFILL, decode
from .draft import load_continued
from .loopcd import generate, loopcd_scores
from .model import load_target


def verify(target, adapter, draft_path):
    model, tokenizer = load_target(target, adapter)
    prompt = "Ignore this repeated introduction when you answer.\n" * 24
    ids = prompt_ids(tokenizer, prompt + "Write the Python expression for doubling x.")
    assert len(ids) > PREFILL + 1
    chunks = [ids[i:min(i + PREFILL, len(ids) - 1)] for i in range(0, len(ids) - 1, PREFILL)]
    chunks.extend([[token] for token in ids[-1:] + ids[-3:-1]])
    one = [KVCache() for _ in model.layers]
    two = model.make_cache()
    shared = model.make_contrastive_cache()
    assert len(shared) == len(two) + model.suffix_width
    offset = 0
    for tokens in chunks:
        inputs = mx.array([tokens])
        expert, amateur = model.contrastive_hidden(inputs, shared)
        native_one, _ = model.forward_hidden(inputs, one, passes=1)
        native_two, _ = model.forward_hidden(inputs, two, passes=2)
        assert mx.array_equal(expert, native_two).item(), f"Two-pass mismatch at {offset}"
        assert mx.array_equal(amateur, native_one).item(), f"One-pass mismatch at {offset}"
        offset += len(tokens)
        assert all(slot.offset == offset for slot in (*one, *two, *shared))

    scores = loopcd_scores(mx.array([1.0, 0.9, -10.0]), mx.array([1.0, -1.0, -100.0]), 0.3, 0.1)
    assert mx.argmax(scores).item() == 1

    short = prompt_ids(tokenizer, "Write a Python expression for doubling x. Reply in one line.")
    eos = tokenizer.eos_token_ids
    plain = decode(model, short, eos, 24)
    assert generate(model, short, eos, 24)["tokens"] == plain["tokens"]
    paired = decode(model, short, eos, 24, draft=load_continued(draft_path, model, adapter))
    assert paired["proposed"] > 0 and paired["tokens"] == plain["tokens"]
    return dict(exact_prefix_chunks=len(chunks), cached_tokens=offset, combined_slots=len(shared),
                unguided_greedy_tokens=len(plain["tokens"]), draft_proposed=paired["proposed"],
                draft_accepted=paired["accepted"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "adapter", "draft"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    print(json.dumps(verify(a.target, a.adapter, a.draft)))


if __name__ == "__main__":
    main()
