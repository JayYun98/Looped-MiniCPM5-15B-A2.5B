"""Generate with loopedminicpm and its optional paired DSpark draft."""

import argparse
import json
import math
import sys
from pathlib import Path

from .data import prompt_ids
from .decode import decode
from .draft import load_continued
from .loopcd import generate as generate_loopcd
from .model import load_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="Pinned upstream teacher directory")
    parser.add_argument("--adapter", type=Path, required=True, help="Directory containing loop_config.json")
    parser.add_argument("--draft", type=Path, help="Directory containing the continued DSpark checkpoint")
    parser.add_argument("--reasoning", type=Path, help="An experimental reasoning checkpoint with native thinking")
    parser.add_argument("--passes", type=int, choices=(1, 2), default=2)
    parser.add_argument("--verifier", choices=("sequential", "batched"), default="sequential",
                        help="Batched verification is experimental and can change greedy output")
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--proposals", type=int, default=3)
    parser.add_argument("--loopcd", type=float, default=0.0,
                        help="Enable greedy LoopCD with this strength, e.g. 0.3")
    parser.add_argument("--loopcd-hidden", type=float, default=0.0,
                        help="Extrapolate the two exit states before a single suffix pass, e.g. 0.3")
    parser.add_argument("--json", action="store_true", help="Include generated token IDs and timings")
    parser.add_argument("prompt")
    a = parser.parse_args()
    if not a.prompt.strip() or min(a.max_new, a.proposals) < 1:
        parser.error("Use a nonempty prompt and positive token limits")
    if any(not math.isfinite(x) or x < 0 for x in (a.loopcd, a.loopcd_hidden)):
        parser.error("LoopCD strength must be finite and nonnegative")
    if a.loopcd and a.loopcd_hidden:
        parser.error("Select either logit or hidden guidance")
    if a.passes == 1 and a.draft is not None:
        parser.error("The paired draft is for the two-pass target")
    if a.reasoning is not None and a.draft is not None:
        parser.error("Use target-only generation for this reasoning checkpoint; the bundled draft has a different target")
    if (a.loopcd or a.loopcd_hidden) and (a.passes != 2 or a.draft is not None):
        parser.error("LoopCD uses the two-pass target without a draft")
    if a.verifier == "batched" and a.draft is not None:
        print("Experimental batched verification can change greedy token IDs.", file=sys.stderr)
    if a.reasoning is not None:
        from .reasoning import applied, close_token, load, restore
        from .short_plan import prompt as thinking_prompt

        model, tokenizer = load(a.target, a.adapter, a.passes)
        overlay, _ = restore(model, a.adapter, a.reasoning, a.passes)
        ids = thinking_prompt(tokenizer, a.prompt)
        with applied(model, overlay.freeze()):
            result = generate_loopcd(model, ids, tokenizer.eos_token_ids, a.max_new,
                                     strength=a.loopcd, hidden_strength=a.loopcd_hidden)
        tokens = result["tokens"]
        close = close_token(tokenizer)
        boundary = tokens.index(close) + 1 if close in tokens else None
        response = tokenizer.decode(tokens[boundary:] if boundary is not None else [], skip_special_tokens=True)
        if a.json:
            print(json.dumps(dict(result, text=response, closed_thinking=boundary is not None,
                                  thinking_tokens=len(tokens) if boundary is None else boundary), ensure_ascii=False))
        else:
            print(response)
        return
    model, tokenizer = load_target(a.target, a.adapter, passes=a.passes)
    draft = load_continued(a.draft, model, a.adapter) if a.draft else None
    if draft is not None and a.proposals > draft.args.block_size:
        parser.error(f"The draft supports at most {draft.args.block_size} proposals")
    ids = prompt_ids(tokenizer, a.prompt)
    if a.loopcd or a.loopcd_hidden:
        result = generate_loopcd(model, ids, tokenizer.eos_token_ids, a.max_new,
                                 strength=a.loopcd, hidden_strength=a.loopcd_hidden)
    else:
        result = decode(model, ids, tokenizer.eos_token_ids,
                        a.max_new, draft=draft, proposals=a.proposals, verifier=a.verifier)
    response = tokenizer.decode(result["tokens"], skip_special_tokens=True)
    print(json.dumps(dict(result, text=response), ensure_ascii=False) if a.json else response)


if __name__ == "__main__":
    main()
