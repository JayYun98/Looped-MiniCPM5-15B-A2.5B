"""Greedy MiniCPM generation with a fixed budget for its native thinking turn."""

import time

import mlx.core as mx

from .decode import prefill

PLAN_TOKENS = 128


def prompt(tokenizer, text):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    if not rendered.endswith("<think>\n"):
        raise ValueError("Expected the pinned MiniCPM open thinking turn")
    return tokenizer.encode(rendered, add_special_tokens=False)


def generate(target, tokenizer, ids, cap):
    eos = set(tokenizer.eos_token_ids)
    closing = tokenizer.encode("</think>", add_special_tokens=False)
    if len(closing) != 1 or closing[0] in eos:
        raise ValueError("Expected a distinct MiniCPM end-of-thinking token")
    close = closing[0]
    forced = closing + tokenizer.encode("\n\n", add_special_tokens=False)
    started = time.perf_counter()
    cache = target.make_cache()
    logits, _ = prefill(target, mx.array(ids), cache)
    tokens, times = [], []
    answer_start, forced_reason = None, None
    while len(tokens) < cap:
        if answer_start is None and len(tokens) == PLAN_TOKENS:
            block, forced_reason = forced, "budget"
        else:
            token = mx.argmax(logits).item()
            if answer_start is None and token in eos:
                block, forced_reason = forced, "thinking_eos"
            else:
                block = [token]
        for token in block:
            tokens.append(token)
            times.append(time.perf_counter() - started)
            if answer_start is None and token == close:
                answer_start = len(tokens)
            if len(tokens) == cap or token in eos:
                break
            logits = target(mx.array([[token]]), cache=cache)[0, -1]
        if tokens[-1] in eos:
            break
    return dict(tokens=tokens, token_seconds=times, seconds=time.perf_counter() - started, answer_start=answer_start,
                finish="eos" if tokens[-1] in eos else "length", forced_reason=forced_reason)
