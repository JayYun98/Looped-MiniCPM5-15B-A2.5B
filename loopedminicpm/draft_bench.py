"""Measure DSpark parity and elapsed time on paired greedy MiniCPM requests."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import mlx.core as mx
from mlx_lm.dspark import load_draft

from .data import prompt_ids, write_json
from .decode import decode
from .deferred_spec import deferred_decode
from .draft import compare_tokens, load_continued, read_origin
from .draft_cached import verified_capture
from .experiment import settings
from .guarded_spec import guarded_decode
from .lcb import digest, render
from .model import load_target, sha256


def requests(a, tokenizer):
    manifest, _, ledger = verified_capture(a.capture, a.adapter, a.target)
    rows = [row for row in ledger.values() if row["split"] == a.split]
    # Interleave the distinct domains instead of timing just one source.
    rows.sort(key=lambda row: (row["primary_domain"], row["id"]))
    bins = {}
    for row in rows:
        bins.setdefault(row["primary_domain"], []).append(row)
    items = []
    while len(items) < a.count and any(bins.values()):
        for group in bins.values():
            if group and len(items) < a.count:
                item = group.pop(0)
                items.append((item["id"], item["prefix_ids"], item["output_ids"], item["finish_reason"] == "stop"))
    if len(items) != a.count:
        raise ValueError(f"Only {len(items)} usable requests available in {a.split}")
    record = dict(capture_sha256=sha256(a.capture / "manifest.json"), profile_sha256=manifest["profile_sha256"])
    if a.coding_cohort is not None:
        p = a.coding_cohort / "prompts.json"
        frozen = json.loads((a.coding_cohort / "cohort.json").read_text())
        if digest(p) != frozen["prompts_sha256"]:
            raise ValueError("Coding prompt checksum mismatch")
        code = json.loads(p.read_text())
        # First two per difficulty in the frozen order, never selected by verdict.
        for level in ("easy", "medium"):
            for row in [r for r in code if r["difficulty"] == level][:2]:
                items.append((row["id"], prompt_ids(tokenizer, render(row)), None, False))
        record["coding_cohort_sha256"] = digest(a.coding_cohort / "cohort.json")
    return items, record


def parse_mode(value):
    if value == "target":
        return ("target", 0)
    kind, sep, n = value.partition(":")
    kinds = {"official", "official_guard", "official_seq", "official_deferred", "tuned", "guard", "seq", "deferred"}
    if not sep or kind not in kinds or not n.isdecimal() or not 1 <= int(n) <= 7:
        allowed = ", ".join(f"{mode}:N" for mode in sorted(kinds))
        raise argparse.ArgumentTypeError(f"Use {allowed}, with N from 1 to 7")
    return kind, int(n)


def bench(a):
    settings(1429)
    read_origin(a.official)
    model, tok = load_target(a.target, a.adapter)
    items, record = requests(a, tok)
    official = load_draft(a.official, model.base).eval()
    tuned = load_continued(a.draft, model, a.adapter).eval()
    eos = tok.eos_token_ids

    def one(mode, ids, cap):
        kind, width = mode
        if kind in {"guard", "official_guard"}:
            return guarded_decode(model, ids, eos, cap, draft=tuned if kind == "guard" else official,
                                  proposals=width, margin=a.margin)
        if kind in {"deferred", "official_deferred"}:
            return deferred_decode(model, ids, eos, cap, draft=tuned if kind == "deferred" else official,
                                   proposals=width)
        draft = None if kind == "target" else official if kind in {"official", "official_seq"} else tuned
        return decode(model, ids, eos, cap, draft=draft, proposals=max(1, width),
                      verifier="sequential" if kind in {"seq", "official_seq"} else "batched")

    def name(mode):
        return f"{mode[0]}:{mode[1]}" if mode[1] else mode[0]

    warm = prompt_ids(tok, "Write a short Python function that returns its input.")
    modes = [("target", 0)] + a.mode
    if len(set(modes)) != len(modes):
        raise ValueError("Give distinct draft modes; target is included automatically")
    for mode in modes:
        one(mode, warm, 12)
    trace, references, capture_mismatches = [], {}, set()
    for rep in range(a.repeats):
        for i, (key, ids, captured, complete) in enumerate(items):
            j = (i + rep) % len(modes)
            measured = {name(mode): one(mode, ids, a.cap) for mode in modes[j:] + modes[:j]}
            reference = measured["target"]["tokens"]
            if captured is not None:
                expected = captured[:a.cap]
                if expected != (reference if complete else reference[:len(expected)]):
                    capture_mismatches.add(key)
            references.setdefault(key, set()).add(hashlib.sha256(json.dumps(reference).encode()).hexdigest())
            for mode, sample in measured.items():
                token_ids = sample.pop("tokens")
                drift = compare_tokens(reference, token_ids)
                trace.append(dict(id=key, repeat=rep, mode=mode, n_output=len(token_ids),
                                  n_prompt=len(ids), finish="eos" if token_ids[-1] in eos else "length",
                                  mismatch=drift, **sample))
        print("DRAFT_TIMING", rep + 1, len(items), {
            name(m): round(sum(r["seconds"] for r in trace if r["repeat"] == rep and r["mode"] == name(m)), 2)
            for m in modes
        }, flush=True)
    stats = {}
    for mode in modes:
        key = name(mode)
        rows = [r for r in trace if r["mode"] == key]
        reps = [sum(r["seconds"] for r in rows if r["repeat"] == i) for i in range(a.repeats)]
        proposed = sum(r["proposed"] for r in rows)
        accepted = sum(r["accepted"] for r in rows)
        stats[key] = dict(
            comparisons=len(rows), exact=sum(r["mismatch"] is None for r in rows), accepted=accepted,
            proposed=proposed, repeat_seconds=reps, median_seconds=statistics.median(reps),
            median_request_seconds=statistics.median(r["seconds"] for r in rows),
            p95_request_seconds=sorted(r["seconds"] for r in rows)[math.ceil(len(rows) * .95) - 1],
            output_tokens=sum(r["n_output"] for r in rows),
            fallback_rounds=sum(r.get("fallback_rounds", 0) for r in rows),
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, dict(
        **record, stats=stats, samples=trace, repeats=a.repeats, cap=a.cap, margin=a.margin, split=a.split,
        capture_replay_mismatch_requests=sorted(capture_mismatches),
        unstable_target_requests=sorted(key for key, hashes in references.items() if len(hashes) != 1),
        device=mx.device_info()["device_name"], mlx=mx.__version__,
        draft_sha256=sha256(a.draft / "model.safetensors"), peak_gib=mx.get_peak_memory() / 2**30,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "adapter", "capture", "official", "draft", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--mode", action="append", type=parse_mode, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--coding-cohort", type=Path)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--cap", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--margin", type=float, default=0.25)
    a = parser.parse_args()
    if min(a.count, a.cap, a.repeats) < 1 or not math.isfinite(a.margin) or a.margin < 0:
        parser.error("Use positive work sizes and a finite, nonnegative margin")
    bench(a)


if __name__ == "__main__":
    main()
