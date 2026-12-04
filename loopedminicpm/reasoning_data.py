"""Prepare compact, execution-screened reasoning and solution pairs from CodeForces-CoTs."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .data import write_json
from .direct_data import UNSUITABLE, safe_reference
from .lcb import digest, render

REPO = "open-r1/codeforces-cots"
REVISION = "39ac85c150806230473c70ad72c31f6232fe3f41"
SUBSET = "solutions_py_decontaminated"
COLS = ("id", "aliases", "index", "contest_start_year", "description", "input_format",
        "output_format", "interaction_format", "generation", "finish_reason",
        "problem_type", "public_tests", "private_tests")
FENCE = re.compile(r"```(?:python(?:3)?|py)\s*\n(.*?)```", re.S | re.I)
TECHNICAL = re.compile(
    r"\b(?:array|sort|greedy|compute|iterate|sum|count|frequency|prefix|suffix|maximum|minimum|"
    r"divis\w*|modulo|binary search|condition|subsequence|subarray|complexity|invariant|"
    r"dynamic programming|recurrence|interval|graph|edge|vertex|node|distance|queue|stack|"
    r"heap|permutation|position|parity|formula|factor|loop|segment|index|indices|difference)\b", re.I)
NOISE = re.compile(
    r"\b(?:I|we can test|sample|for example|expected output|wait|maybe|not sure|should work|"
    r"not feasible|will fail|could fail|wrong|mistake|time constraints|need to think|"
    r"code is (?:as follows|below)|final code|let.s test|let.s check|pseudocode)\b", re.I)
IMPORTS = {"sys", "math", "itertools", "functools", "collections", "heapq", "bisect",
           "operator", "typing", "string", "array", "statistics", "decimal", "fractions", "re"}


def rank(s):
    return hashlib.sha256(("minicpm-reasoning-r1:" + s).encode()).digest()


def short_reasoning(text):
    # Most generations put only a code fence after </think>. Extract a complete
    # algorithm paragraph (or two adjacent ones) from the tail of that same trace.
    text = re.sub(r"```.*?```", "\n\n", text[-9500:], flags=re.S)
    parts = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    candidates = []
    for i, p in enumerate(parts):
        for value in (p, f"{parts[i-1]} {p}" if i and len(parts[i-1]) >= 110 else ""):
            terms = {m.lower() for m in TECHNICAL.findall(value)}
            if (180 <= len(value) <= 730 and len(terms) >= 3 and value[0].isupper()
                    and value.endswith((".", ";")) and not NOISE.search(value)
                    and not any(t in value for t in ("`", "<", ">>>", "#include", "</", "    "))):
                candidates.append((i / max(len(parts), 1) + min(len(terms), 7) * .18, value))
    return max(candidates, default=(0, ""))[1]


def reference_ok(code):
    if not safe_reference(code):
        return False
    for node in ast.walk(ast.parse(code)):
        modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                   else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        if any(m.split(".")[0] not in IMPORTS for m in modules):
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return True


def sampled_tests(tests, limit, key):
    xs, ys = (tests or {}).get("input") or [], (tests or {}).get("output") or []
    if len(xs) != len(ys):
        return []
    rows = {x: y for x, y in zip(xs, ys, strict=True) if isinstance(x, str)
            and isinstance(y, str) and x.strip() and y.strip()
            and len(x.encode()) <= 65536 and len(y.encode()) <= 65536}
    if len(rows) <= limit:
        return list(rows.items())
    ordered = sorted(rows, key=lambda x: (len(x), rank(x)))
    # Together include short, long, and uniformly ranked inputs.
    picked = [ordered[0], ordered[-1]]
    picked += sorted(ordered[1:-1], key=lambda x: rank(key + x))[:limit - 2]
    return [(x, rows[x]) for x in picked]


def shortlist(a):
    import pyarrow.parquet as pq

    source = json.loads(a.source.read_text())
    files = source["files"]
    if (source["repo"], source["revision"], len(files)) != (REPO, REVISION, 3):
        raise ValueError("Unexpected CodeForces-CoTs revision or subset")
    result, counts = [], Counter()
    for name, meta in sorted(files.items()):
        path = a.shards / name
        if path.parent.name != SUBSET or digest(path) != meta["sha256"]:
            raise ValueError("Source shard checksum mismatch")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=COLS):
            for r in batch.to_pylist():
                counts["rows"] += 1
                if (r["problem_type"] != "diff" or r["interaction_format"] or r["finish_reason"] != "stop"
                        or not 2000 <= r["contest_start_year"] <= 2023):
                    continue
                counts["fixed_output_pre_2024"] += 1
                q = "\n\n".join(t.strip() for t in (r["description"], r["input_format"],
                                                       r["output_format"]) if t and t.strip())
                if not 160 <= len(q) <= 2900 or UNSUITABLE.search(q):
                    continue
                thinking, close, final = (r["generation"] or "").partition("</think>")
                blocks = FENCE.findall(final)
                if not close or len(blocks) != 1:
                    continue
                code = blocks[0].strip()
                reason = short_reasoning(thinking)
                if not reason or not 35 <= len(code) <= 1250 or UNSUITABLE.search(reason + code) or not reference_ok(code):
                    continue
                counts["with_short_reason_and_code"] += 1
                rid = r["id"]
                public = sampled_tests(r["public_tests"], 3, rid)
                private = [(x, y) for x, y in sampled_tests(r["private_tests"], 10, rid)
                           if x not in {p[0] for p in public}]
                if not public or len(private) < 4:
                    continue
                counts["with_public_and_private"] += 1
                result.append(dict(id=f"codeforces/{rid}", aliases=sorted({rid, *(r["aliases"] or [])}),
                                   question_hash=hashlib.sha256(" ".join(re.findall(r"\w+", q.casefold())).encode()).hexdigest(),
                                   group="early" if r["index"][:1] in {"A", "B"} else "later",
                                   prompt=render(dict(question_content=q, starter_code="")),
                                   reason=reason, code=code, public=public, private=private))
    selected, ids, questions = [], set(), set()
    groups = [iter(sorted((r for r in result if r["group"] == group), key=lambda r: rank(r["id"])))
              for group in ("early", "later")]
    while len(selected) < a.limit:
        remaining = False
        for group in groups:
            for r in group:
                if not (ids.intersection(r["aliases"]) or r["question_hash"] in questions):
                    selected.append(r)
                    ids.update(r["aliases"])
                    questions.add(r["question_hash"])
                    remaining = True
                    break
            if len(selected) == a.limit:
                break
        if not remaining:
            break
    write_json(a.out, dict(schema=1, source=source, candidates=selected, filter_counts=dict(counts)))
    print("SHORTLIST", dict(counts), dict(Counter(r["group"] for r in selected)), flush=True)


def require_sandbox():
    import os
    import sys

    # Refuse accidental host execution before loading any of the submissions.
    error = "Use the read-only, networkless Docker judge from REASONING_REPRO.md"
    if sys.platform != "linux" or os.geteuid() != 65534 or not os.statvfs("/").f_flag & os.ST_RDONLY:
        raise SystemExit(error)
    net = Path("/sys/class/net")
    if any(p.name != "lo" and int((p / "flags").read_text(), 16) & 1 for p in net.iterdir() if p.is_dir()):
        raise SystemExit(error)
    status = dict(s.split(":", 1) for s in Path("/proc/self/status").read_text().splitlines() if ":" in s)
    if status["NoNewPrivs"].strip() != "1" or int(status["CapEff"], 16) != 0:
        raise SystemExit(error)


def judge(a):
    import resource
    import subprocess as sp
    import sys
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    require_sandbox()

    def check(row):
        if not reference_ok(row["code"]):
            raise ValueError("Invalid reference reached the judge")
        for bucket in ("public", "private"):
            for x, y in row[bucket]:
                with tempfile.TemporaryFile() as stdout:
                    try:
                        proc = sp.run([sys.executable, "-I", "-c", row["code"]],
                                      input=x.encode(), stdout=stdout, stderr=sp.DEVNULL, timeout=1.5)
                    except sp.TimeoutExpired:
                        return row["id"], "timeout"
                    stdout.seek(0)
                    if proc.returncode or stdout.read().split() != y.encode().split():
                        return row["id"], "failed"
        return row["id"], "passed"

    resource.setrlimit(resource.RLIMIT_FSIZE, (262144, 262144))
    corpus = json.loads(a.input.read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(check, corpus["candidates"]))
    json.dump(dict(input_sha256=digest(a.input), results=dict(result)), sys.stdout)
    print(file=sys.stdout)
    print("REFERENCE_JUDGE", dict(Counter(s for _, s in result)), file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("shortlist")
    for name in ("source", "shards", "out"):
        s.add_argument("--" + name, type=Path, required=True)
    s.add_argument("--limit", type=int, default=600)
    j = sub.add_parser("judge")
    j.add_argument("--input", type=Path, required=True)
    a = p.parse_args()
    {"shortlist": shortlist, "judge": judge}[a.command](a)


if __name__ == "__main__":
    main()
