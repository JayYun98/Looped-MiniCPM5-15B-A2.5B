"""Build a mixed reasoning corpus from verified LeetCode function solutions."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .data import write_json
from .direct_data import UNSUITABLE
from .lcb import DATA_SHA256, digest, render
from .reasoning_data import FENCE, REVISION as CF_REVISION, TECHNICAL, reference_ok, require_sandbox

REPO = "newfacade/LeetCodeDataset"
REVISION = "215604aeed660029df7de2fea5a4d7b6ed476a08"
SHA256 = "ef7d64d34b092859607c1010bdd23540860a8cfff2ed7aeb0fe82e0ad524919b"
BASELINE_DATA = "55ba1235aa56aaf305749caffa04e4f3adddddb10ba211cbf1d8067b0e5d4ca8"
RECIPE = "loopedminicpm-interface-mix-v1"
ENTRY = re.compile(r"Solution\(\)\.([A-Za-z_]\w*)$")
DECLARED = re.compile(r"\bdef\s+([A-Za-z_]\w*)\(")


def rank(s):
    return hashlib.sha256(f"{RECIPE}:{s}".encode()).digest()


def words(text):
    return re.findall("[a-z]+|[0-9]+", text.casefold())


def shingles(text):
    w = words(text)
    return set(zip(*(w[i:] for i in range(5))))


def unpack_response(response):
    fences = list(FENCE.finditer(response))
    if len(fences) != 1:
        return "", ""
    block = fences[0]
    overview = response[:block.start()].strip()
    if not overview:
        overview = response[block.end():].strip()
    overview = re.sub(r"(?m)^\s*#{1,5} [^\n]+\n", "\n", overview).replace("`", "")
    parts = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", overview)]
    candidates = []
    for i in range(len(parts)):
        for end in range(i + 1, min(len(parts), i + 3) + 1):
            p = " ".join(parts[i:end]).strip()
            terms = {m.casefold() for m in TECHNICAL.findall(p)}
            if (170 <= len(p) <= 790 and len(terms) >= 2 and p.endswith((".", ":"))
                    and not re.search(r"(?i)\b(?:expected output|time constraints|I am not sure|sample input)\b", p)
                    and "<|" not in p):
                candidates.append((len(terms) * 3 - i, len(p), p))
    plan = max(candidates, default=(0, 0, ""))[2]
    return plan, block.group(1).strip()


def literal_tests(script, method_names, rid):
    tests = {}
    for stmt in ast.walk(ast.parse(script)):
        if not isinstance(stmt, ast.Assert) or not isinstance(stmt.test, ast.Compare):
            continue
        t = stmt.test
        if len(t.ops) != 1 or not isinstance(t.ops[0], ast.Eq) or not isinstance(t.left, ast.Call):
            continue
        call = t.left
        if not isinstance(call.func, ast.Name) or call.func.id != "candidate" or call.args:
            continue
        if {kw.arg for kw in call.keywords} != method_names:
            continue
        try:
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            expected = ast.literal_eval(t.comparators[0])
            # Stay with the JSON primitive/list contract. Do not silently
            # turn tuple assertions or sets into different expected values.
            def supported(value):
                return (type(value) in {str, int, float, bool, type(None)} or
                        (type(value) is list and all(supported(x) for x in value)))

            if not all(supported(x) for x in [*kwargs.values(), expected]):
                continue
            k = json.dumps(kwargs, sort_keys=True, allow_nan=False)
            if len(k.encode()) + len(json.dumps(expected, allow_nan=False).encode()) > 32768:
                continue
        except (ValueError, TypeError, RecursionError):
            continue
        if k in tests and tests[k][1] != expected:
            return []
        tests[k] = (kwargs, expected)
    by_size = sorted(tests, key=lambda k: (len(k), k))
    if len(by_size) > 16:
        by_size = by_size[:1] + sorted(by_size[1:-1], key=lambda k: rank(rid + k))[:14] + by_size[-1:]
    return [tests[k] for k in by_size]


def shortlist(a):
    if digest(a.raw) != SHA256 or digest(a.lcb) != DATA_SHA256:
        raise ValueError("Use both pinned datasets")
    old = []
    for line in a.lcb.open():
        row = json.loads(line)
        if row["platform"] == "leetcode":
            old.append((str(row["question_id"]), "-".join(words(row["question_title"])),
                        set(DECLARED.findall(row["starter_code"])), shingles(row["question_content"])))
    candidates, counts = [], Counter()
    ids = set()
    for line in a.raw.open():
        r = json.loads(line)
        counts["source_rows"] += 1
        rid, difficulty = r["task_id"], r["difficulty"].lower()
        if difficulty not in {"easy", "medium"} or not "2000" <= r["estimated_date"] < "2024-08-01" or rid in ids:
            continue
        entry = ENTRY.fullmatch(r["entry_point"])
        if not entry:
            continue
        name = entry[1]
        text, stub = r["problem_description"].strip(), r["starter_code"].strip()
        if not 200 <= len(text) <= 3000 or any(t in stub for t in ("TreeNode", "ListNode", "Node]", "Iterator")):
            continue
        plan, code = unpack_response(r["response"])
        if not plan or not 65 <= len(code) <= 1500 or UNSUITABLE.search(text + plan + code) or not reference_ok(code):
            continue
        methods = [item for cls in ast.parse(code).body if isinstance(cls, ast.ClassDef) and cls.name == "Solution"
                   for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == name]
        if len(methods) != 1:
            continue
        args = methods[0].args
        if (not args.args or args.args[0].arg != "self" or args.posonlyargs or args.kwonlyargs
                or args.defaults or args.vararg or args.kwarg):
            continue
        method_names = {n.arg for n in args.args[1:]}
        try:
            declared = ast.parse(stub + "\n        pass").body[-1].body[-1].args
            if [n.arg for n in declared.args] != [n.arg for n in args.args]:
                continue
            tests = literal_tests(r["test"], method_names, rid)
        except (AttributeError, SyntaxError, RecursionError):
            continue
        if len(tests) < 8:
            continue
        counts["eligible_literal"] += 1
        sh = shingles(text)
        for question_id, slug, names, reference in old:
            overlap = len(sh & reference)
            if (str(r["question_id"]) == question_id or rid == slug or name in names or
                    (overlap >= 15 and overlap >= .65 * min(len(sh), len(reference)))):
                counts["lcb_overlap"] += 1
                break
        else:
            ids.add(rid)
            candidates.append(dict(id=f"lcd/train/{rid}", difficulty=difficulty, method=name,
                                   prompt=render(dict(question_content=text, starter_code=stub)), reason=plan,
                                   code=code, tests=tests, date=r["estimated_date"]))
    chosen = []
    for difficulty, quota in (("easy", 72), ("medium", 180)):
        rows = sorted((r for r in candidates if r["difficulty"] == difficulty), key=lambda r: rank(r["id"]))
        counts[f"available_{difficulty}"] = len(rows)
        chosen.extend(rows[:quota])
    write_json(a.out, dict(repo=REPO, revision=REVISION, source_sha256=SHA256, lcb_sha256=DATA_SHA256,
                           candidates=chosen, counts=dict(counts)))
    print("FUNCTION_CANDIDATES", len(chosen), dict(counts), flush=True)


CALL_RUNNER = """
import json, sys, math, collections, functools, heapq, bisect, itertools
from typing import *
from collections import *
from itertools import *
from functools import *
from heapq import *
from bisect import *
from math import *

row = json.load(sys.stdin)
solution = globals().copy()
exec(row['code'], solution)
for args, expected in row['tests']:
    actual = getattr(solution['Solution'](), row['method'])(**args)
    if actual != expected:
        sys.exit(3)
"""


def judge(a):
    import resource
    import subprocess as sp
    import sys
    from concurrent.futures import ThreadPoolExecutor

    require_sandbox()
    resource.setrlimit(resource.RLIMIT_FSIZE, (262144, 262144))
    source = json.loads(a.input.read_text())

    def run(row):
        if not reference_ok(row["code"]):
            raise ValueError("Unsafe solution in judge input")
        try:
            r = sp.run([sys.executable, "-I", "-c", CALL_RUNNER],
                       input=json.dumps({k: row[k] for k in ("code", "method", "tests")}).encode(),
                       stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=2.0)
        except sp.TimeoutExpired:
            return row["id"], "timeout"
        return row["id"], "passed" if r.returncode == 0 else "mismatch" if r.returncode == 3 else "error"

    with ThreadPoolExecutor(max_workers=4) as pool:
        verdicts = dict(pool.map(run, source["candidates"]))
    print(json.dumps(dict(input_sha256=digest(a.input), verdicts=verdicts)))
    print("FUNCTION_JUDGE", dict(Counter(verdicts.values())), file=sys.stderr, flush=True)


def build(a):
    from mlx_lm.utils import load_config, load_tokenizer

    from .model import BASE_REVISION
    from .reasoning import MAX_SEQ, encoding

    candidates = json.loads(a.candidates.read_text())
    verdicts = json.loads(a.judge.read_text())
    control = json.loads(a.control.read_text())
    if ((candidates["repo"], candidates["revision"], candidates["source_sha256"]) != (REPO, REVISION, SHA256)
            or digest(a.control) != BASELINE_DATA or (a.target / ".upstream-revision").read_text().strip() != BASE_REVISION
            or digest(a.candidates) != verdicts["input_sha256"]):
        raise ValueError("Corpus or tokenizer identity mismatch")
    by_id = {r["id"]: r for r in candidates["candidates"]}
    if len(by_id) != len(candidates["candidates"]) or by_id.keys() != verdicts["verdicts"].keys():
        raise ValueError("Expected one reference verdict per candidate")
    tokenizer = load_tokenizer(a.target, eos_token_ids=load_config(a.target).get("eos_token_id"))
    accepted = {"easy": [], "medium": []}
    for row in by_id.values():
        if verdicts["verdicts"][row["id"]] == "passed":
            enc = encoding(tokenizer, dict(row, group=row["difficulty"]))
            if enc is not None:
                accepted[row["difficulty"]].append(dict(enc, interface="function"))
    fn, fn_val = [], []
    for difficulty, train_n, val_n in (("easy", 10, 2), ("medium", 30, 6)):
        rows = accepted[difficulty]
        if len(rows) < train_n + val_n:
            raise ValueError(f"Verified and tokenized {difficulty} shortage: {len(rows)}")
        fn.extend(rows[val_n:val_n + train_n])
        fn_val.extend(rows[:val_n])
    fn.sort(key=lambda x: rank("schedule:" + x["id"]))
    train = [dict(base, interface="stdio") if i % 2 == 0 else fn[i // 2]
             for i, base in enumerate(control["train"][:80])]
    val = [dict(r, interface="stdio") for r in control["validation"]] + fn_val
    if len(train) != 80 or len(val) != 24 or len({r["id"] for r in train + val}) != 104:
        raise ValueError("Unexpected split or duplicate task")
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / "examples.json", dict(
        recipe=RECIPE, source_revision=CF_REVISION, base_revision=BASE_REVISION, max_seq=MAX_SEQ,
        train=train, validation=val, control_data_sha256=digest(a.control),
        function_source=dict(repo=REPO, revision=REVISION, sha256=SHA256),
        function_candidates_sha256=digest(a.candidates), function_judge_sha256=digest(a.judge),
    ))
    write_json(a.out / "selection.json", dict(
        available={k: len(v) for k, v in accepted.items()},
        train=[r["id"] for r in train], validation=[r["id"] for r in val],
        tested_function_cases={r["id"]: len(by_id[r["id"]]["tests"]) for r in fn + fn_val},
        data_sha256=digest(a.out / "examples.json"),
    ))
    print("MIX", [len(v) for v in accepted.values()], len(train), len(val), digest(a.out / "examples.json"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn, options in (
        ("shortlist", shortlist, ("raw", "lcb", "out")),
        ("judge", judge, ("input",)),
        ("build", build, ("candidates", "judge", "control", "target", "out")),
    ):
        cmd = sub.add_parser(name)
        for option in options:
            cmd.add_argument("--" + option, type=Path, required=True)
        cmd.set_defaults(run=fn)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
