"""Collect same-plan passing and failing MiniCPM programs for R4."""

import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

from .data import write_json
from .direct_data import UNSUITABLE
from .lcb import digest
from .lcb_judge import extract_code
from .reasoning_data import reference_ok, require_sandbox

KEY = "loopedminicpm-outcome-r4"
MIXED_CORPUS = "fac3cbc6b028c16a591e9e9f41369039a0e7df213d0fbda9fd630a09dba5c514"
PARENT = "fc78568d9c887ed12e51c61ccc10835ebdc623bbf6c5d09c5067a94286a38d34"
MAX_CODE = 320
SPLITS = {"train": {"easy": 8, "medium": 40}, "validation": {"easy": 3, "medium": 13}}


def order(scope, key):
    return hashlib.sha256(f"{KEY}:{scope}:{key}".encode()).digest()


def mixed(path):
    if digest(path) != MIXED_CORPUS:
        raise ValueError("Use the exact R3 data and exclusions")
    return json.loads(path.read_text())


def collect(a):
    from .experiment import settings
    from .loopcd import generate
    from .model import pinned_base_weights
    from .reasoning import SEED, applied, encoding, load, restore

    previous = mixed(a.mixed)
    used = {r["id"] for split in ("train", "validation") for r in previous[split]}
    if (digest(a.source), digest(a.reference)) != (previous["function_candidates_sha256"], previous["function_judge_sha256"]):
        raise ValueError("Use the R3 source and reference verdicts")
    source = json.loads(a.source.read_text())["candidates"]
    reference = json.loads(a.reference.read_text())
    if reference["input_sha256"] != digest(a.source) or len(source) != len(reference["verdicts"]):
        raise ValueError("Incomplete source verdicts")
    settings(SEED)
    pinned_base_weights(a.target)
    target, tok = load(a.target, a.adapter)
    overlay, cfg = restore(target, a.adapter, a.parent, 2)
    if (cfg["weights_sha256"], cfg["data_sha256"], cfg["site"], cfg["step"]) != (PARENT, MIXED_CORPUS, "exit", 80):
        raise ValueError("Use the fixed R3 parent")
    available = {group: [] for group in SPLITS["train"]}
    for row in source:
        if row["id"] in used or reference["verdicts"][row["id"]] != "passed":
            continue
        encoded = encoding(tok, dict(row, group=row["difficulty"]))
        if encoded:
            available[row["difficulty"]].append((row, encoded))
    for group, rows in available.items():
        rows.sort(key=lambda pair: order("select", pair[0]["id"]))
        if len(rows) < sum(count[group] for count in SPLITS.values()):
            raise ValueError(f"Tokenized task shortfall: {group}")
    selected = []
    for split, groups in SPLITS.items():
        for group, count in groups.items():
            selected.extend((split, row, encoded) for row, encoded in available[group][:count])
            del available[group][:count]
    selected.sort(key=lambda triple: order("generate", triple[1]["id"]))
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / "manifest.json", dict(key=KEY, parent=PARENT, mixed=MIXED_CORPUS,
               source_sha256=digest(a.source), reference_sha256=digest(a.reference), max_code=MAX_CODE,
               items=[dict(id=row["id"], split=split, difficulty=row["difficulty"]) for split, row, _ in selected]))
    with applied(target, overlay.freeze()), (a.out / "generations.jsonl").open("x", buffering=1) as f:
        for index, (split, row, enc) in enumerate(selected, 1):
            boundary = enc["boundary"] + enc["reasoning_tokens"]
            trace = generate(target, enc["ids"][:boundary], tok.eos_token_ids, MAX_CODE)
            completion = tok.decode(trace["tokens"], skip_special_tokens=True)
            f.write(json.dumps(dict(id=row["id"], split=split, completion=completion, **trace)) + "\n")
            print("OUTCOME_GENERATION", index, len(selected), row["difficulty"], len(trace["tokens"]),
                  trace["finish"], round(trace["seconds"], 2), flush=True)


def unpack_pool(source_path, collection):
    manifest = json.loads((collection / "manifest.json").read_text())
    rows = [json.loads(line) for line in (collection / "generations.jsonl").open()]
    source = json.loads(source_path.read_text())["candidates"]
    by_id = {row["id"]: row for row in source}
    if (manifest["key"], manifest["source_sha256"], manifest["parent"], manifest["mixed"], manifest["max_code"]) != (
        KEY, digest(source_path), PARENT, MIXED_CORPUS, MAX_CODE
    ) or [(r["id"], r["split"]) for r in rows] != [(r["id"], r["split"]) for r in manifest["items"]]:
        raise ValueError("Need the complete frozen collection")
    if len({r["id"] for r in rows}) != len(rows) or any(
        Counter(by_id[r["id"]]["difficulty"] for r in rows if r["split"] == split) != counts
        for split, counts in SPLITS.items()
    ):
        raise ValueError("Candidate split or difficulty mismatch")
    return rows, by_id


def has_entry(code, method):
    if not code or not reference_ok(code) or UNSUITABLE.search(code):
        return False
    try:
        tree = ast.parse(code)
        compile(tree, "<submission>", "exec")
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(cls, ast.ClassDef) and cls.name == "Solution" and
               any(isinstance(f, ast.FunctionDef) and f.name == method for f in cls.body) for cls in tree.body)


def judge(a):
    import resource
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor

    from .reasoning_mix_data import CALL_RUNNER

    require_sandbox()
    rows, source = unpack_pool(a.source, a.collection)
    resource.setrlimit(resource.RLIMIT_FSIZE, (262144, 262144))

    def run(row):
        rid = row["id"]
        task = source[rid]
        code = extract_code(row["completion"])
        if not has_entry(code, task["method"]):
            return rid, "no_valid_entry"
        try:
            result = subprocess.run([sys.executable, "-I", "-c", CALL_RUNNER],
                                    input=json.dumps(dict(code=code, method=task["method"], tests=task["tests"])).encode(),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0)
        except subprocess.TimeoutExpired:
            return rid, "timeout"
        return rid, {0: "passed", 3: "mismatch", 1: "runtime"}.get(result.returncode, "worker_failed")

    with ThreadPoolExecutor(max_workers=4) as pool:
        verdicts = dict(pool.map(run, rows))
    print(json.dumps(dict(source_sha256=digest(a.source), manifest_sha256=digest(a.collection / "manifest.json"),
                          generations_sha256=digest(a.collection / "generations.jsonl"), verdicts=verdicts)))
    print("OUTCOME_VERDICTS", dict(Counter(verdicts.values())), file=sys.stderr, flush=True)


def build(a):
    from mlx_lm.utils import load_config, load_tokenizer

    from .model import BASE_REVISION
    from .reasoning import MAX_SEQ, encoding

    previous = mixed(a.mixed)
    rows, source = unpack_pool(a.source, a.collection)
    receipt = json.loads(a.receipt.read_text())
    if (receipt["source_sha256"], receipt["manifest_sha256"], receipt["generations_sha256"]) != (
        previous["function_candidates_sha256"], digest(a.collection / "manifest.json"),
        digest(a.collection / "generations.jsonl")
    ) or receipt["verdicts"].keys() != {row["id"] for row in rows}:
        raise ValueError("Require matching isolated judge receipt")
    if (a.target / ".upstream-revision").read_text().strip() != BASE_REVISION:
        raise ValueError("Use the pinned tokenizer")
    tokenizer = load_tokenizer(a.target, eos_token_ids=load_config(a.target).get("eos_token_id"))
    paired = {split: [] for split in SPLITS}
    counts = {split: Counter() for split in SPLITS}
    used = {r["id"] for split in SPLITS for r in previous[split]}
    for row in rows:
        rid, split = row["id"], row["split"]
        task = source[rid]
        if rid in used:
            raise ValueError("The collection overlaps the R3 split")
        label = receipt["verdicts"][rid]
        counts[split][label] += 1
        if label != "mismatch":
            continue
        neg = extract_code(row["completion"])
        if not has_entry(neg, task["method"]):
            raise ValueError("The rejected program has no compilable entry point")
        positive = encoding(tokenizer, dict(task, group=task["difficulty"]))
        rejected = encoding(tokenizer, dict(task, group=task["difficulty"], code=neg))
        if positive is None or rejected is None:
            counts[split]["pair_token_limits"] += 1
            continue
        n = positive["boundary"] + positive["reasoning_tokens"]
        if (positive["boundary"], positive["reasoning_tokens"], positive["ids"][:n]) != (
            rejected["boundary"], rejected["reasoning_tokens"], rejected["ids"][:n]
        ) or positive["ids"][n:] == rejected["ids"][n:]:
            raise ValueError("Pair does not change only the answer after the plan")
        paired[split].append(dict(chosen=positive, rejected=rejected["ids"], verdict=label, cases=len(task["tests"])))
    # Replay the same fixed pre-existing standard-input positives in both arms.
    recall = [r for r in previous["train"] if r["interface"] == "stdio"]
    recall.sort(key=lambda r: order("replay", r["id"]))
    for split, batch in paired.items():
        batch.sort(key=lambda r: order(f"schedule:{split}", r["chosen"]["id"]))
    counts = {split: dict(c, paired=len(paired[split])) for split, c in counts.items()}
    write_json(a.out, dict(key=KEY, parent=PARENT, mixed=MIXED_CORPUS, base_revision=BASE_REVISION, max_seq=MAX_SEQ,
               judge_sha256=digest(a.receipt), counts=counts, **paired, replay=recall[:len(paired["train"]) // 2]))
    print("OUTCOME_PAIRS", counts, digest(a.out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for run, args in ((collect, ("mixed", "source", "reference", "target", "adapter", "parent", "out")),
                      (judge, ("source", "collection")),
                      (build, ("mixed", "source", "collection", "receipt", "target", "out"))):
        p = sub.add_parser(run.__name__)
        for name in args:
            p.add_argument("--" + name, type=Path, required=True)
        p.set_defaults(run=run)
    a = parser.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
