"""Select short APPS direct-code examples and screen their references in offline Docker."""

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from .lcb import digest, render

APPS_REV = "4e6e3a80cd104a48bf29c51eae491bbb4d9b33fc"
APPS_SHA = "45e82ef22ed8e7c0c04d881a21b923e9dd233157896b0b8d5b3493e887499cae"
UNSUITABLE = re.compile(r"\b(?:malware|keylog\w*|ransomware|buffer overflow|vulnerability|port scan|"
                       r"reverse shell|denial of service|brute.force (?:a |the )?password)\b", re.I)
BLOCKED_MODULES = {"os", "sysconfig", "ctypes", "subprocess", "socket", "urllib", "pathlib", "importlib"}


def safe_reference(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [name.name for name in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            modules = []
        if any(name.split(".")[0] in BLOCKED_MODULES for name in modules):
            return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {
            "open", "eval", "exec", "compile", "__import__",
        }:
            return False
    return True


def example_rows(raw):
    if digest(raw) != APPS_SHA:
        raise ValueError("Use the pinned APPS train.jsonl")
    by_kind = {"function": [], "stdio": []}
    seen = set()
    with raw.open() as src:
        for line in src:
            row = json.loads(line)
            text = row["question"].strip()
            if not 90 <= len(text) <= 2600 or UNSUITABLE.search(text):
                continue
            normalized = " ".join(re.findall(r"\w+", text.casefold()))
            if normalized in seen:
                continue
            seen.add(normalized)
            try:
                sample = json.loads(row["input_output"] or "{}")
            except ValueError:
                continue
            inputs, outputs, fn = sample.get("inputs", []), sample.get("outputs", []), sample.get("fn_name")
            if len(inputs) < 3 or len(inputs) != len(outputs) or bool(fn) != bool(row["starter_code"].strip()):
                continue
            codes = [str(c).strip() for c in json.loads(row["solutions"] or "[]")]
            refs = [code for code in sorted(set(codes), key=lambda c: (len(c), c))
                    if 30 <= len(code) <= 1100 and "```" not in code and safe_reference(code)]
            if not refs:
                continue
            question = render(dict(question_content=text, starter_code=row["starter_code"]))
            ids = sorted({round(i * (len(inputs) - 1) / 5) for i in range(6)})
            xs, ys = [inputs[i] for i in ids], [outputs[i] for i in ids]
            if fn:
                # APPS stores argument vectors and a singleton reference list. LCB
                # takes newline-separated JSON arguments and one serialized result.
                if any(not isinstance(x, list) or not x for x in xs) or any(
                    not isinstance(y, list) or len(y) != 1 for y in ys
                ):
                    continue
                xs = ["\n".join(json.dumps(arg) for arg in x) for x in xs]
                ys = [json.dumps(y[0]) for y in ys]
            tests = dict(inputs=xs, outputs=ys, fn_name=fn)
            key = "function" if fn else "stdio"
            by_kind[key].append((f"apps/train/{row['id']}", question, refs[:2], tests))
    for rows in by_kind.values():
        rows.sort(key=lambda x: hashlib.sha256(f"minicpm-direct-r1:{x[0]}".encode()).digest())
    return by_kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--each", type=int, default=96, help="Accepted training rows per test interface")
    parser.add_argument("--validation-each", type=int, default=12)
    a = parser.parse_args()
    if min(a.each, a.validation_each) < 1:
        parser.error("Positive split sizes are required")
    from .reasoning_data import require_sandbox

    require_sandbox()
    from .lcb_judge import grade
    from lcb_runner.evaluation.testing_util import run_test as _  # Preload NumPy before forking.

    sys.set_int_max_str_digits(50000)
    accepted, validation, counts = [], [], Counter()
    for kind, rows in example_rows(a.raw).items():
        selected = []
        for key, prompt, references, tests in rows:
            counts[f"{kind}_screened"] += 1
            for code in references:
                counts["programs_checked"] += 1
                try:
                    ok = grade(dict(input_output=json.dumps(tests)), code, len(tests["inputs"]))["passed"]
                except RuntimeError:
                    counts["grader_worker_exit"] += 1
                    continue
                if ok:
                    selected.append(dict(id=key, prompt=prompt, completion=f"```python\n{code}\n```",
                                         interface=kind, screened_tests=len(tests["inputs"])))
                    break
            if len(selected) and len(selected) % 32 == 0 and key == selected[-1]["id"]:
                print(f"{kind}: {len(selected)} references passed", file=sys.stderr, flush=True)
            if len(selected) == a.each + a.validation_each:
                break
        if len(selected) != a.each + a.validation_each:
            raise ValueError(f"Shortfall for {kind}: {len(selected)} accepted")
        accepted.extend(selected[a.validation_each:])
        validation.extend(selected[:a.validation_each])
    print(json.dumps(dict(revision=APPS_REV, raw_sha256=APPS_SHA, train=accepted, validation=validation,
                          screening=dict(counts)), ensure_ascii=False))


if __name__ == "__main__":
    main()
