"""Score greedy traces in a disposable container with LiveCodeBench's tester."""

import argparse
import base64
import contextlib
import io
import json
import multiprocessing as mp
import pickle
import signal
import sys
import zlib
from pathlib import Path

from .data import write_json
from .lcb import digest, select_run


class PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Invalid class in a public test case archive: {module}.{name}")


def sample_for(row):
    direct = json.loads(row["public_test_cases"])
    packed = row["private_test_cases"]
    if not packed.lstrip().startswith("["):
        packed = PrimitiveUnpickler(io.BytesIO(zlib.decompress(base64.b64decode(packed)))).load()
    hidden = json.loads(packed)
    tests = direct + hidden
    if not direct or not hidden:
        raise ValueError("Expected public and private runtime test cases")
    return dict(input_output=json.dumps(dict(inputs=[c["input"] for c in tests],
                outputs=[c["output"] for c in tests], fn_name=json.loads(row["metadata"]).get("func_name")))), len(tests)


def extract_code(completion):
    # The generic instruct extraction used by the pinned LiveCodeBench evaluator.
    lines = completion.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[fences[-2]+1:fences[-1]]) if len(fences) >= 2 else ""


def _test(pipe, sample, code, expected):
    from lcb_runner.evaluation.testing_util import run_test

    # The official tester enables faulthandler, which needs a real file descriptor.
    with open("/dev/null", "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        verdicts, detail = run_test(sample, test=code, timeout=6)
    passed = sum(bool(item == True) for item in verdicts)  # NumPy scalar verdicts also occur.
    pipe.send(dict(passed=passed == expected, passed_tests=passed, tests=expected,
                   run_tests=len(verdicts), reason=detail.get("error_code")))


def _oom_kills():
    try:
        fields = dict(line.split() for line in Path("/sys/fs/cgroup/memory.events").read_text().splitlines())
        return int(fields["oom_kill"])
    except (OSError, ValueError, KeyError):
        return None


def grade(sample, code, count):
    if not code.strip():
        return dict(passed=False, tests=count, passed_tests=0, run_tests=0, reason="no_extracted_code")
    ctx = mp.get_context("fork")
    rx, tx = ctx.Pipe(duplex=False)
    job = ctx.Process(target=_test, args=(tx, sample, code, count))
    before = _oom_kills()
    job.start()
    tx.close()
    try:
        if rx.poll(25):
            try:
                return rx.recv()
            except EOFError:
                job.join(timeout=1)
                after = _oom_kills()
                if job.exitcode == -signal.SIGKILL and before is not None and after is not None and after > before:
                    return dict(passed=False, tests=count, passed_tests=0, run_tests=0, reason="judge_memory_limit")
                raise RuntimeError(f"Pinned test worker exited without reporting a result ({job.exitcode})") from None
        return dict(passed=False, tests=count, passed_tests=0, run_tests=0, reason="25s_judge_timeout")
    finally:
        rx.close()
        if job.is_alive():
            job.kill()
        job.join()


def smoke():
    sample = {"input_output": json.dumps({"inputs": ["2\n", "7\n"], "outputs": ["4\n", "14\n"], "fn_name": None})}
    for case, answer, expect in (("stdio-positive", "print(2*int(input()))", True), ("stdio-negative", "print(0)", False)):
        result = grade(sample, answer, 2)
        assert result["passed"] == expect, (case, result)
    sample = {"input_output": json.dumps({"inputs": ["3", "6"], "outputs": ["9", "36"], "fn_name": "square"})}
    assert grade(sample, "class Solution:\n    def square(self, x): return x*x\n", 2)["passed"]
    assert not extract_code("```python\nprint('incomplete')")
    print("Official runtime tester: stdio pass/fail and function-call pass verified")


def run(cohort, traces, out, length_check=False):
    manifest = json.loads((cohort / "cohort.json").read_text())
    cases_path = cohort / "judge-cases.json"
    if digest(cases_path) != manifest["judge_cases_sha256"]:
        raise ValueError("Judge data no longer matches the frozen cohort")
    rows = [json.loads(line) for line in traces.open()]
    cases = json.loads(cases_path.read_text())
    if cases.keys() != {row["id"] for row in manifest["items"]}:
        raise ValueError("The judge data and cohort IDs differ")
    items, modes, _ = select_run(manifest["items"], length_check)
    expected = {(item["id"], item["difficulty"], mode) for item in items for mode in modes}
    if len(rows) != len(expected) or {(r["id"], r["difficulty"], r["mode"]) for r in rows} != expected:
        raise ValueError("Scoring requires the complete paired trace")
    result, cached = [], {}
    for row in rows:
        key = row["id"]
        sample, n = sample_for(cases[key])
        grades = {}
        for name in ("completion", "deadline_completion"):
            code = extract_code(row[name])
            key_and_code = (key, code)
            if key_and_code not in cached:
                cached[key_and_code] = grade(sample, code, n)
            grades[name] = cached[key_and_code]
        result.append(dict(id=key, mode=row["mode"], difficulty=row["difficulty"], finish=row["finish"],
                           seconds=row["seconds"], tokens=len(row["tokens"]), deadline_tokens=row["deadline_tokens"],
                           changed=row["changed"], fixed_token=grades["completion"],
                           fixed_time=grades["deadline_completion"]))
        print(key, row["mode"], grades["completion"]["passed"], grades["deadline_completion"]["passed"], flush=True)
    write_json(out, result)


def main():
    from .reasoning_data import require_sandbox

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cohort", type=Path)
    p.add_argument("--traces", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--length-check", action="store_true")
    a = p.parse_args()
    if not a.smoke and not all((a.cohort, a.traces, a.out)):
        p.error("Scoring requires --cohort, --traces and --out")
    require_sandbox()
    sys.set_int_max_str_digits(50000)
    if a.smoke:
        smoke()
    else:
        run(a.cohort, a.traces, a.out, a.length_check)


if __name__ == "__main__":
    main()
