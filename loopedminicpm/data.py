"""Prepare deterministic train, calibration and test banks from pinned public splits."""

import argparse
import json
import random
from pathlib import Path

GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "MIT")
MBPP = ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "CC-BY-4.0")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _bank(root, dataset, subset, split, seed):
    import pyarrow.parquet as pq

    file = root / dataset / subset / f"{split}-00000-of-00001.parquet"
    rows = []
    for index, row in enumerate(pq.read_table(file).to_pylist()):
        if dataset == "gsm8k":
            prompt = row["question"] + "\nShow your work and give the final number on a line starting with ####."
            completion = row["answer"]
            answer = completion.rsplit("####", 1)[1].strip()
            sample_id = index
        else:
            prompt = f"{row['prompt']}\nReturn only Python code. Example test: {row['test_list'][0]}"
            completion, answer, sample_id = row["code"], None, row["task_id"]
        rows.append(dict(id=f"{dataset}/{split}/{sample_id}", dataset=dataset, prompt=prompt, completion=completion, answer=answer))
    random.Random(seed).shuffle(rows)
    return rows


def prepare(root, out, seed=381):
    root, out = Path(root), Path(out)
    for slug, (_, revision, _) in [("gsm8k", GSM8K), ("mbpp", MBPP)]:
        if (root / slug / ".upstream-revision").read_text().strip() != revision:
            raise ValueError(f"Unexpected revision for {slug}")
    g = _bank(root, "gsm8k", "main", "train", seed)
    m = _bank(root, "mbpp", "sanitized", "train", seed + 1)
    result = {
        "seed": seed,
        "datasets": [dict(id=d, revision=r, license=l) for d, r, l in (GSM8K, MBPP)],
        "train": g[:160] + m[:88],
        "calibration": g[160:256] + m[88:],
        "test": _bank(root, "gsm8k", "main", "test", seed + 2)[:32] + _bank(root, "mbpp", "sanitized", "test", seed + 3)[:32],
    }
    ids = [row["id"] for split in ("train", "calibration", "test") for row in result[split]]
    if len(ids) != len(set(ids)):
        raise ValueError("Data partitions overlap")
    partitions = [{(row["dataset"], row["prompt"]) for row in result[name]} for name in ("train", "calibration", "test")]
    if any(left & right for i, left in enumerate(partitions) for right in partitions[i + 1:]):
        raise ValueError("Identical prompts appear in more than one data partition")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    print({split: len(result[split]) for split in ("train", "calibration", "test")})


def render_prompt(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def prompt_ids(tokenizer, prompt):
    return tokenizer.encode(render_prompt(tokenizer, prompt), add_special_tokens=False)


def supervised_ids(tokenizer, row):
    prefix = prompt_ids(tokenizer, row["prompt"])
    # The reasoning-free template already ends with the empty <think> turn prefix.
    answer = tokenizer.encode(row["completion"].lstrip() + "<|im_end|>\n", add_special_tokens=False)
    return prefix + answer, len(prefix)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=381)
    a = p.parse_args()
    prepare(a.source, a.out, a.seed)


if __name__ == "__main__":
    main()
