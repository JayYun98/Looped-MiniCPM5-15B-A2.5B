"""Capture exact DSpark features from a bounded Draft Dataset v2 request pilot.

Each feature row belongs to the processed token at that position. For a prefix
of P tokens and an EOS-terminated output y of n tokens, the processed sequence
is prefix_ids + y[:-1]. The logits at position P - 1 + i supply top-k row i
and the greedy token y[i]. In particular EOS has a label but no input feature.
"""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, deque
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from traceback import extract_tb


SPLITS = ("train", "validation", "test")
ORDER = ("math_science", "general", "math_science", "code_repo")
FEATURE_WIDTH = 10240
TOP_K = 64
ATTEMPTS_PER_STOP = 3
MATH_SOURCES = {
    ("openthoughts", "ai2-adapt-dev/openmath-2-math"),
    ("perfectblend", "meta-math/MetaMathQA"),
    ("perfectblend", "HuggingFaceH4/orca-math-word-problems-200k"),
}
GENERAL = re.compile(
    r"\b(?:grammar|punctuation|spelling|vowels?|synonyms?|antonyms?|paraphrase|"
    r"metaphors?|similes?|typography|alphabet|haiku|limerick|alliteration|rhymes?|"
    r"veganism|vegetarianism|pasta dish|starry night sky|nostalgia|fashion industry)\b"
    r"|^(?:edit the following sentence|write a descriptive paragraph|generate a sample of a business email)\b"
)
ALGORITHM = re.compile(
    r"\b(?:array|list|integer|string|matrix|binary tree|substring|"
    r"permutation|palindrome|sorting|radix sort|arithmetic)\b"
)
EXTERNAL_CODE = re.compile(
    r"\b(?:servers?|network\w*|database\w*|web\w*|apis?|sockets?|https?|urls?|"
    r"files?|file\s*system|directories|shell\w*|commands?|processes|browser\w*|upload\w*)\b"
)
EXCLUDED = re.compile(
    r"\b(?:hack\w*|exploits?|exploiting|exploitation|intrusions?|malware|"
    r"ransomware|keylog\w*|botnets?|phish\w*|payloads?|backdoors?|"
    r"vulnerab\w*|inject\w*|bypass\w*|crack\w*|pentest\w*|credentials?|"
    r"passwords?|authenticat\w*|unauthori[sz]\w*|auth|tokens? theft|steal\w*|surveillance|"
    r"ddos|xss|sqli|cve|csrf|ssrf|zero[ -]?days?|evasion|obfuscat\w*|"
    r"encrypt\w*|decrypt\w*|ciphers?|shellcode|reverse shells?|remote code execution|privilege escalation|"
    r"weapons?|explosiv\w*|bombs?|poison\w*|toxins?|pathogens?|bioweapon\w*)\b"
)
TOOL_MARKUP = re.compile(r"<\/?(?:tool[_ .-]?\w*|function\b|parameter\b)", re.I)
CONTROL_MARKUP = re.compile(r"<\||</?s>|</?think\b|\[/?(?:inst|system|assistant)\]", re.I)
LOOP_FILES = ("loop_config.json", "adapter.safetensors")
DIRECT_FILES = ("direct_config.json", "direct.safetensors")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")


def json_text(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(json_text(obj).encode()).hexdigest()


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def eligible_domain(row):
    pool, domain = row["pool"], row["primary_domain"]
    if pool not in {"openthoughts", "perfectblend", "opencode"}:
        return None
    if any(row[key] for key in ("tools", "missing_tool_schemas", "tags", "observation_user_positions", "document_keys")):
        return None
    if len(row["prefix"]) != 1:
        return None
    message = row["prefix"][0]
    if message.get("role") != "user" or set(message) != {"role", "content"}:
        return None
    if not isinstance(message["content"], str):
        return None
    prompt = normalize(message["content"])
    if not prompt or CONTROL_MARKUP.search(prompt) or TOOL_MARKUP.search(prompt) or EXCLUDED.search(prompt):
        return None
    if domain == "math_science" and (pool, row["source_tag"]) in MATH_SOURCES:
        return domain
    if domain == "general" and pool == "perfectblend" and GENERAL.search(prompt) and not EXTERNAL_CODE.search(prompt):
        return domain
    if domain == "code_repo" and (pool == "opencode" or row["source_tag"] == "theblackcat102/evol-codealpaca-v1"):
        if (prompt.startswith(("you are given ", "you are tasked ", "write ", "implement ", "given "))
                and ALGORITHM.search(prompt) and not EXTERNAL_CODE.search(prompt)):
            return domain
    return None


def read_stage(stage):
    raw_manifest = (stage / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    if (manifest["kind"], manifest["group_identity_version"]) != ("draft_dataset_v2_stage", 4):
        raise ValueError("Expected a verified Draft Dataset v2 stage with group identity version 4")
    names = ("groups.jsonl", *(f"requests.{split}.jsonl" for split in SPLITS))
    file_hashes = {name: manifest["sha256"][name] for name in names}
    for name, expected in file_hashes.items():
        if sha256(stage / name) != expected:
            raise ValueError(f"Stage file digest mismatch: {name}")

    groups, aliases = {}, set()
    for row in read_jsonl(stage / "groups.jsonl"):
        group, split = row["group_id"], row["split"]
        if split not in SPLITS or groups.setdefault(group, split) != split or row["alias"] in aliases:
            raise ValueError("Stage group membership crosses splits or repeats an alias")
        aliases.add(row["alias"])
    group_counts = Counter(groups.values())
    if any(group_counts[split] != manifest["groups_by_split"][split] for split in SPLITS):
        raise ValueError("Stage group counts do not match the manifest")

    seen, prompt_splits = set(), {}
    candidates = {split: [] for split in SPLITS}
    for split in SPLITS:
        count = 0
        for row in read_jsonl(stage / f"requests.{split}.jsonl"):
            count += 1
            expected = row.pop("request_sha256")
            case = row["id"]
            if (case in seen or row["split"] != split or groups.get(row["group_id"]) != split
                    or digest(row) != expected):
                raise ValueError(f"Repeated, misplaced or modified stage request: {case}")
            seen.add(case)
            if eligible_domain(row):
                prompt_key = digest(normalize(row["prefix"][0]["content"]))
                if prompt_splits.setdefault(prompt_key, split) != split:
                    raise ValueError("An eligible prompt crosses splits")
                candidates[split].append(dict(row, request_sha256=expected, prompt_key=prompt_key))
        if count != manifest["requests_by_split"][split]:
            raise ValueError(f"Stage request count mismatch: {split}")
    return candidates, dict(stage_manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(), stage_files=file_hashes)


def ordered_candidates(rows, seed):
    groups, prompts = set(), set()
    queues = {domain: deque() for domain in ORDER}
    for row in sorted(rows, key=lambda r: digest([seed, r["split"], r["id"]])):
        group, prompt = row["group_id"], row["prompt_key"]
        if group not in groups and prompt not in prompts:
            queues[row["primary_domain"]].append(row)
            groups.add(group)
            prompts.add(prompt)
    while any(queues.values()):
        for domain in ORDER:
            if queues[domain]:
                yield queues[domain].popleft()


def capture(target, tokenizer, prefix_ids, eos, max_prefix, max_new, keep_prefixes=False):
    import mlx.core as mx

    from .decode import prefill
    from .draft import TAPS
    from .experiment import teacher_topk

    p = len(prefix_ids)
    result = {"prefix_tokens": p, "output_tokens": 0}
    if p > max_prefix:
        return dict(result, finish_reason="context_limit", reason="pilot_prefix_limit"), None

    cache = target.make_cache()
    logits, prefix = prefill(target, mx.array(prefix_ids), cache, TAPS)
    output_ids, top_ids, top_logp, features = [], [], [], [prefix]
    for i in range(max_new):
        winner = mx.argmax(logits)
        indices, logp = teacher_topk(logits, k=TOP_K)
        mx.eval(winner, indices, logp, features[-1])
        token = winner.item()
        output_ids.append(token)
        if token not in eos and i + 1 == max_new and not keep_prefixes:
            return dict(result, finish_reason="length", output_tokens=len(output_ids)), None
        top_ids.append(indices)
        top_logp.append(logp)
        if token in eos or i + 1 == max_new:
            break
        logits, taps = target.capture(mx.array([[token]]), cache, TAPS, last_only=True)
        logits = logits[0, -1]
        features.append(mx.concatenate(taps, axis=-1))

    n = len(output_ids)
    complete = output_ids[-1] in eos
    content_ids = output_ids[:-1] if complete else output_ids
    raw = tokenizer.decode(content_ids, skip_special_tokens=False)
    content = tokenizer.decode(content_ids, skip_special_tokens=True)
    if TOOL_MARKUP.search(raw) or "<|im_start|>" in raw or EXCLUDED.search(normalize(content)):
        return dict(result, finish_reason="error", reason="excluded_assistant", output_tokens=n, eos_reached=complete), None
    if not content.strip():
        return dict(result, finish_reason="error", reason="empty_assistant", output_tokens=n, eos_reached=complete), None
    tensors = {
        "features": mx.concatenate(features, axis=1),
        "prefix_ids": mx.array(prefix_ids, dtype=mx.int32),
        "output_ids": mx.array(output_ids, dtype=mx.int32),
        "top_ids": mx.stack(top_ids).astype(mx.int32),
        "top_logp": mx.stack(top_logp).astype(mx.float32),
    }
    if (tensors["features"].shape != (1, p + n - 1, FEATURE_WIDTH)
            or tensors["top_ids"].shape != (n, TOP_K) or tensors["top_logp"].shape != (n, TOP_K)
            or not mx.all(mx.isfinite(tensors["features"])).item()
            or not mx.all(mx.isfinite(tensors["top_logp"])).item()
            or not mx.all(mx.any(tensors["top_ids"] == tensors["output_ids"][:, None], axis=-1)).item()):
        raise RuntimeError("Capture tensors do not match the exact-token DSpark contract")
    mx.eval(tensors)
    return dict(result, finish_reason="stop" if complete else "length", eos_reached=complete,
                assistant={"role": "assistant", "content": content}, prefix_ids=prefix_ids,
                output_ids=output_ids, output_tokens=n), tensors


def make_profile(args, target, tokenizer):
    from .decode import PREFILL
    from .draft import TAPS
    from .model import BASE_ID, BASE_REVISION, pinned_base_weights

    template = (args.target / "chat_template.jinja").read_text(encoding="utf-8")
    if tokenizer.chat_template != template or getattr(tokenizer, "_chat_template", None) is not None:
        raise ValueError("Loaded chat template differs from the pinned local template")
    eos = sorted(tokenizer.eos_token_ids)
    vocab = target.args.vocab_size
    base_config = args.target / "config.json"
    context = min(json.loads(base_config.read_text(encoding="utf-8"))["max_position_embeddings"], tokenizer.model_max_length)
    if not eos or min(eos) < 0 or max(eos) >= vocab or target.args.hidden_size * len(TAPS) != FEATURE_WIDTH:
        raise ValueError("Model EOS or DSpark feature layout differs from the expected target")
    if args.max_prefix + args.max_new > context:
        raise ValueError("Pilot prefix and generation caps exceed the target context limit")
    direct = [name for name in DIRECT_FILES if (args.adapter / name).exists()]
    if direct and tuple(direct) != DIRECT_FILES:
        raise ValueError("A Direct checkpoint must contain both Direct files")
    binding = dict(base_model=BASE_ID, base_revision=BASE_REVISION, base_weights_sha256=pinned_base_weights(args.target),
                   base_config_sha256=sha256(base_config),
                   adapter_files={name: sha256(args.adapter / name) for name in (*LOOP_FILES, *direct)})
    return dict(
        target_id="loopedminicpm", target_revision=digest(binding), target_binding=binding,
        tokenizer_id=BASE_ID, tokenizer_revision=BASE_REVISION,
        tokenizer_files={name: sha256(args.target / name) for name in TOKENIZER_FILES},
        template_sha256=hashlib.sha256(template.encode()).hexdigest(),
        runtime=f"mlx={version('mlx')}; mlx-lm={version('mlx-lm')}; transformers={version('transformers')}",
        reasoning_mode="enable_thinking=False", context_limit=context, vocab_size=vocab,
        decode_settings=dict(sampling="greedy_argmax", depth=2, loopcd=False, speculative=False, tools=False,
                             enable_thinking=False, prefill_chunk=PREFILL, eos_token_ids=eos,
                             max_prefix=args.max_prefix, max_new=args.max_new),
        capture=dict(taps=TAPS, feature_width=FEATURE_WIDTH, top_k=TOP_K, top_logp_scope="normalized_over_top_k",
                     keep_prefixes=args.keep_prefixes),
    )


def atomic_write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def matching_or_write(path, obj):
    content = json_text(obj) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Output directory belongs to a different run: {path.name}")
    else:
        atomic_write(path, content)


def capture_run(args):
    import mlx.core as mx

    from .data import prompt_ids
    from .model import load_target

    rows, stage_binding = read_stage(args.stage)
    quotas = {"train": args.train_events, "validation": args.validation_events, "test": args.test_events}
    ordered = {split: list(ordered_candidates(rows[split], args.seed)) for split in SPLITS}
    plans = {split: list(islice(ordered[split], ATTEMPTS_PER_STOP * quotas[split])) for split in SPLITS}

    if not args.target.is_dir() or not args.adapter.is_dir():
        raise ValueError("Target and adapter must be existing local directories")
    target, tokenizer = load_target(args.target, args.adapter, passes=2)
    profile = make_profile(args, target, tokenizer)
    eos = set(profile["decode_settings"]["eos_token_ids"])
    all_prefixes, prefix_splits = {}, {}
    for split, plan in plans.items():
        for row in plan:
            ids = prompt_ids(tokenizer, row["prefix"][0]["content"])
            if not ids or min(ids) < 0 or max(ids) >= profile["vocab_size"]:
                raise ValueError(f"Teacher rendered an invalid prefix: {row['id']}")
            if prefix_splits.setdefault(digest(ids), split) != split:
                raise ValueError("The rendered target prefix crosses splits")
            all_prefixes[row["id"]] = ids

    args.out.mkdir(parents=True, exist_ok=True)
    run = dict(**stage_binding, schema_version=1, seed=args.seed, quotas=quotas, attempts_per_stop=ATTEMPTS_PER_STOP,
               planned_ids={split: [row["id"] for row in plan] for split, plan in plans.items()},
               source_sha256={name: sha256(Path(__file__).with_name(name)) for name in (
                   Path(__file__).name, "model.py", "decode.py", "data.py", "draft.py", "experiment.py",
                   *(["direct.py"] if "direct_config.json" in profile["target_binding"]["adapter_files"] else []),
               )})
    marker = args.out / "run.json"
    if not marker.exists() and any(p.name != "run.json.tmp" for p in args.out.iterdir()):
        raise ValueError("Use an empty output directory or resume an identical capture run")
    matching_or_write(marker, run)
    profile_path = args.out / "teacher-profile.json"
    matching_or_write(profile_path, profile)
    profile_sha = sha256(profile_path)
    for directory in ("features", "journal"):
        (args.out / directory).mkdir(exist_ok=True)

    counts, captures, ledger = {}, {}, []
    for split in SPLITS:
        statuses, pools = Counter(), Counter()
        usable = 0
        for row in plans[split]:
            if usable >= quotas[split]:
                break
            case = row["id"]
            key = hashlib.sha256(case.encode()).hexdigest()
            feature_name = f"features/{key}.safetensors"
            feature_path = args.out / feature_name
            journal_path = args.out / "journal" / f"{key}.json"
            identity = {name: row[name] for name in ("id", "split", "group_id", "pool", "primary_domain", "request_sha256")}
            identity["profile_sha256"] = profile_sha
            if journal_path.exists():
                entry = json.loads(journal_path.read_text(encoding="utf-8"))
                if any(entry.get(name) != value for name, value in identity.items()):
                    raise ValueError(f"Journal identity mismatch: {case}")
                if "feature_path" in entry and (entry["feature_path"] != feature_name
                                                or sha256(feature_path) != entry["feature_sha256"]):
                    raise ValueError(f"Feature checksum mismatch: {case}")
            else:
                ids = all_prefixes[case]
                try:
                    result, tensors = capture(target, tokenizer, ids, eos, args.max_prefix, args.max_new,
                                              args.keep_prefixes)
                except (RuntimeError, ValueError) as ex:
                    location = extract_tb(ex.__traceback__, limit=-1)[0]
                    result = dict(finish_reason="error", reason="capture_failed", error_type=type(ex).__name__,
                                  error_location=f"{Path(location.filename).name}:{location.lineno}", prefix_tokens=len(ids))
                    tensors = None
                entry = identity | result
                if tensors is not None:
                    tmp = feature_path.with_suffix(".tmp.safetensors")
                    mx.save_safetensors(str(tmp), tensors)
                    tmp.replace(feature_path)
                    entry.update(feature_path=feature_name, feature_sha256=sha256(feature_path),
                                 feature_shape=list(tensors["features"].shape), feature_dtype=str(tensors["features"].dtype))
                    del tensors
                atomic_write(journal_path, json_text(entry) + "\n")
            statuses[entry["finish_reason"]] += 1
            if "feature_path" in entry:
                usable += 1
                pools[row["pool"]] += 1
                captures[case] = {name: entry[name] for name in (
                    "split", "group_id", "pool", "primary_domain", "request_sha256", "prefix_tokens", "output_tokens",
                    "feature_path", "feature_sha256", "feature_shape", "feature_dtype",
                )}
            ledger.append({name: value for name, value in entry.items() if not name.startswith("feature_")})
        counts[split] = dict(
            eligible_groups=len(ordered[split]), requested_usable=quotas[split], attempt_limit=len(plans[split]),
            attempted=sum(statuses.values()), usable=usable, shortfall=quotas[split] - usable, usable_by_pool=dict(pools),
            **{name: statuses[name] for name in ("stop", "length", "context_limit", "error")},
        )
        print(split, json_text(counts[split]), flush=True)

    results = args.out / "teacher-results.jsonl"
    atomic_write(results, "".join(json_text(entry) + "\n" for entry in ledger))
    manifest = dict(kind="loopedminicpm_draft_v2_capture", schema_version=1, **stage_binding,
                    profile=profile_path.name, profile_sha256=profile_sha, ledger=results.name,
                    ledger_sha256=sha256(results), counts=counts, captures=captures)
    atomic_write(args.out / "manifest.json", json_text(manifest) + "\n")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "adapter", "stage", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-events", type=positive, required=True, help="Requested usable examples in train")
    parser.add_argument("--validation-events", type=positive, required=True, help="Requested usable examples in validation")
    parser.add_argument("--test-events", type=positive, default=0, help="Requested usable test examples; omitted by default")
    parser.add_argument("--keep-prefixes", action="store_true", help="Keep exact capped prefixes in a separate pilot, without EOS labels")
    parser.add_argument("--max-prefix", type=positive, required=True, help="Cap on rendered prompt tokens")
    parser.add_argument("--max-new", type=positive, required=True, help="Cap on generated tokens, including EOS")
    parser.add_argument("--seed", type=positive, required=True, help="Deterministic stage ordering seed")
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(path.resolve()) for path in (args.target, args.adapter, args.stage)):
        parser.error("Use a separate output directory outside the input directories")
    capture_run(args)


if __name__ == "__main__":
    main()
