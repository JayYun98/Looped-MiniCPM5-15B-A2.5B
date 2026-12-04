"""Build separate, checksum-verified GitHub and Hugging Face upload trees."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from .data import write_json

SOURCE = Path(__file__).resolve().parents[1]
COMMON = ("LICENSE", "NOTICE", "RESULTS.md")
R4_SCORE_SHA256 = "53bb560a8e40061d6e5aa8ff99c327df44ab495a52745ff86e9a8176e23f9aa7"
SOURCE_DOCS = (
    "README.md", "PLAN.md", "MODEL_CARD.md", "DRAFT_CARD.md", "requirements.txt", ".gitignore",
    "LOOPCD_PLAN.md", "LOOPCD_RESULTS.md", "DIRECT_PLAN.md", "DIRECT_RESULTS.md",
    "REASONING_PLAN.md", "REASONING_EXIT_PLAN.md", "REASONING_REPRO.md", "REASONING_RESULTS.md",
    "REASONING_MIX_PLAN.md", "REASONING_MIX_REPRO.md", "REASONING_MIX_RESULTS.md",
    "REASONING_OUTCOME_PLAN.md", "REASONING_OUTCOME_REPRO.md", "REASONING_OUTCOME_RESULTS.md",
    "REASONING_ROUTE_PLAN.md", "REASONING_ROUTE_RESULTS.md", "REASONING_SCALE_PLAN.md", "REASONING_EXPANSION_RESULTS.md",
    "REASONING_HIDDEN_PLAN.md", "REASONING_HIDDEN_RESULTS.md",
)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def target_evidence(result):
    result["gsm8k"] = [
        {k: v for k, v in case.items() if k not in ("token_ids", "expected", "extracted")}
        for case in result["gsm8k"]
    ]
    return result


def sanitize_draft(result):
    for trial in result["evaluations"].values():
        for case in trial["requests"]:
            for name in ("target_only", "official", "continued"):
                case[name]["output_tokens"] = len(case[name].pop("tokens"))
    return result


def check_contract(run, target, draft):
    manifest = read_json(run / "loop_config.json")
    contract = read_json(run / "draft" / "target_contract.json")
    if manifest != target["adapter"] or contract != draft["export"]["contract"]:
        raise ValueError("Run results and checkpoint contracts do not match")
    files = {
        "target_config_sha256": run / "loop_config.json",
        "target_adapter_sha256": run / "adapter.safetensors",
        "config_sha256": run / "draft" / "config.json",
        "weights_sha256": run / "draft" / "model.safetensors",
    }
    if any(file_hash(path) != contract[name] for name, path in files.items()):
        raise ValueError("Run artifacts have a checksum mismatch")
    if manifest["adapter_sha256"] != contract["target_adapter_sha256"]:
        raise ValueError("The draft is not bound to the run's adapter")


def checksums(directory):
    files = sorted(file for file in directory.rglob("*") if file.is_file() and file.name != "SHA256SUMS")
    (directory / "SHA256SUMS").write_text("".join(f"{file_hash(file)}  {file.relative_to(directory).as_posix()}\n" for file in files))


def research_checkpoint(run, r4):
    from .reasoning_mix_eval import LOCKED

    path = r4 / "sft/step-48"
    cfg = read_json(path / "reasoning.json")
    confirmation = read_json(r4 / "confirm.json")
    cli = read_json(r4 / "released-cli-check.json")
    scores = r4 / "confirm/scores.json"
    if (confirmation["cohort"] != LOCKED or confirmation["checkpoint_settings"]["sft"] != cfg or
            cfg["weights_sha256"] != file_hash(path / "reasoning.safetensors") or
            cfg["loop_sha256"] != {name: file_hash(run / name) for name in ("loop_config.json", "adapter.safetensors")} or
            file_hash(scores) != R4_SCORE_SHA256 or
            not all(cli[k] for k in ("matches_screen_tokens", "matches_final_text", "mismatched_draft_rejected"))):
        raise ValueError("R4 research weights do not match the evaluated target and CLI check")
    return path, confirmation, scores, cli


def build(run, pilot, out, r4=None):
    target = read_json(run / "target-results.json")
    draft = read_json(run / "draft-results.json")
    slots = draft["evaluations"]
    exact = slots["sequential"]["requests"]
    if (not target["reload_exact"] or not target["e0"]["native_one_pass_exact"]
            or not target["gsm8k"] or "batched" not in slots or len(exact) != 8
            or any(row["continued"]["first_mismatch"] is not None for row in exact)):
        raise ValueError("The loop or the default DSpark verifier did not pass the release checks")
    check_contract(run, target, draft)
    research = research_checkpoint(run, r4) if r4 is not None else None
    metrics = dict(schema_version=1, paid_gpu_usd=0, target=target_evidence(target),
                   draft=sanitize_draft(draft), first_trial=target_evidence(read_json(pilot / "target-results.json")))

    github = out / "github" / "loopedminicpm"
    hub = out / "huggingface" / "loopedminicpm"
    if github.exists() or hub.exists():
        raise FileExistsError("Use a new output directory to assemble the upload trees")
    for tree in (github, hub):
        tree.mkdir(parents=True)
        for file in COMMON:
            shutil.copyfile(SOURCE / file, tree / file)
        write_json(tree / "metrics.json", metrics)

    for file in SOURCE_DOCS:
        shutil.copyfile(SOURCE / file, github / file)
    shutil.copytree(SOURCE / "loopedminicpm", github / "loopedminicpm", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(SOURCE / "MODEL_CARD.md", hub / "README.md")
    for file in ("adapter.safetensors", "loop_config.json"):
        shutil.copyfile(run / file, hub / file)
    (hub / "draft").mkdir()
    for file in ("config.json", "target_contract.json", "model.safetensors"):
        shutil.copyfile(run / "draft" / file, hub / "draft" / file)
    shutil.copyfile(SOURCE / "DRAFT_CARD.md", hub / "draft" / "README.md")
    if research is not None:
        checkpoint, confirmation, scores, cli = research
        path = hub / "experiments/r4-sft-t2"
        path.mkdir(parents=True)
        for file in ("reasoning.json", "reasoning.safetensors"):
            shutil.copyfile(checkpoint / file, path / file)
        for tree in (github / "evidence/r4", path):
            tree.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(scores, tree / "confirmation-scores.json")
            write_json(tree / "confirmation.json", confirmation)
            write_json(tree / "cli-check.json", cli)
        arms = confirmation["by_arm"]
        table = ["| Condition | Passed / 24 | Passed in 6 s / 24 |", "| --- | ---: | ---: |"]
        for mode, label in (("stock_t1", "Stock T=1"), ("stock_t2", "Original loop T=2"),
                            ("sft_t1", "Matched SFT T=1"), ("sft", "R4 SFT T=2")):
            stats = arms[mode]["all"]
            table.append(f"| {label} | {stats['solved']} | {stats['within_6s']} |")
        (path / "README.md").write_text(
            "# Optional R4 research checkpoint\n\n"
            "Use the [pinned source archive](../../loopedminicpm-source.tar.gz) and the base instructions in the "
            "[root model card](../../README.md). "
            "Use `--reasoning \"$MODEL_DIR/experiments/r4-sft-t2\" --max-new 768` with the original "
            "`--adapter \"$MODEL_DIR\"` and omit `--draft`.\n\n"
            "These are the fixed 768-token and six-second results on 24 held-out LiveCodeBench v6 tasks. "
            "The two trained conditions used the same data, parameter count, and update count. "
            "The one-solve difference missed the preset threshold for a larger training run.\n\n"
            + "\n".join(table) + "\n\n"
            "See the [per-problem verdicts](confirmation-scores.json) and [summary](confirmation.json). "
            "The source archive contains the training recipe and full evaluation notes.\n"
        )
        with (hub / "README.md").open("a") as f:
            f.write("\nThe [optional R4 checkpoint](experiments/r4-sft-t2/README.md) contains the supervised coding study.\n")
    (hub / ".gitattributes").write_text("*.safetensors filter=lfs diff=lfs merge=lfs -text\n")
    checksums(github)
    archive = shutil.make_archive(str(out / "loopedminicpm-github"), "gztar", root_dir=github.parent, base_dir=github.name)
    shutil.copyfile(archive, hub / "loopedminicpm-source.tar.gz")
    checksums(hub)
    print(github)
    print(hub)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r4", type=Path, help="Include a verified R4 checkpoint as an optional research artifact")
    a = parser.parse_args()
    build(a.run, a.pilot, a.out, a.r4)


if __name__ == "__main__":
    main()
