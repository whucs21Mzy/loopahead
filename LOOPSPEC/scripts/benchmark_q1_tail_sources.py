"""Matched true-tail candidate-source ablation, Raven S32/K8, official EOS.

Only real tails can use the four-node bridge. Main trees stay at 16 nodes,
depth 14, gate 2, warmup 32. No independent bonus forward is enabled. Each
invocation includes a fresh same-card LoopSpec reference and compares all
output IDs by (round, prompt_id), retaining capped requests with labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from benchmark_chat_exploration import REPO, build_command, run_one, source_digest, write_json
from benchmark_q1_continuous_coverage import (
    arms as coverage_arms, assert_frozen, source_files, strict_source_digest,
    summarize as summarize_coverage,
)


FAMILY = "raven_tail_sources_K8"
ALLOWED_GPUS = tuple(gpu for gpu in range(10) if gpu != 6)
SOURCE_PREFIX = "q1_tree_coverage_tail_"


def arms():
    baseline, base, _, old_tail, _ = coverage_arms()
    # Explicit values also document that candidate retrieval, not an extra
    # bonus-model pass, is the sole experimental intervention.
    common = {**base["env"], "LOOPSPEC_Q1_TREE_BONUS_PROBE": "0",
              "LOOPSPEC_Q1_TREE_TAIL_SOURCE": "off"}
    tail = {**common, **old_tail["env"],
            "LOOPSPEC_Q1_TREE_BONUS_PROBE": "0",
            "LOOPSPEC_Q1_TREE_TAIL_SOURCE_MIN_SUFFIX": "2",
            "LOOPSPEC_Q1_TREE_TAIL_SOURCE_MIN_SUPPORT": "1",
            "LOOPSPEC_Q1_TREE_TAIL_SOURCE_MIN_AGREEMENT": "0.75"}
    return [
        baseline,
        {**base, "name": "tree_only", "env": dict(common)},
        {**old_tail, "name": "old_tail_bridge", "env": dict(tail)},
        {**old_tail, "name": "tail_history", "env": {
            **tail, "LOOPSPEC_Q1_TREE_TAIL_SOURCE": "history"}},
        {**old_tail, "name": "tail_hybrid", "env": {
            **tail, "LOOPSPEC_Q1_TREE_TAIL_SOURCE": "hybrid"}},
        {**old_tail, "name": "tail_q1_local", "env": {
            **tail, "LOOPSPEC_Q1_TREE_TAIL_SOURCE": "q1_local"}},
        {**old_tail, "name": "tail_history_strict", "env": {
            **tail, "LOOPSPEC_Q1_TREE_TAIL_SOURCE": "history",
            "LOOPSPEC_Q1_TREE_TAIL_SOURCE_MIN_SUFFIX": "3",
            "LOOPSPEC_Q1_TREE_TAIL_SOURCE_MIN_SUPPORT": "2"}},
    ]


def select_arms(names=None, *, reverse=False, arm_builder=arms):
    choices = arm_builder()
    if names is not None:
        selected = set(names.split(","))
        unknown = selected - {spec["name"] for spec in choices}
        if unknown:
            raise ValueError("unknown arms: " + ", ".join(sorted(unknown)))
        choices = [spec for spec in choices
                   if spec["arm"] == "loopspec" or spec["name"] in selected]
    return choices[:1] + choices[:0:-1] if reverse else choices


def summarize(status, records, reference, *, cap):
    report = summarize_coverage(status, records, reference, cap=cap)
    keys = {key for record in records for key in record["metrics"]
            if key.startswith(SOURCE_PREFIX)}
    report["source_counters"] = {
        key: sum(record["metrics"].get(key, 0) for record in records)
        for key in sorted(keys) if not key.endswith("_ratio")
    }
    report["notes"].extend([
        "True-tail source counters count attempts, not unique FINAL positions.",
        "Candidate retrieval is not q1 verification; only physical reuse plus FINAL agreement counts as confirmed coverage.",
        "All arms use Raven S32/K8; the physical GPU does not select the model or schedule.",
        "This screening ablation is not a full benchmark accuracy evaluation.",
    ])
    return report


def parse_args(argv=None, *, arm_builder=arms):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", "--output", dest="root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=ALLOWED_GPUS, default=8)
    parser.add_argument("--max-new-tokens", "--cap", dest="cap", type=int, default=384)
    parser.add_argument("--prompt-ids", "--ids", dest="ids", default="2,3,6")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--arms", help="Comma-separated names; a fresh loopspec control is always added.")
    parser.add_argument("--reverse", action="store_true", help="Reverse fusion arms only.")
    parser.add_argument("--dry-run", action="store_true", help="Archive source/write commands without GPU calls.")
    parser.add_argument("--require-idle-before-arm", action="store_true")
    parser.add_argument("--expected-source-digest", help="Reject source drift before creating output files.")
    args = parser.parse_args(argv)
    if args.cap <= 0 or args.rounds <= 0:
        parser.error("positive token cap and rounds required")
    try:
        args.ids = [int(item) for item in args.ids.split(",")]
        args.specs = select_arms(args.arms, reverse=args.reverse, arm_builder=arm_builder)
    except ValueError as error:
        parser.error(str(error))
    if not args.ids or min(args.ids) < 0 or len(set(args.ids)) != len(args.ids):
        parser.error("prompt IDs must be nonnegative and unique")
    return args


def main(argv=None, *, arm_builder=arms, family=FAMILY, report_builder=summarize,
         scope="true-tail candidate source only", manifest_builder=None):
    args = parse_args(argv, arm_builder=arm_builder)
    if args.expected_source_digest:
        assert_frozen(args.expected_source_digest)
    previous = REPO / "results/chat_deep_exploration_gpu589_20261002"
    if manifest_builder is None:
        prompts = json.loads((previous / "raven_prompts.json").read_text())
        if max(args.ids) >= len(prompts):
            raise ValueError("a prompt ID is absent from the frozen manifest")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    if manifest_builder is None:
        for name in ("cases.json", "raven_prompts.json", "ouro_prompts.json"):
            shutil.copyfile(previous / name, root / name)
    else:
        manifest_builder(root)
        prompts = json.loads((root / "raven_prompts.json").read_text())
        if max(args.ids) >= len(prompts):
            raise ValueError("a prompt ID is absent from the generated manifest")
    digest = strict_source_digest()
    archive = root / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for path in source_files():
            output.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
    assert_frozen(digest)
    write_json(root / "manifest.json", dict(source_digest=source_digest(),
        strict_source_digest=digest, source_archive=str(archive),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), gpu=args.gpu,
        max_new_tokens=args.cap, prompt_ids=args.ids, rounds=args.rounds,
        normal_eos=True, fresh_same_card_reference=True, specs=args.specs,
        require_idle_before_arm=args.require_idle_before_arm,
        expected_source_digest=args.expected_source_digest,
        prompt_manifest_sha256=hashlib.sha256((root / "raven_prompts.json").read_bytes()).hexdigest(),
        dry_run=args.dry_run, scope=scope))
    if args.dry_run:
        commands = []
        for spec in args.specs:
            out = root / f"gpu{args.gpu}_{family}" / "screen" / spec["name"]
            command, env, mode, _ = build_command(root, out, args.gpu, family, spec,
                rounds=args.rounds, ids=args.ids, cap=args.cap)
            commands.append(dict(name=spec["name"], command=command, mode=mode,
                explicit_env={key: value for key, value in env.items() if key.startswith("LOOPSPEC_")}))
        write_json(root / "dry_run_commands.json", commands)
        print(json.dumps({"dry_run": True, "root": str(root),
                          "arms": [spec["name"] for spec in args.specs]}))
        return

    reports, reference = [], None
    for spec in args.specs:
        assert_frozen(digest)
        if args.require_idle_before_arm:
            from run_q1_coverage_when_idle import assert_gpu_idle
            assert_gpu_idle(args.gpu, allowed_gpus=ALLOWED_GPUS)
        # Shared legacy summarizer keys only by prompt, so compare rounds here.
        status, records = run_one(root, args.gpu, family, spec, "screen",
            args.rounds, args.ids, args.cap, reference=None)
        assert_frozen(digest)
        report = report_builder(status, records, reference, cap=args.cap)
        report["source_integrity"] = True
        report["result_directory"] = str(root / f"gpu{args.gpu}_{family}" / "screen" / spec["name"])
        if reference is not None and report["eligible"]:
            report["speedup_vs_loopspec"] = report["tok_s"] / reports[0]["tok_s"]
        reports.append(report)
        write_json(Path(report["result_directory"]) / "continuous_summary.json", report)
        write_json(root / "summary.json", reports)
        print(json.dumps({key: report[key] for key in (
            "name", "tok_s", "parity_exact", "eligible", "natural_eos_requests", "length_limited_requests")}))
        if not report["eligible"]:
            raise RuntimeError(f"arm failed completion, output parity, or ledger reporting: {spec['name']}")
        if spec["arm"] == "loopspec":
            reference = records
    assert_frozen(digest)
    write_json(root / "complete.json", dict(completed=True, source_integrity=True, arms=len(reports)))


if __name__ == "__main__":
    main()
