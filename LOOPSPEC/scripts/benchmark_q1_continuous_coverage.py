"""Matched Raven K8 continuous FINAL-coverage ablation, official chat + EOS.

Every invocation starts a fresh same-card LoopSpec reference. The input cap
is a maximum, not forced output length. Archive the exact source and reject
source drift before/after each arm. IDs are compared by (round, prompt_id),
not a last-round-only reference. No old benchmark results are reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from benchmark_chat_exploration import REPO, build_command, run_one, source_digest, write_json
from benchmark_q1_root_frontier import specs
from run_raven_parity_short import first_difference


PREFIX = "q1_tree_continuous_"
FAMILY = "raven_continuous_K8"
TOTAL_METRICS = (
    "decode_tokens", "decode_seconds", "pipeline_cycles", "recurrent_rows",
    "ordinary_core_graph_launches", "q1_tree_calls", "q1_tree_target_rows",
    "q1_tree_accepted", "q1_tree_reused_rows", "q1_tree_gpu_model_seconds",
    "q1_total_forward_passes", "q1_total_target_rows", "q1_main_model_event_seconds",
    "q1_total_model_event_seconds", "q1_tree_main_calls",
    "ordinary_causal_extra_finals", "q1_block_calls", "q1_block_accepted",
)


def arms(include_bonus=False):
    """Use GPU9's K8 schedule regardless of the physical test GPU."""
    base = specs(9)[3]
    ledger = {"LOOPSPEC_Q1_TREE_CONTINUOUS_LEDGER": "1"}
    capture = {"LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS": "1,4,16",
               "LOOPSPEC_Q1_TREE_BONUS_CAPTURE_CORE_GROUP": "1",
               "LOOPSPEC_Q1_TREE_BONUS_CAPTURE_NODES": "4"}
    env = {**base["env"], **ledger, **capture}
    tail = {"LOOPSPEC_Q1_TREE_TAIL_BRIDGE_NODES": "4",
            "LOOPSPEC_Q1_TREE_TAIL_BRIDGE_MIN_PATH": "3"}
    choices = [
        {**specs(9)[0], "env": ledger},
        {**base, "name": "tree_only", "env": dict(env)},
        {**base, "name": "tree_warmup8", "warmup": 8, "env": dict(env)},
        {**base, "name": "tail_bridge4", "env": {**env, **tail}},
        {**base, "name": "tail_bridge4_warmup8", "warmup": 8, "env": {**env, **tail}},
    ]
    if include_bonus:
        bonus_env = {
            **env, "LOOPSPEC_Q1_TREE_BONUS_PROBE": "1",
            "LOOPSPEC_Q1_TREE_BONUS_OVERLAP": "1",
            "LOOPSPEC_Q1_TREE_BONUS_CORE_GROUP": "1",
            "LOOPSPEC_Q1_TREE_BONUS_NODES": "4",
            "LOOPSPEC_Q1_TREE_FUTURE_LOGITS": "accepted",
            "LOOPSPEC_Q1_TREE_BONUS_CROSS_CYCLE": "1",
            "LOOPSPEC_Q1_TREE_BONUS_JOIN_Q2": "wait",
        }
        choices.extend([
            {**base, "name": "bonus_waitjoin", "env": {
                **bonus_env, "LOOPSPEC_Q1_TREE_BONUS_MIN_CANDIDATE_PATH": "1"}},
            {**base, "name": "bonus_waitjoin_min2", "env": {
                **bonus_env, "LOOPSPEC_Q1_TREE_BONUS_MIN_CANDIDATE_PATH": "2"}},
        ])
    return choices


def source_files():
    return sorted({*REPO.joinpath("sglang_recurrent").rglob("*.py"),
                   *REPO.joinpath("sglang_recurrent").rglob("*.cuh"),
                   *REPO.joinpath("sglang_recurrent").rglob("*.cu"),
                   *REPO.joinpath("scripts").rglob("*.py"),
                   *REPO.joinpath("configs").rglob("*.json")})


def strict_source_digest():
    digest = hashlib.sha256()
    for path in source_files():
        data = path.read_bytes()
        digest.update(str(path.relative_to(REPO)).encode() + b"\0")
        digest.update(str(len(data)).encode() + b"\0" + data)
    return digest.hexdigest()


def assert_frozen(expected):
    if strict_source_digest() != expected:
        raise RuntimeError("serving/benchmark source changed; refuse mixed-revision results")


def indexed(records):
    result = {}
    for row in records:
        key = (row["round"], row["prompt_id"])
        if key in result:
            raise RuntimeError(f"duplicate request identity: {key}")
        result[key] = row
    return result


def summarize(status, records, reference, *, cap):
    actual = indexed(records)
    expected = indexed(reference) if reference is not None else None
    requests = []
    for key, row in actual.items():
        ref = expected.get(key) if expected is not None else None
        metrics = row["metrics"]
        ids = row["output_ids"]
        stop = row.get("finish_reason", {}).get("type")
        exact = (ref is not None and ref["prompt_token_ids"] == row["prompt_token_ids"]
                 and ref["output_ids"] == ids) if expected is not None else None
        requests.append(dict(round=key[0], prompt_id=key[1], output_tokens=len(ids),
            finish_reason=row.get("finish_reason"), natural_eos=stop == "stop",
            length_limited=stop == "length", cap_reached=len(ids) >= cap,
            output_ids_exact=exact,
            first_difference=first_difference(ref["output_ids"], ids) if ref else None,
            missing_reference=expected is not None and ref is None,
            metrics={name: value for name, value in metrics.items()
                     if name.startswith(PREFIX) or name in TOTAL_METRICS
                     or name.startswith("q1_tree_coverage_")}))

    totals = {name: sum(row["metrics"].get(name, 0) for row in records)
              for name in TOTAL_METRICS}
    continuous, maxima, ratios = {}, {}, {}
    keys = sorted({name for row in records for name in row["metrics"] if name.startswith(PREFIX)})
    for key in keys:
        short = key[len(PREFIX):]
        values = [row["metrics"].get(key, 0) for row in records]
        if short.endswith("_ratio") or short == "start_index":
            continue  # Never sum request ratios or the per-request offset.
        if short.startswith("max_"):
            maxima[short] = max(values, default=0)
        else:
            continuous[short] = sum(values)
    denominator = continuous.get("committed_positions", 0)
    for name, numerator in (("coverage_ratio", "covered_positions"),
                            ("coverage_ge2_ratio", "covered_run_tokens_ge2"),
                            ("coverage_ge3_ratio", "covered_run_tokens_ge3"),
                            ("confirmed_ratio", "confirmed_positions"),
                            ("confirmed_ge2_ratio", "confirmed_run_tokens_ge2"),
                            ("confirmed_ge3_ratio", "confirmed_run_tokens_ge3"),
                            ("grouped_commit_ratio", "grouped_commit_tokens")):
        ratios[name] = continuous.get(numerator, 0) / denominator if denominator else 0.0
    compared = continuous.get("covered_q1_compared", 0)
    ratios["covered_q1_agreement_ratio"] = continuous.get("covered_q1_matched", 0) / compared if compared else 0.0
    parity = (actual.keys() == expected.keys() and all(row["output_ids_exact"] for row in requests)
              if expected is not None else None)
    ledger_present = all(PREFIX + "committed_positions" in row["metrics"] for row in records)
    finishes_valid = all(row["finish_reason"].get("type") in ("stop", "length")
                         and row["output_tokens"] <= cap for row in requests)
    seconds = totals["decode_seconds"]
    return dict(name=status["spec"]["name"], spec=status["spec"],
        gpu=status["gpu"], records_complete=status["records_complete"],
        eligible=bool(status["eligible"] and parity is not False and ledger_present and finishes_valid),
        parity_exact=parity, continuous_ledger_present=ledger_present,
        requests=requests, max_new_tokens=cap,
        natural_eos_requests=sum(row["natural_eos"] for row in requests),
        length_limited_requests=sum(row["length_limited"] for row in requests),
        cap_reached_requests=sum(row["cap_reached"] for row in requests),
        tok_s=totals["decode_tokens"] / seconds if seconds else None,
        totals=totals, continuous_totals=continuous, continuous_maxima=maxima,
        continuous_ratios=ratios,
        ordinary_plus_tree_core_row_proxy=totals["recurrent_rows"]
            + sum(row["metrics"].get("q1_total_target_rows", row["metrics"].get("q1_tree_target_rows", 0))
                  for row in records) * status["spec"]["K"],
        notes=["Coverage excludes the prefill output and counts physical q1 cache reuse on FINAL lanes.",
               "Confirmed coverage additionally requires a known q1 prediction equal to the FINAL output; unknown is not a match.",
               "Confirmed ratios also exclude prefill; conditional q1 agreement uses only covered_q1_compared as denominator.",
               "Core-row proxy is not FLOPs, exclusive GPU time, or wall-clock savings.",
               "Core-row proxy prefers q1_total_target_rows, including discarded bonus work; legacy requests fall back to q1_tree_target_rows.",
               "Model CUDA-event durations may overlap other streams and must not be added as exclusive wall-clock costs.",
               "The native LoopSpec ordinary-core launch counter is not instrumented in this path; its zero is not zero GPU work.",
               "q1_tree_calls already includes separately accounted cross-cycle bonus calls.",
               "Normal EOS is enabled; capped requests are retained and explicitly marked."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", "--output", dest="root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=(5, 8, 9), default=9)
    parser.add_argument("--max-new-tokens", "--cap", dest="cap", type=int, default=384)
    parser.add_argument("--prompt-ids", "--ids", dest="ids", default="2,3,6")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--arms", help="Comma-separated names; a fresh loopspec control is always added.")
    parser.add_argument("--include-bonus", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="Reverse fusion arms only; control stays first.")
    parser.add_argument("--dry-run", action="store_true", help="Freeze sources and write commands, without GPU calls.")
    parser.add_argument("--require-idle-before-arm", action="store_true",
                        help="Read-only host GPU check before each arm; abort instead of sharing a busy GPU.")
    parser.add_argument("--expected-source-digest",
                        help="Queued launch guard: require this strict source digest before creating outputs.")
    args = parser.parse_args()
    if args.cap <= 0 or args.rounds <= 0:
        parser.error("positive token cap and rounds required")
    try:
        ids = [int(item) for item in args.ids.split(",")]
    except ValueError:
        parser.error("--prompt-ids must be comma-separated integers")
    if not ids or min(ids) < 0 or len(set(ids)) != len(ids):
        parser.error("prompt IDs must be nonnegative and unique")
    chosen = set(args.arms.split(",")) if args.arms else None
    choices = arms(args.include_bonus or bool(chosen and {"bonus_waitjoin", "bonus_waitjoin_min2"} & chosen))
    if chosen:
        unknown = chosen - {item["name"] for item in choices}
        if unknown:
            parser.error("unknown arms: " + ", ".join(sorted(unknown)))
        choices = [item for item in choices if item["arm"] == "loopspec" or item["name"] in chosen]
    if args.reverse:
        choices = choices[:1] + choices[:0:-1]

    if args.expected_source_digest:
        assert_frozen(args.expected_source_digest)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    previous = REPO / "results/chat_deep_exploration_gpu589_20261002"
    for name in ("cases.json", "raven_prompts.json", "ouro_prompts.json"):
        shutil.copyfile(previous / name, root / name)
    prompts = json.loads((root / "raven_prompts.json").read_text())
    if max(ids) >= len(prompts):
        parser.error("a prompt ID is absent from the frozen manifest")
    digest = strict_source_digest()
    archive = root / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for path in source_files():
            output.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
    assert_frozen(digest)
    write_json(root / "manifest.json", dict(source_digest=source_digest(),
        strict_source_digest=digest, source_archive=str(archive),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), gpu=args.gpu,
        max_new_tokens=args.cap, prompt_ids=ids, rounds=args.rounds,
        normal_eos=True, fresh_same_card_reference=True, specs=choices,
        require_idle_before_arm=args.require_idle_before_arm,
        expected_source_digest=args.expected_source_digest,
        prompt_manifest_sha256=hashlib.sha256((root / "raven_prompts.json").read_bytes()).hexdigest(),
        dry_run=args.dry_run))
    if args.dry_run:
        commands = []
        for spec in choices:
            out = root / f"gpu{args.gpu}_{FAMILY}" / "screen" / spec["name"]
            command, env, mode, _ = build_command(root, out, args.gpu, FAMILY, spec,
                rounds=args.rounds, ids=ids, cap=args.cap)
            commands.append(dict(name=spec["name"], command=command, mode=mode,
                                 explicit_env={key: value for key, value in env.items()
                                               if key.startswith("LOOPSPEC_")}))
        write_json(root / "dry_run_commands.json", commands)
        print(json.dumps({"dry_run": True, "root": str(root), "arms": [s["name"] for s in choices]}))
        return

    reports, reference = [], None
    for spec in choices:
        assert_frozen(digest)
        if args.require_idle_before_arm:
            from run_q1_coverage_when_idle import assert_gpu_idle
            assert_gpu_idle(args.gpu)
        # Compare by round below; the shared legacy summarizer keys only by prompt.
        status, records = run_one(root, args.gpu, FAMILY, spec, "screen",
                                  args.rounds, ids, args.cap, reference=None)
        assert_frozen(digest)
        report = summarize(status, records, reference, cap=args.cap)
        report["source_integrity"] = True
        report["result_directory"] = str(root / f"gpu{args.gpu}_{FAMILY}" / "screen" / spec["name"])
        if reference is not None and report["eligible"]:
            report["speedup_vs_loopspec"] = report["tok_s"] / reports[0]["tok_s"]
        reports.append(report)
        write_json(Path(report["result_directory"]) / "continuous_summary.json", report)
        write_json(root / "summary.json", reports)
        print(json.dumps({key: report[key] for key in
            ("name", "tok_s", "parity_exact", "eligible", "natural_eos_requests", "length_limited_requests")}))
        if not report["eligible"]:
            raise RuntimeError(f"arm failed completion, output parity, or ledger reporting: {spec['name']}")
        if spec["arm"] == "loopspec":
            reference = records
    assert_frozen(digest)
    write_json(root / "complete.json", dict(completed=True, source_integrity=True, arms=len(reports)))


if __name__ == "__main__":
    main()
