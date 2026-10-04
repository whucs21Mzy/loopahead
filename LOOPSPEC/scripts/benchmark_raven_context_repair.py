"""Raven shallow repair allocation, corrected S32/K8, official chat + EOS.

Reuse the model-independent proposal allocator, not Ouro's execution graphs.
Keep Raven's ordinary causal wavefront, joint K core, joint POST, generic
kernels, memory updates and ordered FINAL checks identical across tree arms.
Eight-node repairs initially reserve two nodes; sixteen-node repairs reserve
three. Compare each only with its own depth/budget/breadth control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter

from benchmark_chat_exploration import repetition, write_json
from benchmark_core_wait import arms as core_arms, summarize as core_summary
from benchmark_ouro_shallow_repair import compare_output_subset
from benchmark_q1_tail_sources import main as run_matched
from summarize_tree_structure import summarize as structure_summary


FAMILY = "raven_context_repair_K8"
CONTROLS = {
    "uniform8_b3": "current8_b4",
    "shallow8_b3": "uniform8_b3",
    "repair8_all": "uniform8_b3",
    "repair8_tail1": "repair8_all",
    "repair8_d4_tail1": "uniform8_d4_b3",
    "deep16_d14_b3": "uniform16_b3",
    "repair16_all": "uniform16_b3",
    "repair16_tail2": "repair16_all",
}


def arms(*, timing_only=False):
    previous = {spec["name"]: spec for spec in core_arms()}
    base = previous["fusion_kernels"]
    diagnostics = {
        "LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER": str(int(not timing_only)),
        "LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS": str(int(not timing_only)),
    }

    def variant(name, *, nodes=8, depth=6, breadth=3, policy="breadth",
                span=None, min_tail=None):
        span = (2 if nodes == 8 else 3) if span is None else span
        min_tail = span - 1 if min_tail is None else min_tail
        return {**base, "name": name, "mode": f"online{nodes}",
                "nodes": nodes, "depth": depth, "block_min": min(6, depth),
                "env": {**base["env"], **diagnostics,
                    "LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS": "1,4,8" if nodes == 8 else "1,4,8,16",
                    "LOOPSPEC_Q1_TREE_EXPANSION_BREADTH": str(breadth),
                    "LOOPSPEC_Q1_TREE_Q1_PRIORITY": "1",
                    "LOOPSPEC_Q1_TREE_RESERVE_POLICY": policy,
                    "LOOPSPEC_Q1_TREE_SHALLOW_DEPTH": "2",
                    "LOOPSPEC_Q1_TREE_REPAIR_SPAN": str(span),
                    "LOOPSPEC_Q1_TREE_REPAIR_MIN_TAIL": str(min_tail)}}

    return [previous["loopspec_kernels"],
        variant("current8_b4", breadth=4),
        variant("uniform8_b3"),
        variant("shallow8_b3", policy="shallow"),
        variant("repair8_all", policy="context_repair", min_tail=0),
        variant("repair8_tail1", policy="context_repair"),
        variant("uniform8_d4_b3", depth=4),
        variant("repair8_d4_tail1", depth=4, policy="context_repair"),
        variant("uniform16_b3", nodes=16),
        variant("deep16_d14_b3", nodes=16, depth=14),
        variant("repair16_all", nodes=16, policy="context_repair", span=3, min_tail=0),
        variant("repair16_tail2", nodes=16, policy="context_repair", span=3, min_tail=2)]


def summarize(status, records, reference, *, cap):
    report = core_summary(status, records, reference, cap=cap)
    report["notes"] = [note for note in report["notes"]
        if not note.startswith("POST on/off use identical captured arenas, fixed 8-node/depth-6 tree")]
    if status["spec"]["arm"] == "fusion":
        # This experiment measures the existing joint execution path. Never
        # silently accept a fallback that performed no shared model work.
        for group, counter in (("joint_core", "joint_core_calls"),
                               ("joint_core", "joint_core_k_cycles"),
                               ("joint_post", "joint_post_calls")):
            if not report.get(group, {}).get(counter):
                report["eligible"] = report["timing_eligible"] = False
                report["notes"].append("Required Raven joint work absent: " + counter)
        if status["spec"]["env"].get("LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER") == "1":
            report["timing_eligible"] = False
    report["notes"].extend([
        "Raven proposal allocation only; no Ouro graph, q1-only finalization or new target-block executor.",
        "Eight- and sixteen-node budgets are separate experiments, not a fixed-budget A/B.",
        "Context support gates candidate rank three, not a calibrated confidence score.",
        "Detailed structural accounting is diagnostic; use timing-only repeats for speed claims.",
    ])
    if records and all(row.get("request_id") == row["metrics"].get("request_id")
                       and row.get("request_id") for row in records):
        report["metric_alignment"] = "request_id_and_token_count"
    return report


def rooted_draft_quality(records):
    """Cohort-based survival, excluding mandatory roots and trivial chains."""
    cohorts = [cohort for row in records for cohort in row["metrics"].get(
        "q1_tree_survival_records", [])]
    rooted = [cohort for cohort in cohorts if cohort["final_nodes"] > 0]
    nontrivial = [cohort for cohort in rooted if len(cohort["path_tokens"]) > 1]
    proposed = sum(len(cohort["path_tokens"]) - 1 for cohort in rooted)
    final = sum(cohort["final_nodes"] - 1 for cohort in rooted)
    completed = sum(cohort["final_nodes"] == len(cohort["path_tokens"]) for cohort in nontrivial)
    return dict(cohorts=len(cohorts), roots_survived=len(rooted),
        root_survival_ratio=len(rooted) / len(cohorts) if cohorts else None,
        valid_root_guessed_inputs=proposed, final_guessed_inputs=final,
        conditional_guessed_input_survival=final / proposed if proposed else None,
        valid_root_nontrivial_chains=len(nontrivial), completed_nontrivial_chains=completed,
        conditional_nontrivial_chain_survival=completed / len(nontrivial) if nontrivial else None,
        notes=["Mandatory roots are not guessed inputs; root-only chains are excluded from chain survival.",
            "Cohorts can overlap; these counts are not the unique physical FINAL-coverage ledger.",
            "Absent detailed records means unknown, not a zero acceptance probability."])


def finalize(root, *, audited=False, family=FAMILY, controls=CONTROLS):
    root = Path(root)
    prefix = "audited_" if audited else ""
    records = json.loads((root / "audited_model_outputs.json").read_text()) if audited else []
    if not audited:
        for path in sorted(root.glob(f"gpu*_{family}/screen/*/*/requests.json")):
            records.extend(dict(arm=path.parents[1].name, **row)
                for row in json.loads(path.read_text()))
    texts = [f"ARM: {row['arm']} | ROUND: {row['round']} | PROMPT: {row['prompt_id']} | "
        f"TOKENS: {len(row['output_ids'])} | FINISH: {row['finish_reason']}\n{row['text']}\n"
        for row in records]
    write_json(root / (prefix + "model_outputs.json"), records)
    (root / (prefix + "model_outputs.txt")).write_text("\n".join(texts))
    structures = structure_summary(records)
    write_json(root / (prefix + "tree_structure_summary.json"), structures)
    structure_by_name = {row["arm"]: row for row in structures["arms"]}
    reports = json.loads((root / (prefix + "summary.json")).read_text())
    rows = []
    for report in reports:
        name, spec = report["name"], report["spec"]
        values = [row for row in records if row["arm"] == name]
        total = lambda key: sum(row["metrics"].get(key, 0) for row in values)
        counters = {key: total(key) for key in {key for row in values for key in row["metrics"]
                    if key.startswith(("q1_tree_coverage_repair_", "q1_tree_coverage_root_cover_"))}}
        if any(key.startswith("q1_tree_coverage_repair_") for key in counters):
            get = lambda key: counters.get("q1_tree_coverage_repair_" + key, 0)
            if (get("third_considered") != get("third_eligible") + get("third_short")
                    or get("third_eligible") != get("third_opened") + get("third_budget_skipped")):
                raise ValueError("Raven context gate accounting inconsistent: " + name)
        calls, graph_rows = total("q1_tree_calls"), total("q1_tree_target_rows")
        nonroot = total("q1_tree_continuous_covered_nonroot_positions")
        comparisons = {control: compare_output_subset(values,
            [row for row in records if row["arm"] == control]) for control in
            dict.fromkeys(("loopspec_kernels", "current8_b4", "uniform8_b3", "shallow8_b3",
             "repair8_all", "uniform8_d4_b3", "uniform16_b3", "repair16_all", *controls.values()))}
        detail = structure_by_name[name]
        misses = Counter((selection.get("next_token_cached_source") or "unknown",
                          selection.get("next_token_cached_rank"))
            for row in values for cohort in row["metrics"].get("q1_tree_survival_records", [])
            for selection in cohort["structure"]["selections"]
            if selection["stop_reason"] == "q1_miss")
        rows.append(dict(name=name, spec=spec, gpu=report["gpu"],
            eligible=report["eligible"], timing_eligible=report["timing_eligible"],
            structure_instrumented=detail["instrumentation_present"],
            requests=len(values), tokens=total("decode_tokens"),
            seconds=total("decode_seconds"), tok_s=report["tok_s"],
            cycles=total("pipeline_cycles"), tree_calls=calls,
            tree_rows=graph_rows, candidate_nodes=total("q1_tree_nodes"),
            q1_accepted_inputs=total("q1_tree_accepted"),
            mean_q1_accept_including_root=total("q1_tree_accepted") / calls if calls else None,
            nonroot_final_positions=nonroot,
            nonroot_finals_per_100_graph_rows=100 * nonroot / graph_rows if graph_rows else None,
            grouped_extra_tokens=total("q1_tree_continuous_grouped_extra_tokens"),
            work=report["work"], joint_core=report["joint_core"], joint_post=report["joint_post"],
            actual_core_batches=(total("ordinary_core_model_batches")
                + total("q1_total_forward_passes") * spec["K"]
                - total("joint_core_model_batches_saved")),
            history_prepare_seconds=total("q1_tree_coverage_history_prepare_seconds"),
            refill_prepare_seconds=total("q1_tree_coverage_refill_prepare_seconds"),
            context_repair_counters=counters, equal_output_comparisons=comparisons,
            rooted_draft_quality=rooted_draft_quality(values),
            q1_miss_source_rank=[dict(source=source, cached_rank=rank, count=count)
                for (source, rank), count in sorted(misses.items(), key=lambda entry: str(entry[0]))],
            allocation_control=controls.get(name),
            depth_rows=detail["depth_rows"], cached_q1_rank_rows=detail["cached_q1_rank_rows"],
            first_q1_miss_depth=detail["first_q1_miss_depth"],
            first_q1_miss_cached_rank=detail["first_q1_miss_cached_rank"],
            q1_miss_cache_coverage=detail["q1_miss_cache_coverage"],
            first_final_reject_depth=detail["first_final_reject_depth"],
            final_exact_length=detail["final_exact_length"],
            per_prompt=[dict(round=row["round"], prompt_id=row["prompt_id"],
                output_tokens=len(row["output_ids"]), finish_reason=row["finish_reason"],
                repeated_8gram_fraction=repetition(row["output_ids"]),
                decode_seconds=row["metrics"]["decode_seconds"],
                pipeline_cycles=row["metrics"]["pipeline_cycles"],
                nonroot_final_positions=row["metrics"].get("q1_tree_continuous_covered_nonroot_positions", 0))
                for row in values]))
    write_json(root / (prefix + "context_repair_summary.json"), dict(arms=rows, notes=[
        "Corrected Raven architecture, full S32/K8 and position-indexed diagnostic initial-state seed; not released HF accuracy evaluation.",
        "Depth includes mandatory root. Local acceptance alone is not a saved cycle; physical nonroot FINAL reuse is counted separately.",
        "Cohort structure counts can overlap; the continuous ledger counts unique physically reused FINAL positions.",
        "CPU preparation timers do not synchronize CUDA and include proposal lookups; event times may overlap and are not additive wall costs.",
        "Exact prompt/output ID pairs qualify for strict speed comparisons; capped and natural EOS answers remain explicit.",
        "No independent bonus forward or private target-block validation is enabled; ordinary remaining loops do the full verification.",
    ]))


def audit_legacy_metrics(root):
    """Recover this completed sequential v1 experiment without altering raw files.

    Legacy logs have no request identity. Recovery is allowed only after all
    server processes exited, with exactly one startup warmup and all measured
    rows present, and with per-request token accounting matching in sequence.
    New runs must use identity matching instead of this recovery mechanism.
    """
    from benchmark_q1_tree_memory import metrics_from_log
    root = Path(root)
    if not json.loads((root / "complete.json").read_text()).get("completed"):
        raise RuntimeError("legacy metric recovery requires a completed experiment")
    manifest = json.loads((root / "manifest.json").read_text())
    expected = manifest["rounds"] * len(manifest["prompt_ids"])
    reports, all_records, audits = [], [], []
    reference = None
    for spec in manifest["specs"]:
        out = root / f"gpu{manifest['gpu']}_{FAMILY}" / "screen" / spec["name"]
        status = json.loads((out / "status.json").read_text())
        if status["state"] != "complete" or status["returncode"] or not status["records_complete"]:
            raise RuntimeError("incomplete legacy arm: " + spec["name"])
        mode = status["command"][status["command"].index("--modes") + 1]
        path = out / mode / "requests.json"
        captured = json.loads(path.read_text())
        if any(row.get("request_id") for row in captured):
            raise RuntimeError("identity-aware runs must not use legacy sequential recovery")
        log = out / mode / "server.log"
        all_logs = metrics_from_log(log, expected + 1)
        # Reject hidden extra generation requests, not merely a short log.
        if log.read_text().count("generation_metrics ") != expected + 1:
            raise RuntimeError("unexpected request count in completed legacy log")
        if all_logs[0]["decode_tokens"] != 7:
            raise RuntimeError("unrecognized legacy startup warmup")
        metrics = all_logs[1:]
        values, changes = [], []
        for row, actual in zip(captured, metrics, strict=True):
            if actual["decode_tokens"] != max(0, len(row["output_ids"]) - 1):
                raise RuntimeError("legacy metrics fail per-request token accounting")
            if row["metrics"] != actual:
                changes.append(dict(round=row["round"], prompt_id=row["prompt_id"],
                    captured_decode_tokens=row["metrics"]["decode_tokens"],
                    audited_decode_tokens=actual["decode_tokens"]))
            values.append({**row, "metrics": actual})
        report = summarize(status, values, reference, cap=manifest["max_new_tokens"])
        report["metric_alignment"] = "completed_sequential_log_recovery"
        reports.append(report)
        all_records.extend(dict(arm=spec["name"], **row) for row in values)
        audits.append(dict(arm=spec["name"], corrected_records=changes,
            total_log_rows=expected + 1, request_records_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            server_log_sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
        if spec["arm"] == "loopspec":
            reference = values
    write_json(root / "metric_alignment_audit.json", dict(raw_files_unchanged=True,
        legacy_no_request_ids=True, alignment="complete_sequential_log_plus_token_checks",
        arms=audits, notes=["Original v1 summary is superseded by audited_summary.json.",
            "Only post-exit sequential recovery is used; all subsequent benchmarks require unique request IDs."]))
    write_json(root / "audited_summary.json", reports)
    write_json(root / "audited_model_outputs.json", all_records)
    finalize(root, audited=True)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", "--output", dest="root", type=Path, required=True)
    parser.add_argument("--timing-only", action="store_true")
    local, remaining = parser.parse_known_args(arguments)
    try:
        run_matched(["--root", str(local.root), *remaining],
            arm_builder=lambda: arms(timing_only=local.timing_only), family=FAMILY,
            report_builder=summarize,
            scope="Raven shallow top-3 context gates and narrow repair tails; matched budgets; official chat, normal EOS")
    finally:
        if (local.root / "summary.json").exists():
            finalize(local.root)


if __name__ == "__main__":
    main()
