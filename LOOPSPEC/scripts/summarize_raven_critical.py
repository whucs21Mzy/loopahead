"""Compare critical-root arms without CUDA or diagnostic synchronization."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(run: Path, reference: dict) -> dict:
    config = json.loads((run / "run_config.json").read_text())
    model_path = Path(config["model"]) / "config.json"
    model_config = json.loads(model_path.read_text()) if model_path.exists() else {}
    config_stages = config.get("model_total_ut_steps") or model_config.get("mean_recurrence")
    requests = json.loads((run / "online16commit/requests.json").read_text())
    ledgers = [json.loads(path.read_text()) for path in sorted((run / "ledger").glob("*.json"))]
    result = {}
    for length in sorted({row["length"] for row in requests}):
        rows = [row for row in requests if row["length"] == length]
        metrics = [row["metrics"] for row in rows]
        counters = defaultdict(Counter)
        prediction_errors = []
        causal_catchups = boosted_goal_rows = plan_count = 0
        dependency_holds = Counter()
        sample_traces = {}
        for ledger in ledgers:
            if ledger["output_tokens"] != length:
                continue
            for block in ledger["blocks"]:
                for plan in block.get("private_critical_plans", []):
                    plan_count += 1
                    starts, indices = plan["starts"], plan["chain_indices"]
                    selected = set(plan["selected_indices"])
                    stages = plan.get("schedule_stages", config_stages)
                    stride = plan.get("stride", config["loopspec_first"])
                    for index in range(1, len(starts)):
                        if (indices[index] in selected and indices[index - 1] not in selected
                                and starts[index - 1] == starts[index] + stride
                                and stages is not None and starts[index - 1] < stages - stride):
                            causal_catchups += 1
                    for index, (goal, effective) in enumerate(zip(plan.get("base_goals", ()),
                                                                 plan.get("effective_goals", ()))):
                        if (indices[index] in selected
                                and starts[index] + stride > goal
                                and starts[index] + stride <= effective):
                            boosted_goal_rows += 1
                for target in block.get("refill_targets", []):
                    if "elapsed_cycles" in target:
                        counters[target["kind"]][target["elapsed_cycles"]] += 1
                    for observation in target["observations"]:
                        if observation["ancestor_holds"]:
                            dependency_holds[target["kind"] + "_ancestor"] += 1
                        if observation["missing_next_roles"]:
                            dependency_holds[target["kind"] + "_missing_kv"] += 1
                        if not observation["runnable"]:
                            dependency_holds[target["kind"] + "_not_runnable"] += 1
                    # One reproducible steady-state example per target kind.
                    if target["index"] == 58 and target["kind"] not in sample_traces:
                        sample_traces[target["kind"]] = {
                            "block_index": block["index"], "block_cycle": block.get("commit_cycle"),
                            "target_index": target["index"], "elapsed_cycles": target.get("elapsed_cycles"),
                            "stages": [row["stage"] for row in target["observations"]],
                            "parent_stages": [row["parent_live_stage"] for row in target["observations"]],
                            "runnable": [row["runnable"] for row in target["observations"]],
                        }
                if "commit_cycle" in block:
                    for plan in block.get("private_critical_plans", []):
                        actual = block["commit_cycle"] - plan["cycle"]
                        prediction_errors.append(actual - plan["root_finish_after"])
        matched, mismatches = 0, []
        for row in rows:
            key = (row["round"], row["prompt_id"], row["length"])
            expected = reference.get(key, {}).get("output_ids")
            actual = row.get("output_ids")
            if expected is not None and actual is not None and expected == actual:
                matched += 1
            else:
                index = next((index for index, pair in enumerate(zip(expected or (), actual or ()))
                              if pair[0] != pair[1]), min(len(expected or ()), len(actual or ())))
                mismatches.append({"request": key, "first_mismatch": index,
                                   "missing_reference": expected is None})
        def total(key):
            return sum(metric.get(key, 0) for metric in metrics)
        private = total("raven_private_staircase_core_rows")
        result[length] = {
            "requests": len(rows), "exact_id_matches": matched, "mismatches": mismatches,
            "full_length_requests": sum(row["completion_tokens"] == length for row in rows),
            "cycles": total("pipeline_cycles"),
            "aggregate_tok_s": total("decode_tokens") / total("decode_seconds"),
            "ordinary_core_rows": total("recurrent_rows"), "private_core_rows": private,
            "block_core_rows": total("raven_block_target_core_rows") - private,
            "total_core_rows": total("recurrent_rows") + total("raven_block_target_core_rows"),
            "private_jobs": total("raven_private_staircase_async_jobs"),
            "private_ring_launches": total("raven_private_staircase_private_ring_launches"),
            "q2_wait_seconds": total("raven_private_staircase_async_q2_wait_host_seconds"),
            "q2_alternative_births": total("raven_private_staircase_async_q2_births"),
            "block_calls": total("q1_block_calls"), "block_accepted": total("q1_block_accepted"),
            "critical_slack_rows": total("raven_private_staircase_async_critical_slack_rows"),
            "critical_filtered_rows": total("raven_private_staircase_async_critical_filtered_rows"),
            "critical_plans": plan_count,
            "critical_new_nonfinal_catchups": causal_catchups,
            "critical_selected_beyond_base_goal": boosted_goal_rows,
            "critical_gap_added_rows": total("raven_private_staircase_async_critical_gap_added_rows"),
            "critical_gap_deferred": total("raven_private_staircase_async_critical_gap_deferred"),
            "critical_plan_host_seconds": total("raven_private_staircase_critical_plan_host_seconds"),
            "continuous_window_plans": total("raven_continuous_window_plans"),
            "continuous_window_added_nodes": total("raven_continuous_window_added_nodes"),
            "continuous_window_accepted_extra": total("raven_continuous_window_accepted_extra"),
            "continuous_window_ownership_skips": total("raven_continuous_window_ownership_skips"),
            "continuous_window_early_map_slots": total("raven_continuous_window_early_map_slots"),
            "continuous_window_next_root_reused": total("raven_continuous_window_next_root_reused"),
            "continuous_window_head_goal_rows": total("raven_continuous_window_head_goal_rows"),
            "continuous_window_head_goal_stages": total("raven_continuous_window_head_goal_stages"),
            "continuous_window_chain_goal_rows": total("raven_continuous_window_chain_goal_rows"),
            "continuous_window_chain_goal_stages": total("raven_continuous_window_chain_goal_stages"),
            "refill_dependency_holds": dict(dependency_holds),
            "sample_refill_traces": sample_traces,
            "refill": {kind: {"distribution": dict(count),
                              "mean_cycles": sum(k * v for k, v in count.items()) / sum(count.values())}
                       for kind, count in counters.items()},
            "forecast_error_mean_cycles": (sum(prediction_errors) / len(prediction_errors)
                                           if prediction_errors else None),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.reference / "online16commit/requests.json").read_text())
    reference = {(row["round"], row["prompt_id"], row["length"]): row for row in rows}
    result = {str(run): summarize(run, reference) for run in args.runs}
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
