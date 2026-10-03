"""Aggregate opt-in q1 block pipeline ledgers without loading the model.

Usage: python scripts/summarize_block_ledger.py results/block_ledgers/
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


def _paths(inputs: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            files.extend(sorted(path.glob("q1_block_ledger_*.json")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    if not files:
        raise ValueError("no q1 block ledger JSON files found")
    return files


def summarize(paths: Iterable[Path], *, min_output_tokens: int = 0) -> dict[str, Any]:
    files = list(paths)
    requests = []
    for path in files:
        with path.open(encoding="utf-8") as source:
            item = json.load(source)
        if item.get("schema_version") != 1:
            raise ValueError(f"unsupported q1 block ledger schema in {path}")
        if item["output_tokens"] >= min_output_tokens:
            requests.append(item)
    if not requests:
        raise ValueError("no ledger requests meet the output-token filter")
    rows = [
        {**row, "_request_id": request["request_id"]}
        for request in requests for row in request["blocks"]
    ]
    launched = [row for row in rows if "launch_cycle" in row]
    verified = [row for row in rows if "accepted_count" in row]
    committed = [row for row in rows if row["status"] in ("committed", "stopped")]
    partial = [
        row for row in verified
        if row["accepted_count"] < row["width"]
    ]

    def average(field: str, selected: list[dict[str, Any]]) -> float | None:
        values = [float(row[field]) for row in selected if field in row]
        return mean(values) if values else None

    def timeline_average(field: str) -> float | None:
        values = [
            float(row["timeline"][field])
            for row in launched if "timeline" in row
        ]
        return mean(values) if values else None

    def p95(field: str, selected: list[dict[str, Any]]) -> float | None:
        values = sorted(float(row[field]) for row in selected if field in row)
        return values[max(0, math.ceil(0.95 * len(values)) - 1)] if values else None

    stage_averages = {}
    for stage in ("q2_suffix", "q3", "q4"):
        values = [
            float(row["timeline"]["phases"][stage]["gpu_ms"])
            for row in launched
            if stage in row.get("timeline", {}).get("phases", {})
        ]
        stage_averages[stage] = mean(values) if values else None

    breakdown_means = {}
    for key in ("finite_check_ms", "argmax_readback_ms", "kv_commit_ms"):
        values = [
            float(row["verification_breakdown_ms"][key])
            for row in verified
            if key in row.get("verification_breakdown_ms", {})
        ]
        breakdown_means[key] = mean(values) if values else None

    return {
        "requests": len(requests),
        "requests_with_offers": sum(bool(request["blocks"]) for request in requests),
        "offered": len(rows),
        "launched": len(launched),
        "status_counts": dict(sorted(Counter(row["status"] for row in rows).items())),
        "parent_q1_selected": sum(
            row.get("parent_q1_selected") is True for row in rows
        ),
        "parent_q1_rejected": sum(
            row.get("parent_q1_selected") is False for row in rows
        ),
        "verified": len(verified),
        "full_accept": len(verified) - len(partial),
        "partial_accept": len(partial),
        "first_rejected_offset_counts": dict(sorted(
            Counter(str(row.get("first_rejected_offset", row["accepted_count"]))
                    for row in partial).items(),
            key=lambda pair: int(pair[0]),
        )),
        "committed": len(committed),
        "committed_after_parent_total": sum(
            row.get("committed_after_parent", 0) for row in committed
        ),
        "continuation_kinds": dict(sorted(Counter(
            row.get("continuation_kind", "unrecorded") for row in committed
        ).items())),
        "bonus_promoted": sum(row.get("bonus_promoted", False) for row in committed),
        "mean_tree_gpu_ms": average("tree_gpu_ms", rows),
        "mean_tree_host_wait_ms": average("tree_host_wait_ms", rows),
        "mean_launch_host_ms": average("launch_host_ms", launched),
        "mean_final_queue_host_ms": average("final_queue_host_ms", launched),
        "mean_stage_gpu_ms": stage_averages,
        "mean_block_active_ms": timeline_average("block_active_ms"),
        "mean_overlap_with_recorded_roles_ms": timeline_average(
            "overlap_with_recorded_roles_ms"
        ),
        "mean_uncovered_vs_recorded_roles_ms": timeline_average(
            "uncovered_vs_recorded_roles_ms"
        ),
        "mean_commit_host_wait_ms": average("host_wait_ms", committed),
        "p95_commit_host_wait_ms": p95("host_wait_ms", committed),
        "mean_ordinary_decision_read_ms": average(
            "ordinary_decision_read_ms", launched
        ),
        "mean_ordinary_decision_sync_wait_ms": average(
            "ordinary_decision_sync_wait_ms", launched
        ),
        "mean_final_decision_ms": average("final_decision_ms", verified),
        "p95_final_decision_ms": p95("final_decision_ms", verified),
        "mean_verification_breakdown_ms": breakdown_means,
        "mean_discard_wait_ms": average("discard_wait_ms", rows),
        "noncommitted_launched_stage_gpu_ms": sum(
            row.get("timeline", {}).get("block_stage_gpu_sum_ms", 0)
            for row in launched if row["status"] not in ("committed", "stopped")
        ),
        "slowest_final_decisions": [
            {
                "request_id": row["_request_id"],
                "branch": row["branch"],
                "index": row["index"],
                "width": row["width"],
                "accepted_count": row.get("accepted_count"),
                "host_wait_ms": row.get("host_wait_ms"),
                "final_decision_ms": row["final_decision_ms"],
                "verification_breakdown_ms": row.get("verification_breakdown_ms"),
            }
            for row in sorted(
                (row for row in verified if "final_decision_ms" in row),
                key=lambda row: row["final_decision_ms"], reverse=True,
            )[:5]
        ],
        "note": (
            "uncovered_vs_recorded_roles_ms is a GPU timeline proxy, not "
            "causal critical-path time; compare host wait and paired tok/s too"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="ledger file(s) or directories")
    parser.add_argument(
        "--min-output-tokens", type=int, default=0,
        help="exclude server warmup/short requests below this output length",
    )
    args = parser.parse_args()
    print(json.dumps(
        summarize(_paths(args.paths), min_output_tokens=args.min_output_tokens),
        ensure_ascii=False, indent=2,
    ))


if __name__ == "__main__":
    main()
