"""Summarize same-token post-block dependency observations without CUDA."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def summarize(paths: list[Path], min_output_tokens: int = 0) -> dict:
    groups: dict[str, dict] = {}
    catchups = Counter()
    requests = 0
    for path in paths:
        payload = json.loads(path.read_text())
        if payload["output_tokens"] < min_output_tokens:
            continue
        requests += 1
        for block in payload["blocks"]:
            for key in ("refill_catchup", "causal_root_catchup"):
                result = block.get(key)
                if result is not None:
                    catchups[f"{key}:{result['status']}:{result.get('reason', '')}"] += 1
            for target in block.get("refill_targets", []):
                group = groups.setdefault(target["kind"], {
                    "targets": 0, "statuses": Counter(), "elapsed_cycles": Counter(),
                    "initial_stages": Counter(), "observations": 0,
                    "scheduler_held": 0, "ancestor_hold_observations": 0,
                    "missing_role_observations": 0, "missing_roles": Counter(),
                })
                group["targets"] += 1
                group["statuses"][target.get("status", "unfinished")] += 1
                group["initial_stages"][target["initial_stage"]] += 1
                if "elapsed_cycles" in target:
                    group["elapsed_cycles"][target["elapsed_cycles"]] += 1
                for observation in target["observations"]:
                    group["observations"] += 1
                    group["scheduler_held"] += not observation["runnable"]
                    group["ancestor_hold_observations"] += bool(observation["ancestor_holds"])
                    group["missing_role_observations"] += bool(observation["missing_next_roles"])
                    group["missing_roles"].update(observation["missing_next_roles"])
    return {"requests": requests, "targets_by_kind": groups, "catchups": catchups}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="Ledger JSON files or directories")
    parser.add_argument("--min-output-tokens", type=int, default=0)
    args = parser.parse_args()
    paths = sorted({file for path in args.paths
                    for file in (path.glob("q1_block_ledger_*.json") if path.is_dir() else (path,))})
    if not paths:
        parser.error("no ledger JSON files found")
    print(json.dumps(summarize(paths, args.min_output_tokens), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
