"""Summarize exact output equivalence and aggregate decode throughput."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def load_trace(path: Path) -> dict[tuple[int, ...], tuple[int, ...]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    result: dict[tuple[int, ...], tuple[int, ...]] = {}
    for record in records:
        key = tuple(record["input"])
        if key in result:
            raise ValueError(f"duplicate prompt in {path}")
        result[key] = tuple(record["output_ids"])
    return result


def load_metrics(path: Path, expected_requests: int) -> dict[str, float | int]:
    totals: dict[str, float | int] = {}
    rows = [
        json.loads(match.group(1))
        for match in re.finditer(r"generation_metrics (\{[^\n]*\})", path.read_text(errors="replace"))
    ]
    # SGLang's server launcher sends one fixed 8-token readiness request
    # before lm-eval's 20 prompts. It is the first metrics line, not a task.
    if len(rows) == expected_requests + 1:
        rows = rows[1:]
    if len(rows) != expected_requests:
        raise ValueError(f"{path} has {len(rows)} request metrics, expected {expected_requests}")
    for row in rows:
        for key, value in row.items():
            if key != "decode_tok_s" and isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0) + value
    tokens = totals.get("decode_tokens", 0)
    seconds = totals.get("decode_seconds", 0)
    totals["aggregate_decode_tok_s"] = tokens / seconds if seconds else 0
    return totals


def main() -> None:
    root = Path(sys.argv[1])
    traces = {
        mode: load_trace(root / mode / "generation_tokens.jsonl")
        for mode in ("pure", "no_chain", "echo_block")
    }
    baseline = traces["pure"]
    result = {"prompt_count": len(baseline), "modes": {}}
    for mode, trace in traces.items():
        if set(trace) != set(baseline):
            raise ValueError(f"{mode} did not receive the same prompts as pure")
        result["modes"][mode] = {
            "exact_output_match_vs_pure": sum(
                trace[prompt] == baseline[prompt] for prompt in baseline
            ),
            "metrics": load_metrics(root / mode / "server.log", len(trace)),
        }
    result["echo_block_vs_no_chain_exact_output_match"] = sum(
        traces["echo_block"][prompt] == traces["no_chain"][prompt]
        for prompt in baseline
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
