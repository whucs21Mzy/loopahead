"""Preserve finished requests after an explicitly authorized benchmark stop.

Call only after its GPU workers/services have exited. Never invent metrics
for an unfinished response, or mark a partially completed suite complete.
"""
import argparse
import json
from pathlib import Path
import re
import time


def archive(root: Path) -> dict:
    retained = []
    for path in sorted(root.glob("*/*/*/*/status.json")):
        status = json.loads(path.read_text())
        if status.get("state") != "running":
            continue
        mode = path.parent / status["mode"]
        records = [json.loads(line) for line in (mode / "progress.jsonl").read_text().splitlines()]
        full = [r for r in records if r.get("full_length") and
                len(r.get("output_ids") or []) == r.get("requested_tokens")]
        metrics = [json.loads(match.group(1)) for match in re.finditer(
            r"generation_metrics (\{[^\n]*\})", (mode / "server.log").read_text(errors="replace"))]
        # Exclude the 8-token server warm-up; the generation handler writes
        # final metrics before replying, so completed progress rows have them.
        long_metrics = [m for m in metrics if m.get("decode_tokens") == 3071]
        if len(long_metrics) < len(full):
            raise RuntimeError(f"Missing metrics for a completed request: {path}")
        for row, metric in zip(full, long_metrics):
            row["metrics"] = metric
        (mode / "partial_requests.json").write_text(json.dumps(full, indent=2, ensure_ascii=False))
        status.update(state="interrupted_by_user", ended=time.time(),
                      preserved_complete_requests=len(full),
                      reason="User prioritized matched Raven 2k; completed 3k requests retained")
        path.write_text(json.dumps(status, indent=2))
        retained.append({"path": str(mode), "complete_requests": len(full),
                         "decode_tok_s": (sum(r["metrics"]["decode_tokens"] for r in full) /
                             sum(r["metrics"]["decode_seconds"] for r in full)) if full else None})
    manifest = json.loads((root / "manifest.json").read_text())
    for worker in manifest["workers"]:
        done = root / f"worker_gpu{worker['gpu']}_done.json"
        if not done.exists():
            done.write_text(json.dumps({"ended": time.time(), "state": "interrupted_by_user"}))
    report = {"interrupted": time.time(), "reason": "Prioritize Raven 2k", "retained": retained}
    (root / "interruption.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(archive(args.output.resolve()), indent=2))
