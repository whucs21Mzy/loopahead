"""Matched early-q1 learning ablation; reuse verified official-chat prompts.

No HF rerun or model-depth change. Each fresh serving arm is checked against
the saved native output IDs, including EOS. Timings for these arms are new;
historical native/LoopSpec timings remain explicitly separate.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from run_matched_raven_ouro_3k import REPO, arm_spec
from run_raven_parity_short import first_difference
from raven_chat_quality import answer_quality


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    reference = args.reference.resolve()
    metadata = json.loads((reference / "comparison.json").read_text())
    if (metadata["S"], metadata["K"], metadata["ignore_eos"]) != (32, 4, False):
        parser.error("reference must use the S32/K4 official-chat normal-EOS configuration")
    cases = json.loads((reference / "prompts.json").read_text())
    native = json.loads((reference / "sglang/native_sglang/requests.json").read_text())
    native_by_case = {row["prompt_id"]: row for row in native}
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = {"reference": str(reference), "gpu": 8, "S": 32, "K": 4,
              "normal_eos": True, "max_new_tokens": metadata["max_new_tokens"],
              "groups": []}
    for name, warmup, enabled in (("warm32_baseline", 32, False),
                                  ("warm32_early_q1", 32, True),
                                  ("warm0_early_q1", 0, True)):
        mode, env, opts = arm_spec("raven", "fusion")
        env.update({"CUDA_VISIBLE_DEVICES": "8", "LOOPSPEC_RAVEN_POSITION_SEED": "0",
                    "LOOPSPEC_RAVEN_FUSED_ROPE": "1", "LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM": "1",
                    "LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS": "64",
                    "LOOPSPEC_RAVEN_Q1_TREE_MIN_PARENT_ACCEPT": "0.65",
                    "LOOPSPEC_ECHO_ORDINARY_Q1_TOPK": str(int(enabled))})
        opts[opts.index("--first")+1] = "4"
        opts[opts.index("--mem-fraction-static")+1] = "0.55"
        opts += ["--deterministic-inference", "--tree-decode-attention",
                 "--tree-warmup-tokens", str(warmup)]
        command = [sys.executable, "scripts/benchmark_q1_tree_memory.py", "--gpu", "8",
                   "--port", "48948", "--rounds", str(args.rounds),
                   "--lengths", str(metadata["max_new_tokens"]), "--modes", mode,
                   "--prompt-manifest", str(reference / "prompts.json"), "--respect-eos",
                   "--eos-token-ids", *map(str, metadata["eos_token_ids"]),
                   "--save-output-ids", "--server-timeout", "900", "--request-timeout", "240",
                   "--triton-kv-splits", "1", "--output", str(root/name), *opts]
        print(f"START {name}", flush=True)
        with (root/f"{name}.log").open("w") as log:
            code = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        group = {"name": name, "returncode": code, "ordinary_q1_topk": enabled,
                 "tree_root_warmup_position": warmup, "command": command}
        if not code:
            rows = json.loads((root/name/mode/"requests.json").read_text())
            group["requests"] = []
            for row in rows:
                ref = native_by_case[row["prompt_id"]]
                group["requests"].append({"prompt_id": row["prompt_id"], "round": row["round"],
                    "text": row["text"], "finish_reason": row["finish_reason"],
                    "quality": answer_quality(row["text"], cases[row["prompt_id"]]["expected"]),
                    "prompt_ids_exact": row["prompt_token_ids"] == ref["prompt_token_ids"],
                    "first_difference": first_difference(ref["output_ids"], row["output_ids"]),
                    "output_tokens": len(row["output_ids"]), "metrics": row["metrics"]})
            seconds = sum(row["metrics"]["decode_seconds"] for row in rows)
            group["tok_s"] = sum(row["metrics"]["decode_tokens"] for row in rows) / seconds
            group["mean_cycles"] = sum(row["metrics"]["pipeline_cycles"] for row in rows)/len(rows)
            group["parity_exact"] = all(r["prompt_ids_exact"] and r["first_difference"] is None
                                         for r in group["requests"])
        report["groups"].append(group)
        (root/"comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({k: v for k, v in group.items() if k not in ("requests", "command")}), flush=True)
        if code or not group["parity_exact"]:
            raise SystemExit(code or 1)


if __name__ == "__main__":
    main()
