"""GPU8-only official-chat/EOS quality check before any speed tuning.

Released HF is an independent diagnostic, not a matched speed baseline.
The three serving arms share S32, position-seeded initial states and numerical
backend. HF released and position-seeded trajectories are labelled separately.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from transformers import AutoTokenizer
from run_matched_raven_ouro_3k import REPO, arm_spec, clean_env
from run_raven_parity_short import first_difference
from raven_chat_quality import build_manifest, answer_quality


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--hf-policies", nargs="+", choices=("released", "position"), default=["released", "position"])
    parser.add_argument("--tree-warmup-tokens", type=int, default=0)
    parser.add_argument("--fusion-warmups", type=int, nargs="+", default=[],
                        help="additional fusion arms delaying tree launches by root completion position")
    parser.add_argument("--first", type=int, default=4)
    args = parser.parse_args()
    if (args.max_new_tokens < 1 or args.rounds < 1 or args.first not in (2, 4, 8)
            or any(x < 0 for x in args.fusion_warmups)):
        parser.error("positive output limit/rounds and a tested K2/4/8 are required")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    model = REPO / "models/huginn-0125"
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=True)
    eos_ids = json.loads((model / "generation_config.json").read_text())["eos_token_id"]
    cases = build_manifest(tokenizer, eos_ids)
    manifest = root / "prompts.json"
    manifest.write_text(json.dumps(cases, ensure_ascii=False, indent=2))
    report = {"gpu": 8, "S": 32, "K": args.first, "q2_depth": 16,
              "max_new_tokens": args.max_new_tokens, "ignore_eos": False,
              "official_chat_template": True, "eos_token_ids": eos_ids,
              "serving_position_seed": 0, "serving_deterministic_backend": True,
              "tree_warmup_tokens": args.tree_warmup_tokens,
              "quality_smoke_not_benchmark_accuracy": True, "groups": [], "parity": []}
    env = clean_env()
    env["CUDA_VISIBLE_DEVICES"] = "8"
    sanity = subprocess.run([sys.executable, "scripts/audit_raven_silu.py", "--output",
                             str(root / "operator_sanity.json"), "--fail-on-instability"], env=env, cwd=REPO)
    if sanity.returncode:
        raise SystemExit(sanity.returncode)
    commands = [("hf", env, [sys.executable, "scripts/audit_raven_chat_reference.py",
                 "--manifest", str(manifest), "--output", str(root/"hf"),
                 "--max-new-tokens", str(args.max_new_tokens), "--policies", *args.hf_policies])]
    for arm in ("sglang", "loopspec", "fusion"):
        mode, arm_env, opts = arm_spec("raven", arm)
        arm_env.update({"CUDA_VISIBLE_DEVICES": "8", "LOOPSPEC_RAVEN_POSITION_SEED": "0",
                        "LOOPSPEC_RAVEN_FUSED_ROPE": "1", "LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM": "1"})
        opts[opts.index("--first")+1] = str(args.first)
        opts[opts.index("--mem-fraction-static")+1] = "0.55"
        opts.append("--deterministic-inference")
        if arm == "fusion":
            arm_env["LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS"] = "64"
            arm_env["LOOPSPEC_RAVEN_Q1_TREE_MIN_PARENT_ACCEPT"] = "0.65"
            opts += ["--tree-decode-attention", "--tree-warmup-tokens", str(args.tree_warmup_tokens)]
        commands.append((arm, arm_env, [sys.executable, "scripts/benchmark_q1_tree_memory.py",
            "--gpu", "8", "--port", "48948", "--rounds", str(args.rounds),
            "--lengths", str(args.max_new_tokens), "--modes", mode,
            "--prompt-manifest", str(manifest), "--respect-eos", "--eos-token-ids", *map(str,eos_ids),
            "--save-output-ids", "--server-timeout", "900", "--request-timeout", "240",
            "--triton-kv-splits", "1", "--output", str(root/arm), *opts]))
    _, fusion_env, fusion_command = commands[-1]
    for warmup in dict.fromkeys(args.fusion_warmups):
        arm = f"fusion_warm{warmup}"
        command = list(fusion_command)
        command[command.index("--output")+1] = str(root/arm)
        command[command.index("--tree-warmup-tokens")+1] = str(warmup)
        commands.append((arm, dict(fusion_env), command))
    serving = {}
    for arm, arm_env, command in commands:
        print(f"START {arm}", flush=True)
        with (root / f"{arm}.log").open("w") as log:
            code = subprocess.run(command, env=arm_env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
        group = {"arm": arm, "returncode": code, "command": command}
        if not code:
            mode = "online16" if arm.startswith("fusion") else {"sglang":"native_sglang", "loopspec":"native"}.get(arm)
            rows = json.loads((root/arm/(mode or "")/"requests.json").read_text())
            for row in rows:
                if arm != "hf":
                    row["quality"] = answer_quality(row["text"], cases[row["prompt_id"]]["expected"])
            group["requests"] = [{k:r.get(k) for k in (
                "policy", "prompt_id", "round", "name", "text", "quality", "finish_reason")}
                | {"output_tokens":len(r["output_ids"]),
                   "tok_s":r.get("metrics",{}).get("decode_tok_s"),
                   "cycles":r.get("metrics",{}).get("pipeline_cycles"),
                   "tree_calls":r.get("metrics",{}).get("q1_tree_calls"),
                   "tree_accepted":r.get("metrics",{}).get("q1_tree_accepted")} for r in rows]
            if arm != "hf":
                seconds=sum(r["metrics"]["decode_seconds"] for r in rows)
                group["tok_s"]=sum(r["metrics"]["decode_tokens"] for r in rows)/seconds if seconds else None
                natural = [r for r in rows if (r.get("finish_reason") or {}).get("type") == "stop"]
                group["natural_eos_requests"] = len(natural)
                group["length_limited_requests"] = len(rows)-len(natural)
                natural_seconds = sum(r["metrics"]["decode_seconds"] for r in natural)
                group["natural_eos_tok_s"] = (sum(r["metrics"]["decode_tokens"] for r in natural)/natural_seconds
                                                if natural_seconds else None)
                group["mean_cycles"]=sum(r["metrics"].get("pipeline_cycles",0) for r in rows)/len(rows) if arm!="sglang" else None
                serving[arm]=rows
        report["groups"].append(group)
        (root/"comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps(group, ensure_ascii=False), flush=True)
        if code:
            raise SystemExit(code)
    reference={(r["prompt_id"],r["round"]):r for r in serving["sglang"]}
    for arm in (name for name in serving if name != "sglang"):
        for row in serving[arm]:
            ref=reference[(row["prompt_id"],row["round"])]
            report["parity"].append({"arm":arm,"prompt_id":row["prompt_id"],"round":row["round"],
                "prompt_ids_exact":ref["prompt_token_ids"]==row["prompt_token_ids"],
                "first_difference":first_difference(ref["output_ids"],row["output_ids"])})
    hf=json.loads((root/"hf/requests.json").read_text())
    report["hf_vs_sglang"]=[{"policy":r["policy"],"prompt_id":r["prompt_id"],
        "first_difference":first_difference(r["output_ids"],reference[(r["prompt_id"],0)]["output_ids"]),
        "HF_quality":r["quality"], "serving_quality":answer_quality(reference[(r["prompt_id"],0)]["text"],cases[r["prompt_id"]]["expected"])} for r in hf]
    report["serving_parity_exact"]=all(r["prompt_ids_exact"] and r["first_difference"] is None for r in report["parity"])
    (root/"comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("groups",)},ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
