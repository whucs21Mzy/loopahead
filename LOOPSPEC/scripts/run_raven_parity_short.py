"""Bounded, reproducible graph-enabled Raven parity/throughput smoke test.

Position-indexed initial states and single split are diagnostic controls, not
the released stochastic policy. Always retain output IDs and report parity
separately from throughput; a successful HTTP request is not a parity proof.
"""
import argparse
import json
import re
from pathlib import Path
import subprocess
import sys

from run_matched_raven_ouro_3k import ARMS, REPO, arm_spec


def first_difference(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return min(len(a), len(b)) if len(a) != len(b) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=ARMS)
    parser.add_argument("--compare-worker-to", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--kv-splits", type=int, default=1)
    parser.add_argument("--fused-rope", action="store_true")
    parser.add_argument("--tree-decode-attention", action="store_true")
    parser.add_argument("--ordinary-wavefront", choices=("wide", "standard"), default="wide")
    parser.add_argument("--wide-rows", type=int, default=0)
    parser.add_argument("--ordinary-core-k", choices=("off", "grouped", "carry"), default="off")
    parser.add_argument("--core-k-probe", action="store_true",
                        help="strict hidden/KV diagnostic; timings are not a performance result")
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--second", type=int, default=16)
    parser.add_argument("--deterministic-inference", action="store_true")
    parser.add_argument("--small-invariant-gemm", action="store_true")
    parser.add_argument("--tree-parent-acceptance-floor", type=float, default=0)
    parser.add_argument("--gpus", type=int, nargs="+", default=[8],
                        help="use --gpus 8 to run all modes sequentially on the same card")
    args = parser.parse_args()
    if args.small_invariant_gemm and not args.deterministic_inference:
        parser.error("--small-invariant-gemm requires --deterministic-inference")
    if not 0 <= args.tree_parent_acceptance_floor <= 1:
        parser.error("tree parent acceptance floor must be in [0,1]")
    if args.wide_rows < 0 or (args.wide_rows and args.ordinary_wavefront != "wide"):
        parser.error("--wide-rows requires wide wavefront and a nonnegative capacity")
    if args.compare_worker_to and args.worker != "fusion":
        parser.error("--compare-worker-to is for a standalone fusion worker")
    if args.ordinary_core_k != "off" and args.first < 2:
        parser.error("ordinary K graph requires --first >= 2")
    if args.core_k_probe and args.ordinary_core_k == "off":
        parser.error("--core-k-probe requires a grouped/carry graph")
    root = args.output.resolve()
    if args.worker:
        mode, env, opts = arm_spec("raven", args.worker)
        env["LOOPSPEC_RAVEN_POSITION_SEED"] = "0"
        env["LOOPSPEC_RAVEN_FUSED_ROPE"] = "1" if args.fused_rope else "0"
        env["LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM"] = "1" if args.small_invariant_gemm else "0"
        if args.worker == "fusion":
            env["LOOPSPEC_RAVEN_Q1_TREE_MIN_PARENT_ACCEPT"] = str(args.tree_parent_acceptance_floor)
            env["LOOPSPEC_RAVEN_ORDINARY_CORE_K"] = str(int(args.ordinary_core_k != "off"))
            env["LOOPSPEC_RAVEN_ORDINARY_K_CARRY"] = str(int(args.ordinary_core_k == "carry"))
            env["LOOPSPEC_RAVEN_ORDINARY_K_MAX_WIDTH"] = str(args.wide_rows or 32)
            if args.core_k_probe:
                env["LOOPSPEC_RAVEN_ORDINARY_K_PROBE"] = "1"
                env["LOOPSPEC_RAVEN_ORDINARY_K_PROBE_STRICT"] = "1"
                env["LOOPSPEC_RAVEN_ORDINARY_K_PROBE_CAUSAL"] = str(int(args.ordinary_wavefront == "wide"))
                env["LOOPSPEC_RAVEN_ORDINARY_K_PROBE_MIN_WIDTH"] = "8"
        opts[opts.index("--first") + 1] = str(args.first)
        opts[opts.index("--second") + 1] = str(args.second)
        if args.deterministic_inference:
            opts.append("--deterministic-inference")
        if args.worker == "fusion" and args.ordinary_wavefront == "standard":
            env["LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE"] = "0"
        if args.worker == "fusion" and args.wide_rows:
            env["LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS"] = str(args.wide_rows)
        if args.worker == "fusion" and args.tree_decode_attention:
            opts.append("--tree-decode-attention")
        opts[opts.index("--mem-fraction-static") + 1] = "0.55"
        # A model-independent preflight must pass before accepting any model
        # timing. This also catches non-deterministic scalar operator failures
        # that a model-architecture or scheduler parity check cannot isolate.
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        sanity = subprocess.run([str(REPO / ".venv/bin/python"), "scripts/audit_raven_silu.py",
                                 "--output", str(root / f"{args.worker}_operator_sanity.json"),
                                 "--fail-on-instability"], cwd=REPO, env=env)
        if sanity.returncode:
            raise SystemExit(sanity.returncode)
        command = [str(REPO / ".venv/bin/python"), "scripts/benchmark_q1_tree_memory.py",
                   "--gpu", str(args.gpu), "--port", str(48940 + args.gpu),
                   "--rounds", "2", "--lengths", str(args.length), "--modes", mode,
                   "--prompt-set", "stability", "--save-output-ids", "--server-timeout", "900",
                   "--request-timeout", "180", "--triton-kv-splits", str(args.kv_splits),
                   "--output", str(root / args.worker), *opts]
        print(json.dumps({"command": command, "position_seed": 0}), flush=True)
        code = subprocess.run(command, cwd=REPO, env=env).returncode
        if args.compare_worker_to:
            result_path = root / "fusion/online16/requests.json"
            if code or not result_path.exists():
                (root / "worker_comparison.json").write_text(json.dumps({
                    "returncode": code or 1, "output_parity_exact": False,
                    "state": "worker_failed", "reference": str(args.compare_worker_to),
                }, indent=2))
                raise SystemExit(code or 1)
            ref_root = args.compare_worker_to.resolve()
            manifest = json.loads((ref_root / "comparison.json").read_text())
            controls = {"length": args.length, "K": args.first,
                        "q2_depth": args.second, "fused_rope": args.fused_rope,
                        "kv_splits": args.kv_splits, "position_seed": 0,
                        "deterministic_inference": args.deterministic_inference,
                        "small_invariant_gemm": args.small_invariant_gemm}
            if (not manifest["output_parity_exact"] or manifest["gpus"] != [args.gpu]
                    or any(manifest.get(k) != v for k, v in controls.items())):
                parser.error("reference does not match the worker's target/controls")
            reference_rows = json.loads((ref_root / "sglang/native_sglang/requests.json").read_text())
            reference = {(r["prompt_id"], r["round"]): r for r in reference_rows}
            requests = json.loads(result_path.read_text())
            parity = [{"prompt_id": r["prompt_id"], "round": r["round"],
                       "first_difference": first_difference(
                           reference[(r["prompt_id"], r["round"])]["output_ids"], r["output_ids"])}
                      for r in requests]
            prompts_exact = all(r["prompt_token_ids"] == reference[
                (r["prompt_id"], r["round"])]["prompt_token_ids"] for r in requests)
            output_exact = (len(requests) == len(reference) and prompts_exact and
                            all(p["first_difference"] is None for p in parity))
            repeats = []
            for pid in sorted({r["prompt_id"] for r in requests}):
                pair = sorted((r for r in requests if r["prompt_id"] == pid), key=lambda r: r["round"])
                if len(pair) == 2:
                    repeats.append(first_difference(pair[0]["output_ids"], pair[1]["output_ids"]))
            seconds = sum(r["metrics"]["decode_seconds"] for r in requests)
            tokens = sum(r["metrics"]["decode_tokens"] for r in requests)
            report = {**controls, "gpu": args.gpu, "returncode": code,
                      "reference": str(ref_root), "reference_timings_reused": True,
                      "wide_row_capacity_override": args.wide_rows,
                      "ordinary_core_k": args.ordinary_core_k,
                      "diagnostic_probe": args.core_k_probe,
                      "tree_parent_acceptance_floor": args.tree_parent_acceptance_floor,
                      "output_parity_exact": output_exact,
                      "prompt_ids_exact": prompts_exact,
                      "repeatability_exact": len(repeats) == 2 and all(x is None for x in repeats),
                      "parity": parity, "tok_s": tokens / seconds,
                      "mean_cycles": sum(r["metrics"]["pipeline_cycles"] for r in requests) / len(requests),
                      "reference_groups": manifest["groups"],
                      "requests": [{"prompt_id": r["prompt_id"], "round": r["round"],
                                    "tok_s": r["metrics"]["decode_tok_s"],
                                    "cycles": r["metrics"]["pipeline_cycles"],
                                    "core_graph_launches": r["metrics"].get("ordinary_core_graph_launches"),
                                    "core_fused_cycles": r["metrics"].get("ordinary_core_fused_cycles"),
                                    "max_cached_birth_width": r["metrics"]["raven_ordinary_causal_max_cached_birth_width"],
                                    "deferred_cached_birth_rows": r["metrics"]["raven_ordinary_causal_deferred_cached_birth_rows"]}
                                   for r in requests]}
            if args.core_k_probe:
                log = (root / "fusion/online16/server.log").read_text()
                probes = re.findall(r"ordinary_core_k_probe width=(\d+) K=(\d+) carry=(\w+) "
                                    r"hidden_max_error=([^ ]+) kv_max_error=([^\n]+)", log)
                causal_probes = re.findall(r"ordinary_core_k_probe causal=True virtual_parent_rows=(\d+)", log)
                report["numerical_probes"] = [
                    {"width": int(w), "K": int(k), "carry": c == "True",
                     "hidden_max_error": float(h), "kv_max_error": float(v)}
                    for w, k, c, h, v in probes]
                report["causal_virtual_parent_rows"] = [int(x) for x in causal_probes]
                report["diagnostic_probe_executed"] = bool(probes) and (
                    args.ordinary_wavefront != "wide" or any(int(x) > 0 for x in causal_probes))
                if not report["diagnostic_probe_executed"]:
                    code = code or 3
            report["eligible_performance_result"] = not args.core_k_probe and output_exact and not code
            (root / "worker_comparison.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2), flush=True)
            if not output_exact or not report["repeatability_exact"]:
                code = code or 2
        raise SystemExit(code)
    root.mkdir(parents=True, exist_ok=False)
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU list must not contain duplicate devices")
    codes = []
    for start in range(0, len(ARMS), len(args.gpus)):
        processes = []
        for arm, gpu in zip(ARMS[start:start + len(args.gpus)], args.gpus):
            with (root / f"{arm}.log").open("w") as log:
                processes.append(subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--output", str(root),
                     "--worker", arm, "--gpu", str(gpu), "--length", str(args.length),
                     "--kv-splits", str(args.kv_splits), "--first", str(args.first),
                     "--second", str(args.second),
                     "--ordinary-wavefront", args.ordinary_wavefront,
                     "--wide-rows", str(args.wide_rows),
                     "--ordinary-core-k", args.ordinary_core_k,
                     *(["--core-k-probe"] if args.core_k_probe else []),
                     "--tree-parent-acceptance-floor", str(args.tree_parent_acceptance_floor),
                     *(["--fused-rope"] if args.fused_rope else []),
                     *(["--tree-decode-attention"] if args.tree_decode_attention else []),
                     *(["--deterministic-inference"] if args.deterministic_inference else []),
                     *(["--small-invariant-gemm"] if args.small_invariant_gemm else [])],
                     cwd=REPO, stdout=log, stderr=subprocess.STDOUT))
        codes.extend(p.wait() for p in processes)
    rows = {}
    for arm in ARMS:
        mode = "native_sglang" if arm == "sglang" else "native" if arm == "loopspec" else "online16"
        path = root / arm / mode / "requests.json"
        if path.exists():
            rows[arm] = json.loads(path.read_text())
    comparison = {"returncodes": codes, "length": args.length, "kv_splits": args.kv_splits, "gpus": args.gpus,
                  "fused_rope": args.fused_rope, "tree_decode_attention": args.tree_decode_attention,
                  "ordinary_wavefront": args.ordinary_wavefront, "K": args.first,
                  "wide_row_capacity_override": args.wide_rows,
                  "ordinary_core_k": args.ordinary_core_k,
                  "diagnostic_probe": args.core_k_probe,
                  "q2_depth": args.second,
                  "deterministic_inference": args.deterministic_inference,
                  "small_invariant_gemm": args.small_invariant_gemm,
                  "tree_parent_acceptance_floor": args.tree_parent_acceptance_floor,
                  "position_seed": 0, "graph_enabled": True, "groups": [], "parity": []}
    for arm, requests in rows.items():
        seconds = sum(r["metrics"]["decode_seconds"] for r in requests)
        tokens = sum(r["metrics"]["decode_tokens"] for r in requests)
        cycles = [r["metrics"]["pipeline_cycles"] for r in requests if "pipeline_cycles" in r["metrics"]]
        repeat = []
        for pid in sorted({r["prompt_id"] for r in requests}):
            pair = sorted((r for r in requests if r["prompt_id"] == pid), key=lambda r: r["round"])
            if len(pair) == 2:
                repeat.append({"prompt_id": pid, "first_difference": first_difference(pair[0]["output_ids"], pair[1]["output_ids"])})
        comparison["groups"].append({"arm": arm, "tok_s": tokens / seconds,
                                     "mean_cycles": sum(cycles) / len(cycles) if cycles else None,
                                     "repeatability": repeat})
    reference = {(r["prompt_id"], r["round"]): r for r in rows.get("sglang", [])}
    for arm in ("loopspec", "fusion"):
        for request in rows.get(arm, []):
            key = request["prompt_id"], request["round"]
            if key in reference:
                comparison["parity"].append({"arm": arm, "prompt_id": key[0], "round": key[1],
                                             "first_difference": first_difference(reference[key]["output_ids"], request["output_ids"])})
    comparison["output_parity_exact"] = (len(comparison["parity"]) == 8 and
                                          all(p["first_difference"] is None for p in comparison["parity"]))
    comparison["repeatability_exact"] = (len(comparison["groups"]) == 3 and
                                           all(p["first_difference"] is None
                                               for g in comparison["groups"] for p in g["repeatability"]))
    comparison["eligible_lossless_speedup_claim"] = (not args.core_k_probe and not any(codes) and
                                                     comparison["output_parity_exact"] and
                                                     comparison["repeatability_exact"])
    (root / "comparison.json").write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2), flush=True)
    raise SystemExit(any(codes))


if __name__ == "__main__":
    main()
