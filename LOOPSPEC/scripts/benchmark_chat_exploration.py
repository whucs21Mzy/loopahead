"""Bounded normal-EOS exploration on three explicitly assigned GPUs.

Every worker runs one model at a time, preserves full output/metrics, compares
IDs with a fresh same-GPU LoopSpec control, and confirms its best candidate on
all prompts. Search measurements are not full benchmark accuracy or matched
HF timings. No software agent delegation is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from raven_chat_quality import CASES, answer_quality
from run_matched_raven_ouro_3k import REPO, arm_spec, clean_env
from run_raven_parity_short import first_difference

GSM8K = REPO / "results/gsm8k_full_native_vs_q1tree32d6_gate4_20260926_gpu9/hf_datasets_cache/gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866/gsm8k-test.arrow"
SCREEN_IDS = [1, 2, 3, 6, 7]


def write_json(path, value):
    # Replace an owned generated report atomically, never a source/input file.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def source_digest():
    files = sorted((REPO/"sglang_recurrent").rglob("*.py"))
    files += [Path(__file__).resolve(), REPO/"scripts/benchmark_q1_tree_memory.py"]
    return hashlib.sha256(b"".join(str(p.relative_to(REPO)).encode()+p.read_bytes() for p in files)).hexdigest()


def make_manifests(root):
    from datasets import Dataset
    from transformers import AutoTokenizer
    dataset = Dataset.from_file(str(GSM8K))
    cases = [dict(CASES[0], suite="arithmetic"), dict(CASES[1], suite="arithmetic")]
    for index in (0, 2, 3, 5):
        row = dataset[index]
        answer = int(row["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
        cases.append({"name": f"gsm8k_{index}", "suite": "arithmetic", "dataset_index": index,
                      "question": row["question"]+" Show brief reasoning, then end with 'Final answer: <number>'.",
                      "expected": [answer]})
    cases += [
        {"name": "code_dedup", "suite": "mixed", "expected": None,
         "question": "Write a short Python function that removes duplicates from a list while preserving order. Explain its time complexity and give one small example. Do not write a long tutorial."},
        {"name": "pipeline_explanation", "suite": "mixed", "expected": None,
         "question": "In about 100 words, explain why a pipeline can have fewer cycles yet run slower. Include a concrete example involving expensive extra work and resource contention."},
    ]
    write_json(root/"cases.json", cases)
    for model_name, folder in (("raven", "huginn-0125"), ("ouro", "Ouro-1.4B")):
        model = REPO/"models"/folder
        tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=True)
        config = json.loads((model/"config.json").read_text())
        generation = json.loads((model/"generation_config.json").read_text()) if (model/"generation_config.json").exists() else config
        eos = generation.get("eos_token_id", config["eos_token_id"])
        eos = [eos] if isinstance(eos, int) else eos
        # Model-owned EOS plus explicit chat turn boundary; never force length.
        turn = tokenizer.convert_tokens_to_ids("<|im_end|>") if model_name == "ouro" else None
        stop = sorted(set(eos + ([turn] if turn is not None and turn != tokenizer.unk_token_id else [])))
        for normalize in ([False, True] if model_name == "ouro" else [False]):
            rows = []
            for index, case in enumerate(cases):
                messages = [{"role": "system", "content": "You are a helpful assistant."},
                            {"role": "user", "content": case["question"]}]
                official = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                # Label this diagnostic explicitly; it is NOT the stored template.
                rendered = official.replace("\\n", "\n") if normalize else official
                rows.append({**case, "prompt_id": index, "messages": messages,
                             "text": rendered, "input_ids": tokenizer.encode(rendered, add_special_tokens=False),
                             "eos_token_ids": stop, "model_eos_ids": eos,
                             "template_variant": "normalized_literal_newlines" if normalize else "official_exact",
                             "official_literal_backslash_n_count": official.count("\\n"),
                             "official_actual_newline_count": official.count("\n")})
            write_json(root/f"{model_name}{'_normalized' if normalize else ''}_prompts.json", rows)


def candidate(name, **kwargs):
    return {"name": name, "arm": "fusion", "mode": "online16", "K": 4, "nodes": 16,
            "depth": 14, "layout": "spine", "reserve": 2, "gate": 2,
            "warmup": 32, "updates": "q1", "env": {}, **kwargs}


def jobs(family):
    control = candidate("loopspec", arm="loopspec", updates="")
    base = candidate("fusion_q1_16d14")
    if family == "trees":
        return [candidate("sglang", arm="sglang", updates=""), control, base,
                candidate("chain4d4", mode="online4", nodes=4, depth=4, layout="chain", reserve=0),
                candidate("spine8d6", mode="online8", nodes=8, depth=6),
                candidate("breadth8d4", mode="online8", nodes=8, depth=4, layout="breadth", reserve=0),
                candidate("breadth16d6", depth=6, layout="breadth", reserve=4),
                candidate("spine16d6_gate3", depth=6, reserve=4, gate=3),
                candidate("chain8d8", mode="online8", nodes=8, depth=8, layout="chain", reserve=0)]
    if family == "wavefront":
        return [control, base,
                candidate("q1_q2_updates", updates="q1,q2"),
                candidate("q1_q2_final_updates", updates="q1,q2,final"),
                candidate("q1_q2_committed", updates="q1,q2", committed_only=True),
                candidate("committed_ngram_only", updates="", history_only=True),
                candidate("native_K2", arm="loopspec", K=2, updates=""),
                candidate("native_K8", arm="loopspec", K=8, updates=""),
                candidate("small_tree_K8", K=8, mode="online8", nodes=8, depth=4, layout="spine", gate=3),
                candidate("small_tree_q1_only", mode="online8", nodes=8, depth=6, q1_only=True),
                candidate("small_tree_wide16", mode="online8", nodes=8, depth=6,
                          env={"LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS": "16"}),
                candidate("small_tree_two_cycle", mode="online8", nodes=8, depth=6,
                          env={"LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE": "1"}),
                candidate("small_tree_core_carry", mode="online8", nodes=8, depth=6,
                          env={"LOOPSPEC_RAVEN_ORDINARY_CORE_K": "1", "LOOPSPEC_RAVEN_ORDINARY_K_CARRY": "1",
                               "LOOPSPEC_RAVEN_ORDINARY_K_MAX_WIDTH": "64"}),
                candidate("small_block_frontier", mode="online8commit", nodes=8, depth=6,
                          block_min=4, env={"LOOPSPEC_RAVEN_BLOCK_CACHE_ONLY": "0",
                                           "LOOPSPEC_RAVEN_CAUSAL_BLOCK_POLICY": "frontier",
                                           "LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_MAX_LANES": "2"})]
    if family == "ouro":
        return [candidate("sglang", arm="sglang", K=1, updates=""),
                candidate("loopspec", arm="loopspec", K=1, updates=""),
                candidate("fusion_previous", K=1, mode="online16commitlogits", warmup=0, updates=""),
                candidate("fusion_q1", K=1, mode="online16commitlogits", warmup=0),
                candidate("sglang_normalized", arm="sglang", K=1, updates="", normalized=True),
                candidate("loopspec_normalized", arm="loopspec", K=1, updates="", normalized=True),
                candidate("fusion_q1_normalized", K=1, mode="online16commitlogits", warmup=0, normalized=True),
                candidate("fusion_forced_control", K=1, mode="online16commitlogits", warmup=0, forced=True)]
    raise ValueError(family)


def build_command(root, out, gpu, family, spec, *, rounds, ids, cap):
    model = "ouro14" if family == "ouro" else "raven"
    default_mode, env, opts = arm_spec(model, spec["arm"])
    mode = spec["mode"] if spec["arm"] == "fusion" else default_mode
    manifest = root/f"{'ouro' if family == 'ouro' else 'raven'}{'_normalized' if spec.get('normalized') else ''}_prompts.json"
    rows = json.loads(manifest.read_text())
    opts[opts.index("--first")+1] = str(spec["K"])
    if spec.get('model_path'):
        opts[opts.index('--model')+1] = str(spec['model_path'])
    if 'second' in spec:
        opts[opts.index('--second')+1] = str(spec['second'])
    memory_fraction = float(spec.get("mem_fraction_static", 0.55))
    if not 0 < memory_fraction < 1:
        raise ValueError('benchmark memory fraction must be in (0, 1)')
    opts[opts.index("--mem-fraction-static")+1] = str(memory_fraction)
    if spec.get('context_length') is not None:
        context_length = spec['context_length']
        if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length < 1:
            raise ValueError('benchmark context capacity must be a positive integer')
        opts += ['--context-length', str(context_length)]
    if spec.get('prefill_buffer_tokens') is not None:
        tokens = spec['prefill_buffer_tokens']
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise ValueError('benchmark prefill buffer capacity must be a positive integer')
        opts += ['--prefill-buffer-tokens', str(tokens)]
    if family != "ouro":
        env.update({"LOOPSPEC_RAVEN_POSITION_SEED": "0", "LOOPSPEC_RAVEN_FUSED_ROPE": "1",
                    "LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM": "1"})
        opts.append("--deterministic-inference")
    if spec["arm"] == "fusion":
        env.update({"LOOPSPEC_Q1_TREE_REBALANCE16": "0", "LOOPSPEC_Q1_TREE_SPINE_RESERVE": str(spec["reserve"]),
                    "LOOPSPEC_Q1_TREE_LAYOUT": spec["layout"], "LOOPSPEC_Q1_TREE_SHAPE_STATS": "1",
                    "LOOPSPEC_ECHO_UPDATE_LEVELS": spec["updates"]})
        for flag, value in (("--tree-depth", spec["depth"]), ("--min-mean-accepted", spec["gate"]),
                            ("--block-min-tokens", spec.get("block_min", 6))):
            opts[opts.index(flag)+1] = str(value)
        if 'history_support' in spec:
            opts[opts.index('--min-history-support')+1] = str(spec['history_support'])
        if family != "ouro" and "commit" not in mode:
            # The block option is inactive but still validated by benchmark.
            opts[opts.index("--block-min-tokens")+1] = str(min(6, spec["depth"]))
        if family != "ouro":
            opts += ["--tree-decode-attention", "--tree-warmup-tokens", str(spec["warmup"])]
            env.update({"LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS": "64",
                        "LOOPSPEC_RAVEN_Q1_TREE_MIN_PARENT_ACCEPT": "0.65",
                        "LOOPSPEC_ORDINARY_WAIT_AUDIT": "0"})
    env.update(spec["env"])
    command = [sys.executable, "scripts/benchmark_q1_tree_memory.py", "--gpu", str(gpu),
               "--port", str(49100+gpu), "--rounds", str(rounds), "--lengths", str(cap),
               "--modes", mode, "--prompt-manifest", str(manifest), "--save-output-ids",
               "--server-timeout", "1500", "--request-timeout", "240",
               "--triton-kv-splits", str(spec.get('triton_kv_splits', 1)), "--output", str(out), *opts]
    command += ['--temperature', str(spec.get('temperature', 0)),
                '--sampling-seed', str(spec.get('sampling_seed', 1234))]
    if not spec.get("forced"):
        command += ["--respect-eos", "--eos-token-ids", *map(str, rows[0]["eos_token_ids"])]
    if ids:
        command += ["--prompt-ids", *map(str, ids)]
    if spec.get("q1_only"):
        command += ["--q1-only"]
    if spec['arm'] == 'fusion' and mode in {'online4', 'online8', 'online12', 'online16', 'online32'}:
        command += ['--tree-nodes', str(spec['nodes'])]
    if spec.get("committed_only"):
        command += ["--committed-logits-only"]
    if spec.get("history_only"):
        command += ["--history-only"]
    if spec.get("tree_decode_attention") and "--tree-decode-attention" not in command:
        command += ["--tree-decode-attention"]
    return command, env, mode, rows


def repetition(ids):
    grams = [tuple(ids[i:i+8]) for i in range(max(0, len(ids)-7))]
    return (len(grams)-len(set(grams)))/len(grams) if grams else 0


def summarize_records(records, cases, reference=None):
    ref = {r["prompt_id"]: r for r in reference or []}
    rows = []
    for row in records:
        case = cases[row["prompt_id"]]
        quality = answer_quality(row["text"], case["expected"]) if case["expected"] is not None else {
            "answer_status": "not_scored", "manual_review_required": True}
        eos_index = next((i for i, token in enumerate(row["output_ids"]) if token in case["eos_token_ids"]), None)
        comparison = None if row["prompt_id"] not in ref else first_difference(ref[row["prompt_id"]]["output_ids"], row["output_ids"])
        rows.append({"prompt_id": row["prompt_id"], "round": row["round"], "name": case["name"],
                     "suite": case["suite"], "quality": quality, "text": row["text"],
                     "output_tokens": len(row["output_ids"]), "finish_reason": row["finish_reason"],
                     "natural_stop": row["finish_reason"].get("type") == "stop",
                     "repeated_8gram_fraction": repetition(row["output_ids"]),
                     "first_chat_stop_index": eos_index,
                     "post_chat_stop_tokens": len(row["output_ids"])-eos_index-1 if eos_index is not None else 0,
                     "first_difference": comparison,
                     "prompt_ids_exact": ref[row["prompt_id"]]["prompt_token_ids"] == row["prompt_token_ids"] if ref else None,
                     "wall_seconds": row["wall_seconds"], "metrics": row["metrics"]})
    seconds = sum(r["metrics"]["decode_seconds"] for r in rows)
    natural = [r for r in rows if r["natural_stop"]]
    natural_seconds = sum(r["metrics"]["decode_seconds"] for r in natural)
    report = {"requests": rows, "tok_s": sum(r["metrics"]["decode_tokens"] for r in rows)/seconds if seconds else None,
              "natural_eos_tok_s": sum(r["metrics"]["decode_tokens"] for r in natural)/natural_seconds if natural_seconds else None,
              "natural_stop_requests": len(natural), "length_limited_requests": len(rows)-len(natural),
              "mean_cycles": sum(r["metrics"].get("pipeline_cycles", 0) for r in rows)/len(rows),
              "mean_wall_seconds": sum(r["wall_seconds"] for r in rows)/len(rows),
              "parity_exact": all(r["prompt_ids_exact"] and r["first_difference"] is None for r in rows) if ref else None}
    for key in ("recurrent_rows", "q1_tree_calls", "q1_tree_accepted", "q1_tree_reused_rows",
                "ordinary_core_graph_launches", "ordinary_causal_extra_finals",
                "ordinary_q1_topk_rows", "ordinary_q2_topk_rows", "q1_block_calls", "q1_block_accepted"):
        report[key] = sum(r["metrics"].get(key, 0) for r in rows)
    return report


def run_one(root, gpu, family, spec, phase, rounds, ids, cap, reference=None):
    if source_digest() != json.loads((root/"manifest.json").read_text())["source_digest"]:
        raise RuntimeError("serving source changed during exploration; do not mix revisions")
    out = root/f"gpu{gpu}_{family}"/phase/spec["name"]
    out.mkdir(parents=True, exist_ok=False)
    command, env, mode, cases = build_command(root, out, gpu, family, spec, rounds=rounds, ids=ids, cap=cap)
    status = {"spec": spec, "gpu": gpu, "family": family, "phase": phase, "state": "running",
              "started": time.time(), "command": command, "explicit_env": {k:v for k,v in env.items() if k.startswith("LOOPSPEC_")}}
    write_json(out/"status.json", status)
    print(f"START gpu{gpu} {phase} {spec['name']}", flush=True)
    with (out/"runner.log").open("w") as log:
        result = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    status.update(returncode=result.returncode, state="complete" if not result.returncode else "failed", ended=time.time())
    path = out/mode/"requests.json"
    records = json.loads(path.read_text()) if path.exists() else []
    if records:
        status.update(summarize_records(records, cases, reference))
    expected = rounds * (len(ids) if ids else len(cases))
    status["records_complete"] = len(records) == expected
    status["eligible"] = (not result.returncode and status["records_complete"]
                          and status.get("parity_exact", True) is not False and not spec.get("forced"))
    write_json(out/"status.json", status)
    print(json.dumps({k:v for k,v in status.items() if k in ("spec", "tok_s", "mean_cycles", "eligible", "state", "parity_exact", "natural_stop_requests")}), flush=True)
    return status, records


def worker(root, gpu, family):
    manifest = json.loads((root/"manifest.json").read_text())
    if source_digest() != manifest["source_digest"]:
        raise RuntimeError("serving source changed since exploration launch")
    env = clean_env()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    subprocess.run([sys.executable, "scripts/audit_raven_silu.py", "--output",
                    str(root/f"gpu{gpu}_operator.json"), "--fail-on-instability"], env=env, cwd=REPO, check=True,
                   stdout=subprocess.DEVNULL)
    reports, reference, normalized_reference = [], None, None
    for spec in jobs(family):
        compare = normalized_reference if spec.get("normalized") else reference
        status, records = run_one(root, gpu, family, spec, "screen", 1, SCREEN_IDS,
                                  manifest["cap"], compare)
        reports.append(status)
        if spec["name"] == "loopspec" and not status["returncode"]:
            reference = records
        if spec["name"] == "loopspec_normalized" and not status["returncode"]:
            normalized_reference = records
        write_json(root/f"gpu{gpu}_{family}/screen.json", reports)
    # Independent, full-prompt two-round confirmation, including an equally
    # fresh control. Exploratory winners are labelled selected, not unbiased.
    choices = [r for r in reports if r["eligible"] and r["spec"]["arm"] == "fusion"
               and not r["spec"].get("normalized") and r.get("parity_exact")]
    if choices and family != "ouro":
        best = max(choices, key=lambda r: r["tok_s"])
        control = jobs(family)[1] if family == "trees" else jobs(family)[0]
        baseline, ref = run_one(root, gpu, family, control, "confirmation", 2, None, manifest["cap"])
        winner, _ = run_one(root, gpu, family, best["spec"], "confirmation", 2, None, manifest["cap"], ref)
        write_json(root/f"gpu{gpu}_{family}/confirmation.json", {"selected_from_screen": best["spec"],
            "baseline": baseline, "winner": winner,
            "speedup": winner["tok_s"]/baseline["tok_s"] if winner.get("eligible") and winner.get("tok_s") else None})
    write_json(root/f"gpu{gpu}_{family}/done.json", {"ended": time.time(), "family": family})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=384)
    parser.add_argument("--gpus", type=int, nargs=3, default=[5, 8, 9])
    parser.add_argument("--worker", choices=("ouro", "trees", "wavefront"))
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker:
        if args.gpu is None:
            parser.error("worker requires --gpu")
        worker(root, args.gpu, args.worker)
        return
    if len(set(args.gpus)) != 3 or args.cap < 128:
        parser.error("three distinct GPUs and cap >=128 required")
    root.mkdir(parents=True, exist_ok=False)
    make_manifests(root)
    write_json(root/"manifest.json", {"started": time.time(), "gpus": args.gpus, "cap": args.cap,
        "screen_prompt_ids": SCREEN_IDS, "confirmation_rounds": 2, "source_digest": source_digest(),
        "normal_eos": True, "forced_control_explicitly_excluded": True,
        "not_full_benchmark_accuracy": True, "families": ["ouro", "trees", "wavefront"]})
    processes = []
    for gpu, family in zip(args.gpus, ("ouro", "trees", "wavefront"), strict=True):
        log = (root/f"gpu{gpu}_{family}.log").open("w")
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--output", str(root),
                                 "--worker", family, "--gpu", str(gpu)], cwd=REPO, stdout=log,
                                stderr=subprocess.STDOUT, env=clean_env())
        log.close()
        processes.append((gpu, family, proc))
        print(f"START worker GPU{gpu}: {family}, pid={proc.pid}", flush=True)
    completed = [{"gpu": gpu, "family": family, "returncode": proc.wait()}
                 for gpu, family, proc in processes]
    write_json(root/"workers_complete.json", completed)
    print(json.dumps(completed), flush=True)


if __name__ == "__main__":
    main()
