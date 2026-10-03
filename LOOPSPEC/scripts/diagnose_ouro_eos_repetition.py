"""Probe whether respecting EOS changes the saved short-prompt Ouro outputs."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from benchmark_q1_tree_memory import http_json, ready
from run_matched_raven_ouro_3k import clean_env, REPO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = clean_env()
    env["CUDA_VISIBLE_DEVICES"] = "9"
    command = ["timeout", "--signal=TERM", "--kill-after=30s", "300s",
               str(REPO / ".venv/bin/python"), "-m", "sglang_recurrent.server",
               "--model", "models/Ouro-1.4B", "--port", "48309", "--host", "127.0.0.1",
               "--random-seed", "0", "--dtype", "bfloat16", "--mem-fraction-static", "0.55",
               "--cuda-graph-max-bs-decode", "1"]
    url = "http://127.0.0.1:48309"
    with (args.output / "server.log").open("w") as log:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(180):
                if ready(url + "/health"):
                    break
                if process.poll() is not None:
                    raise RuntimeError("Ouro EOS audit server exited during startup")
                time.sleep(1)
            else:
                raise TimeoutError("Ouro EOS audit server startup timeout")
            root = Path("results/raven_ouro14_matched_3k_20261001/ouro14/gpu9")
            rows = []
            for suite, modepath in (("arithmetic", "fusion/online16commitlogits"),
                                    ("mixed", "sglang/native_sglang")):
                saved = json.loads((root / suite / modepath / "requests.json").read_text())[0]
                for ignore_eos in (False, True):
                    response = http_json(url + "/generate", {
                        "input_ids": saved["prompt_token_ids"], "return_prompt_token_ids": True,
                        "sampling_params": {"temperature": 0, "max_new_tokens": 128,
                                            "ignore_eos": ignore_eos}}, timeout=90)
                    record = {"suite": suite, "ignore_eos": ignore_eos,
                              "prompt_token_ids": saved["prompt_token_ids"],
                              "text": response.get("text"), "output_ids": response.get("output_ids"),
                              "meta_info": response.get("meta_info")}
                    rows.append(record)
                    (args.output / "requests.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
                    print(json.dumps({"suite": suite, "ignore_eos": ignore_eos,
                        "completion_tokens": record["meta_info"].get("completion_tokens"),
                        "finish_reason": record["meta_info"].get("finish_reason"),
                        "text": record["text"]}, ensure_ascii=False), flush=True)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == "__main__":
    main()
