# Main-table evaluation

The input files contain the paper's fixed token IDs, prompt IDs, EOS IDs, and
task stops for each checkpoint. `manifest.json` records their SHA-256 hashes.
HumanEval+ uses 164 prompts; MBPP+, MATH500, BBH, and GSM8K use 128 each.
Selection and generation use seed 1234. BBH covers all 27 subtasks.

Prompts retain the task's few-shot context and the checkpoint's chat template.
The context limit is 2,048 tokens; prompts are left-truncated to 1,023 tokens
to reserve the 1,024-token generation budget. Generation uses temperature 0,
normal EOS, and task stops.

```bash
python scripts/benchmark_main.py \
  --model-root models --models ouro-2.6b --gpus 0 \
  --output results/main
```

Omit `--models` to evaluate all six non-Thinking checkpoints. `--gpus 0 1`
distributes paired sessions across two GPUs; each AR/LoopAhead pair uses the
same GPU. Each session serves requests
sequentially, excludes two warmup requests, and evaluates all five tasks.
The default is three repeats of both native AR and LoopAhead; use
`--methods loopahead` to measure LoopAhead alone. `--dry-run` prints the plan.

`--resume` continues an interrupted run with the same code, settings, and
checkpoints. Completed sessions are checked against their saved file hashes;
incomplete attempts are retained and rerun. For a short check, add
`--models ouro-1.4b --tasks humaneval-plus --repeats 1 --limit 2`.

Each session saves its server log, launch command, configuration, raw outputs,
finish reasons, and timing counters. The root `summary.csv` reports per-task
throughput, speedup over paired AR, and mean accepted length
`gamma_cycle = (S/K) * decode_tokens / pipeline_cycles`.
Rates pool decode tokens and time after the first completion token. Model means
weight the five tasks equally; repeated runs are averaged after pairing.

The model directory names are the final component of each Hugging Face ID,
for example `models/Ouro-2.6B` and
`models/Recurrent-Llama-3.2-train-recurrence-32`. The script combines the
standard [profiles](../loopahead/profiles.json) with
[paper overrides](paper_overrides.json) for the measured Ouro-2.6B and Huginn
trees. These settings apply to both methods in each pair. Launch records and
the resume protocol include the resolved profile and environment.

The [paper results](results/README.md) include all six methods for all 30
model/task pairs, with a compact CSV of model means.

For another GPU, pass `--env LOOPAHEAD_RAVEN_TREE_COST_ADMISSION=off` to disable
OLMo's bundled 3090 calibration, or pass a matching cost profile with
`--env LOOPAHEAD_RAVEN_TREE_COST_PROFILE=/path/to/profile.json`.

Input sources: [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus),
[MBPP+](https://huggingface.co/datasets/evalplus/mbppplus),
[MATH500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
[BBH](https://huggingface.co/datasets/SaylorTwift/bbh), and
[GSM8K](https://huggingface.co/datasets/openai/gsm8k).
