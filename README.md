# LoopAhead

**[Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2611.40037)**

Ziyang Ma, Zihong Zhang, Tinghao Dong, Zuchao Li, Lefei Zhang · Wuhan University

[arXiv](https://arxiv.org/abs/2611.40037) · [Preprint: 12 October 2026](https://openreview.net/forum?id=kwTFlHbCax) · [Results](#results) · [Quick start](#quick-start) · [Evaluation](#main-table-evaluation) · [Citation](#citation)

LoopAhead is a training-free speculative decoder for **looped and recurrent
transformers**, implemented in SGLang. It uses early-loop predictions to extend
contextual draft trees and advances multiple tokens through the recurrent
pipeline. The full-depth target model verifies the output. Supported models
include Ouro, Huginn, Raven-Llama, recurrent TinyLlama, and recurrent OLMo.

![LoopAhead framework: early-loop readouts supply contextual candidates, intermediate readouts correct branches, and full-depth verification commits tokens.](assets/framework.png)

## Results

Mean decode speedup over native SGLang AR on RTX 3090, with greedy decoding
and normal EOS. HumanEval+, MBPP+, MATH500, BBH, and GSM8K have equal weight.

| Model | SSSD | NGRAM | RACER | WFD | LoopSpec | LoopAhead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro-1.4B | 1.17× | 1.87× | 2.33× | 2.71× | 2.94× | **3.75×** |
| Ouro-2.6B | 1.26× | 1.93× | 2.63× | 3.10× | 3.36× | **4.82×** |
| Huginn | 1.27× | 1.51× | 2.13× | 3.01× | 4.25× | **4.81×** |
| Raven-Llama | 2.04× | 1.69× | 2.01× | 4.67× | 5.92× | **7.18×** |
| TinyLlama | 2.72× | 1.75× | 2.23× | 5.71× | 7.09× | **7.97×** |
| OLMo-2 | 1.64× | 2.30× | 2.43× | 4.25× | 5.44× | **7.10×** |

These are the paper's main-table results. LoopSpec uses its best tuned
configuration; LoopSpec and LoopAhead average three paired runs.
[Per-task results](benchmarks/results/main.csv) and
[model means](benchmarks/results/model_means.csv) include acceptance lengths.

## Quick start

Use Python 3.11, a CUDA-enabled PyTorch 2.11 environment, and a C++ compiler.
The package pins SGLang 0.5.14 and Transformers 5.8.1.

```bash
git clone https://github.com/whucs21Mzy/loopahead.git
cd loopahead
python -m pip install -e .

hf download ByteDance/Ouro-2.6B --local-dir models/Ouro-2.6B
CUDA_VISIBLE_DEVICES=0 loopahead \
  --model-path models/Ouro-2.6B --profile ouro-2.6b \
  --served-model-name ouro-2.6b --port 30000
```

In another terminal:

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouro-2.6b","messages":[{"role":"user","content":"Explain recurrent transformers in two sentences."}],"temperature":0,"max_tokens":128}'
```

The default profiles use two tree budgets: 8 nodes / depth 6 for Ouro and
Huginn, and 16 nodes / depth 12 for Raven-Llama, TinyLlama, and OLMo.
Recurrent profiles use SGLang's batch-invariant deterministic kernels.

Add `--method ar` to serve native SGLang AR with the same model and kernel
profile. Tree and readout options are available through `loopahead --help`.

## Models

Ouro repeats its entire layer stack four times. The other models run a
prelude once, repeat a shared core 32 times, and finish with a coda once.
For example, `2 + (4 × 32) + 2` means two prelude layers, a four-layer core
repeated 32 times, and two coda layers.

`q1` and `q2` count completed loops at the early readouts. For Huginn,
`4 / 12` reads after core iterations 4 and 12; FINAL follows iteration 32
and the coda. The pipeline advances `K = q1` loops per stage, with `S/K`
stages for a target that executes `S` loops.

| Profile | Checkpoint | Target layers: prelude + core × loops + coda | q1 / q2 (loops) | Tree nodes / depth |
| --- | --- | --- | ---: | ---: |
| `ouro-1.4b` | [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) | 24 × 4 | 1 / 2 | 8 / 6 |
| `ouro-2.6b` | [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) | 48 × 4 | 1 / 2 | 8 / 6 |
| `huginn` | [Huginn](https://huggingface.co/tomg-group-umd/huginn-0125) | 2 + (4 × 32) + 2 | 4 / 12 | 8 / 6 |
| `raven-llama` | [Recurrent-Llama-3.2](https://huggingface.co/smcleish/Recurrent-Llama-3.2-train-recurrence-32) | 4 + (6 × 32) + 4 | 4 / 8 | 16 / 12 |
| `tinyllama` | [Recurrent-TinyLlama-3T](https://huggingface.co/smcleish/Recurrent-TinyLlama-3T-train-recurrence-32) | 4 + (8 × 32) + 4 | 4 / 8 | 16 / 12 |
| `olmo` | [Recurrent-OLMo-2](https://huggingface.co/smcleish/Recurrent-OLMo-2-0425-train-recurrence-32) | 4 + (6 × 32) + 4 | 4 / 8 | 16 / 12 |

The 8-node tree reserves 2 nodes for side branches; the 16-node tree reserves
4. Both use expansion breadth 4. Each model uses one profile across all tasks.

The profiles `ouro-1.4b-thinking` and `ouro-2.6b-thinking` support
[Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking) and
[Ouro-2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking).
All settings are in [profiles.json](loopahead/profiles.json).

OLMo includes an RTX 3090 cost calibration. On another GPU, set
`LOOPAHEAD_RAVEN_TREE_COST_ADMISSION=off` when launching the server, or supply
a matching cost profile through `LOOPAHEAD_RAVEN_TREE_COST_PROFILE`.

## Main-table evaluation

[The evaluation script](scripts/benchmark_main.py) runs the six non-Thinking
models on HumanEval+, MBPP+, MATH500, BBH, and GSM8K. Fixed inputs and task
stops are included: 164 prompts for HumanEval+ and 128 for each other task.
It loads the paper's measured settings through
[paper overrides](benchmarks/paper_overrides.json), including the tuned
Ouro-2.6B and Huginn trees.

```bash
python scripts/benchmark_main.py \
  --model-root models --models ouro-2.6b --gpus 0 \
  --output results/main
```

Omit `--models` to run all six models; add GPU IDs to distribute the paired
sessions. Each AR/LoopAhead pair runs on the same GPU. Defaults are three
repeats, seed 1234, temperature 0, normal EOS, and generation/context limits of
1,024/2,048 tokens. Use `--methods loopahead` to run only our method.

Results include raw outputs, decode throughput, AR-relative speedup, and mean
accepted length (`gamma_cycle`). `summary.csv` contains per-task results;
`model_means.csv` weights tasks equally. See [evaluation details](benchmarks/README.md)
for input checks, warmup, short runs, and resuming.

For an already running server and your own tokenized inputs:

```bash
loopahead-benchmark --inputs inputs.jsonl --server-log server.log \
  --output results/custom
```

Each input row contains `input_ids`, with optional `prompt_id`, `eos_token_ids`,
and `until`. Redirect the server's output to `server.log` before running this
command.

## Code

- [engine](loopahead/engine): candidate memory, draft trees, verification, and recurrent execution.
- [modeling](loopahead/modeling): model adapters and kernels.
- [server](loopahead/server): SGLang scheduling and generation metrics.
- [tests](tests): decoding invariants, tree state, and public interfaces.

Run the checks with `python -m pip install -e '.[test]'` and `python -m pytest`.

## Citation

```bibtex
@misc{ma2026meet,
  title  = {Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers},
  author = {Ziyang Ma and Zihong Zhang and Tinghao Dong and Zuchao Li and Lefei Zhang},
  year   = {2026},
  eprint = {2611.40037},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url    = {https://arxiv.org/abs/2611.40037}
}
```

Machine-readable metadata is available in [CITATION.cff](CITATION.cff).

## Acknowledgements

LoopAhead builds on [SGLang](https://github.com/sgl-project/sglang) and
[LoopSpec](https://github.com/kaist-flexml-lab/loopspec). The continuation
automaton derives from [RACER](https://github.com/hkr04/RACER) through
[ECHO](https://github.com/whucs21Mzy/ECHO); the fused Ouro RMSNorm kernel adapts
[FlashInfer](https://github.com/flashinfer-ai/flashinfer).
