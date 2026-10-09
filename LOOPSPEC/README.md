# LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers

[Paper](https://arxiv.org/pdf/2609.17184) | [Project Page](https://langq1225.github.io/loopspec/) | [Getting Started](#getting-started) | [Reproducing Benchmarks](#reproducing-benchmarks) | [Inference](#inference)

Accelerate Ouro and Raven inference using the model's own intermediate predictions. LoopSpec drafts upcoming tokens while verifying earlier ones, reusing work across recurrent steps.

- **Use existing checkpoints.** No training or separate draft model required.
- **Keep the target model's behavior.** Supports lossless greedy decoding and sampling.
- **Run through SGLang.** Includes an inference server, a streaming demo, and benchmark scripts.

LoopSpec achieves **up to 6.83× decoding speedup**. See the [paper](https://arxiv.org/pdf/2609.17184) for results and the method.

https://github.com/user-attachments/assets/596fa1bf-07aa-479a-8362-51b1c3d79958

## Getting Started

For this ECHO–LoopSpec fork, use the private repository and follow
[cross-server reproduction](docs/cross_server_reproduction.md). It covers
the pinned environment, separate model downloads, GPU selection, long-output
screening and full output-ID/ownership audits; do not copy an existing `.venv`.

For matched T0 component studies, see [aligned n-gram, q1-logit and block
ablations](docs/aligned_ablations.md). It includes server-local configuration
export, a common full-fusion control, normal-EOS metrics and separate
speed-only versus diagnostic runs.

The [2026-10-09 q1 ablation handoff](docs/q1_update_handoff_20261009.md)
records 34 completed and 6 pending groups, exports exact remaining inputs and
profiles, and provides explicit target-host replay. Source-host GPU execution
is blocked. Existing measurements and negative timing contrasts are preserved.

Requires **Linux x86-64, Python 3.11, `uv`, and an NVIDIA GPU** with a compatible CUDA environment. Dependencies are pinned in [pyproject.toml](pyproject.toml) and `uv.lock`.

```bash
git clone https://github.com/kaist-flexml-lab/loopspec.git
cd loopspec
uv sync --locked --no-dev
```

Download the model checkpoints used in the benchmarks:

```bash
uv run --locked --no-dev download.py
```

## Reproducing Benchmarks

The benchmark runner compares baseline and LoopSpec through `lm-evaluation-harness`. It uses **Docker Compose and the NVIDIA Container Toolkit** to build and launch the inference and evaluation containers. The [Dockerfile](Dockerfile) provides the CUDA 13.3 environment.

Choose an experiment, download its models, and update its `gpus` list for your machine (for example, `gpus: [0]`). Remove models or tasks from the YAML to run a smaller comparison.

| Experiment | Tasks |
| --- | --- |
| [Math](experiments/110-speed-math.yaml) | GSM8K, MATH-500 |
| [Thinking models](experiments/111-speed-math-chat.yaml) | GSM8K, MATH-500, AIME 2024/2025; greedy and sampling |
| [Code generation](experiments/112-speed-coding.yaml) | HumanEval+, MBPP+ |
| [General reasoning](experiments/113-speed-general.yaml) | BBH |

Create the shared cache volume once, then launch an experiment:

```bash
docker volume create pipelined-model-cache
uv run --locked --no-dev python benchmark.py run experiments/110-speed-math.yaml
```

Each job saves evaluation outputs, generation traces, and server logs under `results/<model>/<task>/<configuration>/`. Summarize completed runs with:

```bash
uv run --locked --no-dev python benchmark.py report results
```

For comparable latency measurements, keep `max_running_requests: 1` and `num_concurrent: 1`. Baseline accuracy runs are provided separately for [base models](experiments/100-accuracy-base.yaml) and [thinking models](experiments/101-accuracy-thinking.yaml). Prompting and token budgets are configured in [experiments/tasks.yaml](experiments/tasks.yaml).

## Inference

### Recurrent TinyLlama-3T: full S32 Raven adaptation

`models/Recurrent-TinyLlama-3T-train-recurrence-32` contains **844,171,264
parameters** in one FP32 `model.safetensors` file. Its released forward is
Llama-style **pre-norm**, despite the `SandwichBlock` class label: hidden2048,
intermediate5632,32 Q /4 KV heads of width64,4 prelude layers,8 shared core
layers and4 coda layers. Full S32 uses **264 logical attention/KV roles**.
The ordinary and tree runtime keeps those recurrence roles separate; it does
not transplant Huginn's core-layer count or OLMo's trained Q/K norms.
RoPE is unscaled half-pair Llama rotation with theta10000, not the stale
`rope_base=500000` field. Final normalization occurs after coda, not on entry.

Runtime tokenizer alignment uses **BOS1 / EOS2 / no PAD** instead of the
out-of-vocabulary Huginn IDs in the downloaded configs. This is a base
completion model with **no official chat template**. Neither the checkpoint
config, tokenizer files nor the released forward/cache source is edited.
The strict independent reference loader now supports both single-file and
sharded safetensors, checking every trained tensor and shape in both formats.

`configs/raven_tinyllama_s32_k8.json` explicitly extends the current Raven
profile, with S32/K8/q2=16,tree8/depth6/gate2,warmup32. It retains ordinary
causal wide batches, K-step carry, two-source adapter, invariant projections,
early q1 top-k updates, sibling q1 reuse, committed FINAL-prefix readout and
**joined core/K/post CUDA graphs**. Accepted q1 inputs enter the ordinary
remaining recurrence and are submitted only after FINAL selection. The old
independent target-block execution path is not needed. Model geometry is
checked before selecting this profile. OLMo-specific width tuning is not
enabled, and this shared starting configuration is not claimed to be a
TinyLlama-tuned optimum.

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/benchmark_raven_final_work.py \
    --model models/Recurrent-TinyLlama-3T-train-recurrence-32 \
    --preset configs/raven_tinyllama_s32_k8.json \
    --root results/tinyllama_new --gpu 9 --context-length 2048 \
    --cap 512 --rounds 2 --arms sglang,loopspec_kernels,fusion_off
```

Choose an idle GPU other than6 and a new results directory. All controls use
the same S32, BF16 kernels, raw tokenizer-BOS prompts and normal EOS. Capacity
must fit prompt, requested output and the speculative frontier within2048;
no implicit context extension or truncation is performed. The benchmark
archives source and saves complete `*_outputs.txt`, `*_outputs.json`, cycle
and actual core-work counters. Its position-seed0 initializer is an explicit
**diagnostic RNG-isolation policy**, not the released global-RNG policy.
Independent HF runs keep these policies labelled separately.

In `results/tinyllama_layers_bf16_gpu8_20261005_v1/`, strict loading followed
by prefill and two single-token forwards at S32 matches the untouched
released HF model **bit for bit** in all264 logical hidden/KV roles and
logits when initial state and PyTorch SDPA are held identical. This is a
model-math isolation test, not proof of serving-attention bitwise equality.
The FP32 counterpart in `results/tinyllama_layers_fp32_gpu8_20261005_v1/`
has maximum logits error1.15e-5 and identical three next-token IDs.
Independent HF outputs under both initial policies are retained in
`results/tinyllama_hf_reference_gpu7_20261005_v1/requests.json`.
Assigned-GPU regression uses actual TinyLlama adapter/GQA/MLP trained weights,
checks canonical row invariance including17/24/32 rows and changed-state
CUDA graph replay;24 tests pass. The final CPU regression has2682 passing
tests (407 assigned-GPU skips,32 subtests); see
`results/tinyllama_cpu_regression_20261005_v2.xml` and
`results/tinyllama_gpu_regression_gpu8_20261005_v1.xml`.

The actual production-profile runs are
`results/tinyllama_s32_k8_gpu9_20261005_v1/` (two rounds, cap256) and
`results/tinyllama_s32_k8_cap512_gpu8_20261005_v1/` (one round, cap512).
All corresponding complete output IDs match across AR, LoopSpec and fusion,
including the code request's EOS2 at387 generated IDs in the longer test.
The four position-initialized independent HF references also match the first
96 output IDs of each AR request. Released global-RNG references are kept
separate; they may differ, and are not a scheduling-parity control.

The cap512 **baseline-defined non-periodic subset** retains multiplication,
pencils and code (1408 decode tokens). The pipeline-explanation request is
excluded: native AR already enters an exact period50 run at output119,
lasting393 tokens. At cap256, fewer than four full periods have accumulated,
so that automatic guard has not excluded it yet; do not treat its shorter
screen's all-prompt85.19 tok/s as the primary quality-screened statistic.

| Path, full S32 | Non-periodic tok/s | Arithmetic tok/s | Non-periodic mixed/code tok/s |
|---|---:|---:|---:|
| Native SGLang AR | 17.77 | 17.84 | 17.61 |
| LoopSpec K8 | 61.58 | 62.21 | 59.97 |
| Full-feature fusion K8 | 96.41 | 110.26 | 72.35 |

Fusion is1.57x same-K LoopSpec and5.42x AR on this bounded subset. K8 pipeline
cycles fall **1434 to749** (47.77%);682 extra non-root inputs reach ordinary
FINAL submission, with empty cycles26 to23. Actual core model batches fall
11472 to6024, but valid core row-iterations increase45608 to65448: joined
computation improves batching rather than eliminating all tree arithmetic.
The current remaining cost is extra proposal-row work, not a missing S32
target or a disabled CUDA graph. This does not establish a universal tree
optimum, a full benchmark result, or improved answer accuracy. The official
HF model itself miscalculates the pencils answer and generates incorrect
deduplication code; all raw text/IDs, including the excluded repeat, remain
available. Aggregate proof and limits are in
`results/tinyllama_adaptation_20261005_report.json`.

### Same-stage shared-prefix attention (experimental, default off)

`LOOPSPEC_CAUSAL_GROUP_ATTENTION=grouped` shares paged prefix indices
and KV tile reads for **adjacent, same-role/stage causal chain rows**.
The negative parent-row metadata is the proof of that relationship; equal
positions alone never authorize sharing. Forks, gaps, padding and different
recurrence depths remain independent. Each query keeps its own causal cutoff
and native KV split boundaries. Model rows, recurrence count, KV ownership,
CUDA graphs, streams and FINAL authorization are unchanged.

`LOOPSPEC_CAUSAL_GROUP_MAX_ROWS` accepts 2/4/8 (default 4), and
`LOOPSPEC_CAUSAL_GROUP_MIN_CONTEXT` defaults to 512. The opt-in
`LOOPSPEC_CAUSAL_GROUP_JOINT=1` also groups certified ordinary/q1-tree
chains in joined core graphs. Tree groups pack the terminal node's private
ancestry, not suffix entries in a request mapping; ordinary and tree roots
never merge. Joined K roles retain private attention scratch and independent
role KV. Pre/post, standalone trees and independent block graphs are not
changed. TP1, page1, BF16/FP16 plain-KV Triton are required; SWA, MLA,
quantized KV and singleton TARGET_VERIFY diagnostics are not supported.

MHA's original scalar BF16 Q*K and the grouped tensor-core algorithm round
differently. Use `tensorcore_single` as the **ungrouped algorithm control**,
and `grouped` with `LOOPSPEC_CAUSAL_GROUP_NATIVE_SINGLETONS=0` for its
matched grouped arm. Always compare identical split counts and outputs;
changing split count is a separate optimization, not a grouping gain.

```bash
.venv/bin/python scripts/benchmark_causal_group_attention.py \
  --root results/causal_group_new --gpu 5 --context-tokens 2048 \
  --cap 192 --rounds 2 --splits 8 \
  --arms fusion_joint_tensorcore_single,fusion_joint_grouped_tensorcore,fusion_joint_tensorcore_repeat
```

Use an idle GPU other than 6. This archives/fixes source, saves all text/IDs,
and reports `causal_group_attention_*` query/group/packed-index counters.
Counters aggregate on GPU and are read only at request end; index counts are
**not measured DRAM bytes**. Long-prefix full-prompt prefill gets an explicit,
matched eager input capacity. Graph input size is not inferred from context
capacity alone. The raw fixed-Q/K/V kernel runner is
`scripts/probe_causal_group_attention.py`; its causal chain length is separate
from group size so 2/4/8 tuning can keep the same input/state.

GPU5/RTX3090 Ouro S4/K1, tree8/depth6/gate2, two controlled official-chat
prompts, two rounds, cap192 found **no stable grouping speedup at ~2k input**.
The ~8k-input follow-up showed a small 2.34% gain against the mean of its
two same-algorithm controls, not a broad or substantial speedup:

| Input prefix | Matched attention path | Ungrouped tok/s (two controls) | Grouped tok/s | Mean cycles/request |
|---|---|---:|---:|---:|
| ~2k | Ordinary only, split1 | 95.64 / 96.64 | 96.20 | 193.5 / 193.5 |
| ~2k | Ordinary only, split8 | 117.51 / 116.74 | 118.00 | 192.5 / 192.5 |
| ~2k | Ordinary + joined q1, split8 | 116.41 / 117.44 | 115.85 | 193.5 / 193.5 |
| ~8k | Ordinary + joined q1, split8 | 63.28 / 62.73 | 64.48 | 211 / 211 |

Each grouped/control pair matches all generated IDs. The ~2k joined split8
experiment also matches its fresh LoopSpec control. Its joined-query coverage
reaches 490/1208 (40.6%); total ordinary+joined index packing falls 11.3%.
At ~8k, overall grouped-query coverage is 720/4438 (16.2%) and index packing
falls 10.45%; both controls and the grouped arm use 844 real core batches
over four requests. Cycles and model rows are unchanged by grouping.
The ~8k original fusion already differs from LoopSpec (first differences at
zero-based output 81/94); the tensor-core controls differ at 79/94. Therefore
64.48 versus LoopSpec's 57.97 tok/s is **not** a matched-output speedup claim.
The cause of that baseline divergence is not isolated by this experiment.
Controlled raw warm-cache
attention microbenchmarks show 1.60-3.12x **grouping-only** gains at split8
(4/8 rows, 2k/8k prefixes), with bitwise-equal grouped and ungrouped tensor-core
outputs. Split1 shows no material grouping gain. These are not end-to-end
gains or cold-weight measurements. Native-MHA versus grouped-MHA can change outputs,
so its apparent improvement must not be attributed solely to grouping.
The feature remains **off**, with the existing best defaults untouched.

Source, metrics and untruncated generated text/IDs are in
`results/causal_group_model_ouro_gpu5_20261005_v3_control/`,
`results/causal_group_model_ouro_gpu5_20261005_split8_control/`,
`results/causal_group_model_ouro_gpu5_20261005_joint/`, and
`results/causal_group_model_ouro_gpu5_20261005_joint_8k/`.
The controlled primitive measurements are in
`results/causal_group_attention_ouro_gpu5_20261005_final/report.json`.
EOS was enabled, but all these responses hit cap192; this is a bounded
timing/correctness screen, not complete-answer accuracy or a full benchmark.
Raven ordinary/joined-K code is wired generically and 96-wide MHA plus
GQA/fork/padding GPU primitives are tested; a Raven model A/B is not claimed.

### Recurrent OLMo-2-0425: released post-norm math and recurrent serving

`models/Recurrent-OLMo-2-0425-train-recurrence-32` is a 1,359,071,232-parameter
retrofitted **base model**, not an instruction/chat model. The checkpoint has
2048-wide hidden states, 16 Q / 16 KV heads of width 128, intermediate width
8192, four prelude layers, six shared core layers and four coda layers. S=32
therefore has **200 distinct logical attention/KV roles**, not 14 or 136.
Layout selection uses trained Q/K-norm checkpoint keys, not the transplanted
`SandwichBlock` configuration label. No downloaded weights/config files change.

The OLMo adapter retains the native SGLang attention/KV implementation and
post-norm residual order: `x + norm(attention(x))`, then
`x + norm(MLP(x))`. Trained Q/K norms span the full projected vectors across
heads, not individual heads. All released norms cast before their weight
multiply; SiLU materializes before the gate multiply. OLMo uses **FP32 half-pair
RoPE products**, unlike Llama's narrow half-pair path or Huginn's adjacent-pair
path. The FP32 frequency table survives BF16 model conversion and is created
on the serving device. Coda entry has no extra Huginn pre-normalization.

Actual tokenizer BOS/EOS/PAD are **100257 / 100257 / 100277**. Runtime alignment
replaces stale Huginn IDs in model/generation configuration only. Use raw
completion inputs; the tokenizer supplies no official chat template. Unsupported
scaled OLMo RoPE, Q/K bias and injection layouts fail closed rather than silently
using a different model.

On GPU5, with actual BF16 checkpoint weights, an identical initial hidden and
identical PyTorch SDPA, prefill plus two single-token decode forwards matched
the original downloaded HF forward/cache **bit for bit in all 200 hidden/KV
roles and logits**. This isolates model mathematics, not serving attention
kernel parity. The strict reference loader handles the released untied HF4
constructor's missing HF5 metadata without replacing its forward/cache.
See `results/olmo_layers_bf16_fp32rope_gpu5_20261005/`. Earlier pre-RoPE-fix
differences remain recorded in `results/olmo_layers_bf16_gpu5_20261005/`.

```bash
.venv/bin/python scripts/benchmark_raven_final_work.py \
  --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
  --root results/olmo_new --gpu 5 --context-length 2048 \
  --cap 64 --rounds 1 --arms sglang,loopspec_kernels,fusion_off
```

Use an idle GPU other than 6. The matched screen retains graphs, S32/K8/q2=16,
normal EOS and identical BF16 kernels across all three serving arms. Fusion
borrows the existing Raven tree8/depth6 settings; these are not tuned OLMo
defaults. The benchmark's diagnostic position-seed state bank is explicitly
reported and is not the released global-RNG initializer. Every arm saves full
text/IDs, cycles, core work and repetition checks. Independent released/position
HF output checks are separate from throughput comparisons.

The GPU5/RTX3090 64-token screen (four raw-completion prompts, one round,
normal EOS, context capacity 2048) completed all three arms with identical
generated IDs, including EOS. Two requests stopped naturally and two hit cap64:

| Path | Arithmetic tok/s | Mixed tok/s | Combined tok/s | Total K8 pipeline cycles |
|---|---:|---:|---:|---:|
| Native SGLang | 17.29 | 17.61 | 17.47 | N/A (227 AR decode steps) |
| LoopSpec, kernel-matched | 50.21 | 53.85 | 52.17 | 251 |
| Fusion, borrowed tree8/depth6 | 47.01 | 50.47 | 48.87 | 230 |

Fusion reduced cycles 8.37% but increased valid core row-iterations from 7664
to 11552 (+50.73%) and was 6.32% slower than LoopSpec. It is a working
integration, not an OLMo tree-speedup claim or a tuned/full accuracy benchmark.
No death-loop repetition was detected, but the base model made arithmetic and
code errors shared by all serving arms. Complete outputs and frozen-source
metrics are in `results/olmo_support_gpu5_20261005/`.

Independent original-HF generation is recorded in
`results/olmo_hf_reference_gpu5_20261005/`, with both matched position-bank and
released global-RNG initialization. With the matched position bank, two of
four complete output-ID sequences matched serving exactly; pencils first
diverged at zero-based token 29 and pipeline at token 14. The HF top-two
margins there were 0.125 and 0.0625. These near-tied choices are compatible
with backend numerical drift, but its kernel source is not isolated here.
This is not a claim of full HF/serving bitwise parity. Both HF initialization
policies reproduced the incorrect pencil answer (329/47 instead of 343/49)
and faulty deduplication code, so those errors are not unique to fusion.
Released-RNG versus position-bank output differences also mix initialization
and kernel effects and must not be used as a pure attention-parity test.

The matched runner now consumes the explicit, source-archived
`configs/raven_huginn_best.json` for **all Raven layouts**, including OLMo.
It fixes the current tested Huginn S32/K8/q2=16, tree8/depth6/gate2/warmup32
profile, not just its tree shape. This includes joined ordinary/tree core,
K-step capture with carry, joined post, ordinary causal multi-input submission,
selective repair continuation and bounded reuse of already-computed correction
hidden/KV. The explicit repair gain is 0.0125. Failed FINAL-yield caps,
same-context snapshot reuse and independent bonus/private verifiers stay off.
This is an inherited tested Huginn policy, not a universal OLMo optimum or
a claim that q2=16 is best on every task. Other target recurrence counts are
rejected by this S32 preset rather than overwritten.

The initial OLMo screen already exercised those scheduling optimizations:
41 tree calls joined ordinary core (328 independent model calls avoided),
37 used K-step joint graphs, 39 post model calls were merged, and computed
corrections avoided 64 local q1 row-iterations. These are not additional
net row savings to subtract from the measured work again. Row merging saves
calls; its tree rows must still be counted.

Two layout-specific kernel gaps are now filled behind the same shared
opt-in flags: `LOOPSPEC_RAVEN_FUSED_ROPE=1` invokes a **one-kernel OLMo
FP32 half-pair rotation**, with separate contiguous Q/K outputs, no FMA and
the original FP32 trig table; it never substitutes Huginn adjacent pairs.
`LOOPSPEC_RAVEN_FUSED_RMS=1` also covers OLMo's trained full-vector Q/K
norms, retaining the deterministic reduction and narrow-before-weight cast.
The low-level server defaults and checkpoint weights are unchanged.

`summary.json` now contains `core_path_audit`: actual joint/K/post use,
measured core batches, all q1 target rows and cache reuse. Configuration JSON
is part of the frozen source digest and archive, so changing a preset between
arms cannot silently produce a mixed-configuration comparison. The same
benchmark command above uses this profile automatically; select
`--arms sglang,loopspec_kernels,fusion_off` for the best-profile comparison
without the experimental budget-cap arm.

The best-profile GPU5 follow-up is in
`results/olmo_huginn_best_gpu5_20261005/`: four raw-completion prompts,
two rounds, cap64, normal EOS, identical optimized kernels and capacity2048.
All 24 complete output sequences match across serving paths and also match
the corresponding previous-kernel output. The archived preset fingerprint
is recorded in every arm. Operator verification passed 17 assigned-GPU
tests; the full CPU regression passed 2534 tests (348 skips).
The fused-rotary same-SDPA 200-role model audit is in
`results/olmo_best_layers_gpu5_20261005/`; all hidden/KV/logit comparisons
remain bitwise exact. This diagnostic uses native norm fallbacks; the
Q/K norm fusion has its own bitwise operator tests and serving-ID check.

| Path | Arithmetic tok/s | Mixed tok/s | Combined tok/s | K8 cycles | Valid core row-iterations |
|---|---:|---:|---:|---:|---:|
| SGLang AR | 18.88 | 19.15 | 19.03 | N/A (454 AR steps) | 14528 |
| LoopSpec, kernel-matched | 55.11 | 59.27 | 57.35 | 502 | 15328 |
| Fusion, shared Huginn best | 59.74 | 56.37 | 57.82 | 460 | 23104 |

The combined +0.83% fusion difference is essentially parity in this bounded
screen, not an established stable speedup. Arithmetic improves about8.39%,
but mixed regresses about4.90%. Fusion used 82 joint tree calls, 74 joint
K groups and 78 joined post calls, avoiding 656 independent core-model
invocations and 128 local correction-q1 row-iterations. Cycles fall8.37%,
yet total valid row work remains50.73% higher. None of these avoided-work
counters may be subtracted again. Compared with the earlier screen,
scheduling and row/cycle counts per round are unchanged; between-run timing
improvements are not a separately isolated kernel A/B or a full benchmark.

#### OLMo core-efficiency follow-up (GPU9, 2026-10-05)

Two execution gaps were corrected without changing the target model. Native
`Olmo2Attention` called `q_norm.forward_native` / `k_norm.forward_native`,
bypassing the installed fused-norm dispatch in TP1 serving. The adapter now
uses those existing norm modules when fused RMS is selected; setting
`LOOPSPEC_OLMO_QK_NORM_DISPATCH=0` retains the former native entry point.
The joint K-step graph also defaulted to only eight ordinary rows, despite
the joint core allowing sixteen. Its default now inherits
`LOOPSPEC_RAVEN_JOINT_Q1_MAX_NORMAL` (16), with an explicit
`LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL` override still available. In a fixed
K8 screen this eliminated 70 core graph launches with unchanged cycles,
row work and output IDs; measured throughput improved about2.6%.

`scripts/benchmark_raven_core_efficiency.py` retains matched numerical
kernels, S32, normal EOS, full text/IDs and per-request work. Every K value
has its own preceding LoopSpec control. Complete outputs are also checked
against the first K8 control. The primary `validated_output` aggregate uses
the *baseline* to exclude requests containing at least64 exact periodic
tokens, applies the same exclusion to every candidate, and separately
checks candidate repetition and exact IDs. Raw outputs are never removed.
This stricter guard matters: the pipeline prompt starts death-repeating
heading numbers after its initial explanation, equally in all three serving
paths. Raw combined speed on that request is not evidence of useful speedup.

The two-round cap256 comparison is in
`results/olmo_core_efficiency_gpu9_20261005_v3/`. The primary subset has three
non-periodic prompts per round and 712 total decode tokens (multiplication,
pencils, deduplication). Arithmetic stops at EOS; cap256 is an upper bound,
not a fixed output length. S32 and q2=16 stay fixed:

| Path | K | Validated tok/s | Pipeline cycles | Valid core row-iterations |
|---|---:|---:|---:|---:|
| SGLang AR, kernel-matched | N/A | 19.57 | N/A (712 AR steps) | 22784 |
| LoopSpec | 8 | 63.30 | 746 | 23360 |
| Fusion, repair off / joint K width16 | 8 | 75.22 | 578 | 31136 |
| LoopSpec | 4 | 97.87 | 804 | 24888 |
| Fusion, repair off / joint K width16 | 4 | 103.09 | 670 | 30096 |
| Fusion, compact tree4/depth4 | 4 | 100.23 | 702 | 27680 |

All complete serving output-ID sequences match, including the excluded
request and EOS. K8 fusion improves18.84% over its own control; K4 improves
only5.33%. The higher absolute K4 speed is mainly a pipeline-granularity
effect, **not** a 1.63x ECHO-only claim against the K8 control. Within K4,
cycles fall16.67% but row work rises20.93%, limiting the benefit. Smaller
trees or a narrow-only spine did not beat tree8 in the preceding screen.
These are bounded tuning data, not a full benchmark or answer-accuracy
claim: pencils still has the model's incorrect arithmetic and deduplication
still has incorrect code. Both are shared by the native control.

There is also an opt-in OLMo-only three-kernel Q/K norm/RoPE path,
`LOOPSPEC_OLMO_QK_ROPE=1`, in `sglang_recurrent/modeling/olmo_qk_rope.py`. It combines Q/K
FP32 squares into one row-independent mean invocation and fuses weighted
normalization with half-pair rotation, eliminating the normalized Q/K output
buffers. It preserves both narrow casts, trained full-vector norms, FP32
trig/products and no-FMA rotation. TP>1, GQA, non-deterministic execution,
CPU and unsupported norm/dtype inputs retain their original paths. The
serving low-level default is still off. `--qk-rope 1` on the efficiency
runner applies it to **every** arm, including native controls; never give
only fusion a faster numerical kernel in a method comparison.

Assigned-GPU verification passed46 tests, including BF16/FP16/FP32,
packed Q/K, rows0/1/3/8/16/24 and mutated CUDA-graph replay, bitwise against
native norm followed by rotation. The full CPU suite passed2549 tests
(371 GPU skips, 32 subtests). Fixed-input graph replay measured about
5.3–6.1 microseconds versus11.4–12.0 for the former seven-kernel sequence.
This is a **local kernel** result, not an end-to-end 2x speedup.

The end-to-end follow-ups keep this kernel identical in every arm:
`results/olmo_core_efficiency_gpu9_20261005_v4_fused/` tests gate3 and the
delayed FINAL-yield cap; `..._v5_warm/` tests warmup64/96 and the joint
tile-width budget; `..._v6_prefix/` tests native/prompt q1 coda prefixes.
All complete IDs match their own controls and the K8 control. None of the
smaller-tree, later-warmup, tile-budget or FINAL-yield-cap variants beat the
uncapped tree8/gate3 policy on the primary non-periodic subset.

The inherited Huginn committed-FINAL-prefix policy is not uniformly better
for OLMo. On multiplication it changed q1 agreement from42/42 to40/42,
adding two rejections and six K4 cycles each. Turning it off restored the
native agreement and cycles without losing ordinary/tree graph merging.
The bounded fastest profile is now explicit in
`configs/raven_olmo_s32_k4.json`: S32/K4/q2=16, tree8/depth6/reserve2,
gate3/warmup32, joint K width16, q1 updates, no costly ordinary repair or
sibling-cache policy, native q1 coda prefixes and fused QK/RoPE. It retains
the ordinary causal multi-input wavefront and complete FINAL verification.
It **does not** replace the shared Huginn defaults or silently change target
iterations. The profile is restricted to trained `olmo_post` checkpoint
layouts. Its fingerprint includes both its sibling base JSON and overrides;
both files are frozen in the source archive.

```bash
.venv/bin/python scripts/benchmark_raven_final_work.py \
  --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
  --preset configs/raven_olmo_s32_k4.json \
  --root results/olmo_tuned_new --gpu 9 --context-length 2048 \
  --cap 256 --rounds 2 --arms sglang,loopspec_kernels,fusion_off
```

The v6-prefix two-round comparison's non-periodic subset is:

| Path | K | Validated tok/s | Total pipeline cycles | Valid core row-iterations |
|---|---:|---:|---:|---:|
| LoopSpec | 8 | 64.83 | 746 | 23360 |
| LoopSpec | 4 | 99.84 | 804 | 24888 |
| Fusion, native q1 prefix | 4 | 107.61 | 658 | 29360 |
| Fusion, prompt FINAL prefix | 4 | 106.11 | 666 | 29656 |

The native-prefix policy is7.79% faster than **same-K** LoopSpec, with18.16%
fewer cycles but17.97% more valid row work. Complete IDs and q1/FINAL
agreement match LoopSpec (698/712), so the benefit is not from new output
repetition or extra q1 failures. The separate fixed-K8 v4 control measured
64.79 vs76.70 tok/s (+18.39%). Neither result establishes a universal or
multiple-fold ECHO speedup. On non-periodic code, native-prefix K4 fusion
measures117.57 vs103.59 tok/s (+13.50%), while multiplication still regresses
90.41 vs98.21 due to root-only tree work. The dominant remaining limitation
is useful draft coverage: the K8 code request's67 tree calls included37
root-only paths despite100% survival of its136 accepted inputs. Accepted
quality is high; too many verified tree rows never become extra FINAL inputs.
All output text, including the excluded periodic request and the base
model's arithmetic/code errors, remains available as `*_outputs.txt`.

The named preset was then actually rerun through its production benchmark
entry point, not just parsed: `results/olmo_tuned_preset_gpu9_20261005/`.
All three paths use the same new kernels, S32, diagnostic position seed0,
capacity2048, cap256 and normal EOS, two rounds. On the same baseline-defined
non-periodic subset, SGLang AR measures20.10 tok/s, same-K4 LoopSpec100.07,
and fusion105.64 (+5.56%, 5.26x AR). The previous107.61 fusion measurement
is retained, not substituted for this lower confirmation result. Cycles and
valid rows are identical in both fusion runs:658 and29360. There are146
extra ordinary-wavefront FINAL inputs, exactly matching the146-cycle
reduction against804, so multi-input submission is real. Extra tree row work
still limits end-to-end speedup. All24 complete output sequences match,
including the excluded request and EOS. The source-integrity check passes.
`raven_validated_output.py` now provides the same strict baseline-defined
aggregate in both benchmark entry points, and late AR/LoopSpec parity updates
do not invent a speed ratio before the control exists. Final regression:
2559 CPU tests pass (371 GPU skips, 32 subtests);46 assigned-GPU tests pass,
including integer-view checks of signed-zero bits and changed-input graph
replay. GPU9 is released after tests. No full-suite accuracy/speed claim is
made from this bounded experiment.

#### OLMo core-row pruning follow-up

`q1_row_pruning.py` adds an **opt-in** request-local proposal-row controller.
`LOOPSPEC_Q1_TREE_ROW_PRUNING=prune` learns only from the already-read selected
q1 path: children of an unvisited parent are censored, not classified as
rejections. The default `edge` policy keys token transitions and provenance;
`LOOPSPEC_Q1_TREE_ROW_PRUNING_POLICY=role` shares evidence by depth, builder
sibling order and source, preserving the primary chain and the first two root
candidates. Builder order is not an exact current-context verifier-logits rank.
Neither policy authorizes FINAL tokens or reuses hidden/KV across contexts.
Periodic full-tree probes recover from context changes. Compaction remaps
every ancestor mask/path/diagnostic field before GPU allocation. If the result
does not use a smaller captured graph, all original candidates are retained.
`q1_tree_shape_*` remains the pre-pruning builder description; evaluated node
and row totals are `q1_tree_nodes`/`q1_total_target_rows`, with the delta exposed
under `q1_tree_row_pruning_*` rather than conflating proposed and executed work.

The maximum proposal budget remains 8 in the adaptive arm. Its tested options
are observations 6, window 32, probe interval 4 and captured widths 1/4/6/7/8.
Target S32, K4, native q1 prefix, ordinary causal multi-input continuation and
joint core/K/post graphs remain intact. The experiment does **not** disable
graphs or replace the wavefront with an independent block execution path.

`results/olmo_core_rows_gpu9_20261005_v8_roles/` is a completed two-round
GPU9 screen, cap256/normal EOS, same numerical kernels throughout. Primary
statistics use the same three baseline-defined non-periodic prompts (712
decode tokens); the periodic pipeline request is retained but excluded.

| Path | Validated tok/s | K4 cycles | Valid core row-iterations | Actual core model batches |
|---|---:|---:|---:|---:|
| LoopSpec K4 | 99.93 | 804 | 24888 | 3216 |
| Existing 8-node fusion | 108.37 | 658 | 29360 | 2680 |
| Additional width buckets only | 105.68 | 658 | 29304 | 2680 |
| Role-adaptive pruning, max8 | 105.83 | 658 | 29224 | 2680 |
| Fixed7, reserve1, depth6 | 107.35 | 662 | 28608 | 2696 |
| Fixed6, reserve1, depth6 | 107.55 | 662 | 27968 | 2680 |

Fixed6 removes4.74% of valid row work, but loses four extra FINAL inputs and
adds four cycles; it does not establish a throughput improvement. Role
pruning preserves146 extra FINAL inputs and658 cycles, removing20 proposal
nodes/graph rows (80 core row-iterations) against its **own** extra-bucket
control. Its105.83 vs105.68 tok/s difference is not a meaningful speedup.
Actual core model batches do not decrease. All56 complete output sequences
match the same target, including the excluded periodic request and EOS.
The old 8-node preset and shared Huginn defaults are therefore unchanged.

The first v7 screen completed six arms but its final fixed6 arm failed before
serving: the worker derived8 nodes from the `online8` mode name despite a6-node
specification. It is not a completed seven-arm result or valid fixed6 timing.
The benchmark now forwards explicit `--tree-nodes` for plain online modes,
and serving logs preserve the new pruning counters. V8 actually exercises
the specified6/7-node budgets. Full text/IDs, source/configuration archives and
core ledgers remain in each result directory.

The projection-width diagnostic now accepts `--model`, `--rows` and `--packed`.
It uses checkpoint matrix **dimensions**, synthetic fixed inputs/weights and
packed GPU graph replays; it is **not** a whole-core or end-to-end measurement.
`results/olmo_joint_row_gemm_bits_gpu9_20261005.json` contains40 comparisons
of M16/M32 tiles and singleton rows, all exact under integer bit views. Their
timing advantage varies across widths/repeats, so a kernel-level percentage
must not be extrapolated to decoding speed. The matched core-efficiency
runner supports `--gemm-tile 16`, applying it to **every** control and fusion
arm rather than crediting an unmatched numerical-kernel change to ECHO.

The completed two-round full-serving tile16 check is
`results/olmo_core_rows_gpu9_20261005_v9_tile16/`. Its non-periodic results are
LoopSpec K4 100.04 tok/s, 8-node fusion106.89, fixed6 fusion107.71 and fixed7
fusion107.20. Work/cycles are identical to the corresponding V8 arms; all40
complete sequences agree. It does not show a stable end-to-end improvement
from the synthetic projection benchmark, so the inherited tile policy is
not changed on that evidence alone.

The completed joint-width follow-up is
`results/olmo_core_rows_gpu9_20261005_v10_joint24/`, again two rounds with
the inherited adaptive32 tile policy on every arm. Increasing joint capture
capacity to 24 does not widen the ordinary wavefront or add speculative rows;
it lets existing batches larger than 16 join the tree core instead of falling
back to a separate tree forward.

| Path | Validated tok/s | K4 cycles | Valid core row-iterations | Actual core model batches |
|---|---:|---:|---:|---:|
| LoopSpec K4 | 99.74 | 804 | 24888 | 3216 |
| Existing 8-node fusion, joint cap16 | 107.82 | 658 | 29360 | 2680 |
| 8-node fusion, joint cap24 | 97.77 | 658 | 29360 | 2632 |
| Fixed6, reserve1, joint cap24 | 108.06 | 662 | 27968 | 2648 |

Joint cap24 covers all 168 tree calls rather than 156, removes 48 actual core
model batches, and preserves the same 146 extra FINAL inputs and 658 cycles
in the 8-node arm. Nevertheless, its throughput drops 9.3%; fewer launches
are not evidence that the wider combined computation is faster. Fixed6 with
cap24 removes 4.74% of valid row work and 32 core batches relative to the
original 8-node arm, but its 0.23% throughput difference is not a stable
improvement and it still adds four cycles. All 40 complete output sequences
match. No pruning, node-budget, joint-width or tile experiment from this
screen is promoted to the preset. The remaining priority is real GPU cost
per committed token, not graph launch count alone.

A post-screening CPU regression fixes role evidence attribution after tree
compaction: original builder sibling ordinals now travel with retained nodes,
including through repeated compaction. Removing candidate 3 must not teach
candidate 4's feedback as candidate 3. This metadata is not a verifier-logits
rank, a GPU input or FINAL authorization. The serving results above retain
their frozen source archives; they do not claim GPU validation of this later
experimental-pruning-only correction.
Final CPU regression: 2588 passed, 371 skipped and 32 subtests passed, recorded
in `results/olmo_core_rows_cpu_20261005_v11_ordinals.xml`. Across the completed
V8/V9/V10 screens, all 136 full output sequences also match the V8 target
IDs, including EOS and the excluded periodic request. Output identity is not
answer accuracy: pencil and deduplication errors are shared with the target.
GPU9 is released after the serving experiments.

#### OLMo real-width joint core cost

`scripts/benchmark_raven_joint_cost.py` now samples **actual** ordinary widths,
tree widths, mixed ordinary start stages and complete role-specific KV from
normal-EOS generation. It does not pad a fixed four-node example to simulate
larger candidate budgets. The opt-in `LOOPSPEC_RAVEN_JOINT_COST_DIR` diagnostic
captures private graph inputs/outputs, attention scratch and staging before
prefill, then restores all writable hidden/injected banks, token/position
banks, role mappings, KV destinations and GPU allocation cursor before every
replay. CPU KV ownership and production graph input digests must stay intact.
Restoration, warmups and an enqueue guard are outside the GPU event interval.

The three controls keep every real K iteration and identical causal metadata:
one joined model batch, two serial model partitions, and two disjoint model
partitions on fork/join CUDA streams. Ordinary causal queries remain together;
only the independent tree partition forks. Both branches finish before the
next role updates shared attention indices. This last control is **not** the
original independently staged tree/ordinary two-stream path: it isolates model
grouping while preserving common packing and one graph replay. Full K graphs,
single-step full graphs, and single-step model-only graphs are measured. The
model-only control must produce the same hidden/KV as its full-step control.

```bash
.venv/bin/python scripts/benchmark_raven_joint_cost.py \
  --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
  --root results/olmo_joint_cost_new --gpu 9 \
  --context-length 2048 --cap 256 --repeats 8 --limit 32
```

`results/olmo_joint_cost_gpu9_20261005_v2_parallel/` completed 32 actual
state/shape/prefix-bucket cases, covering 104 of 109 joint calls and 20
observed (ordinary width, tree width) combinations. Each case uses eight
timed samples per scope/mode in three cyclically interleaved rounds. Those
rounds replay one fixed state, not three independent prompts. All 864 scope
records retain bit-identical hidden/KV across controls at matching scopes; every live state is
restored exactly. The complete diagnostic outputs agree with fresh joined
and LoopSpec controls, including EOS and the retained periodic request.
The diagnostic arm's wall time/TPS is explicitly **ineligible**.

Representative K4 GPU medians (milliseconds; same state within each row):

| Ordinary rows | Tree rows | Prefix | Joined | Serial split | Fork/join split |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 139 | 6.094 | 11.718 | 11.170 |
| 9 | 8 | 159 | 7.305 | 11.777 | 11.231 |
| 14 | 8 | 147 | 7.186 | 11.873 | 11.316 |
| 17 | 8 | 115 | 7.050 | 12.898 | 12.230 |
| 22 | 8 | 133 | 7.203 | 12.942 | 12.268 |

All sampled cases prefer joining by more than 3% in every timing round and
against both alternatives. No measured shape justifies dropping ordinary
rows or partitioning the model. Unseen widths/longer prefixes are not thereby
validated. `cost_summary.json` records the per-context and aggregate shape
recommendations; it does not silently change runtime admission or presets.
Within the **single core step GPU interval**, model/partition work accounts
for a median 98.59% (range 98.26%..99.24%). This is not a whole-decode cost
breakdown and excludes CPU preparation, pre/post graphs and consumer waits.
The observed 16-to-17 total-row jump coincides with the adaptive GEMM tile
boundary, but those rows have different real input states/prefixes; attribution
to tile size still needs a same-state whole-core tile ablation.

Two fresh uninstrumented serving screens (V1 and V2), pooled over the same
712 non-periodic decode tokens, give LoopSpec K4 99.75 tok/s, cap16 fusion
105.74 and cap24 fusion 107.40. Both fusion arms use 658 cycles; cap24 reduces
core model batches 2680 to 2632 without changing the 29360 valid row-iterations.
The earlier V10 cap24 slowdown is **not consistently reproduced**; it cannot
establish an intrinsic wide-graph penalty. The current cap24 gain is only
1.57%, not a substantial acceleration, so the original preset remains intact.
Each screen saves complete model text/IDs, source archives and configuration
digests. Final CPU regression: 2607 passed, 371 skipped, 32 subtests passed
(`results/olmo_joint_cost_cpu_20261005_v2.xml`). GPU9 is released.

The same probe supports `--probe-kind tiles` for a **paired real-state**
projection-tile ablation. It captures joined native-policy, forced-M16 and
forced-M32 graphs, without changing physical widths, padding inputs, changing
attention, dropping tree candidates or removing K iterations. Both ordinary
GEMMs and the two-source adapter use a context-local capture override; the
installed production policy and environment are untouched. Actual launch
shapes, tiles and counts are audited outside timing. Missing tile coverage,
different row counts/projection work or incomplete timing matrices fail closed.
The forced controls must match native hidden/KV bit-for-bit before a tile
recommendation is valid. The native arm also checks timing against the forced
control with the same tile. Different width cases still contain different
prefixes/stages: only comparisons **within a case** isolate the tile effect.

```bash
.venv/bin/python scripts/benchmark_raven_joint_cost.py \
  --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
  --root results/olmo_joint_tiles_new --gpu 9 \
  --context-length 2048 --cap 256 --repeats 8 --limit 32 \
  --probe-kind tiles
```

`cost_summary.json` contains same-state full-K and single-step costs, M32/M16
ratios, audit validation and numeric parity. Instrumented wall TPS is not an
end-to-end tile speedup; fresh serving controls and complete model text/IDs
are saved separately by the runner. The default tile policy remains unchanged.

`results/olmo_joint_tiles_gpu9_20261005_v1/` completed 32 real-state cases,
covering 104/109 joint calls and 20 observed ordinary/tree width pairs. Each
scope/control has eight timed samples in three cyclically interleaved rounds.
All 864 scope records have bit-identical hidden/KV across tile controls, every
live state restores exactly, and complete diagnostic output IDs match the
fresh adaptive joined and LoopSpec controls. Projection launch audits include
adapter 4096->2048 and each recurrent layer's QKV 2048->6144, output
2048->2048, gate/up 2048->16384 and down 8192->2048 matrices. Audited launch
counts include two capture warmups plus the capture itself, not extra runtime
model work; the counts/shapes are identical across controls except M tile.
Native vs its matching forced-tile K timing differs by at most 0.40%.

Full K4 GPU medians in milliseconds (same actual state within each row):

| Total physical rows | Ordinary + tree | Prefix | Forced M16 | Forced M32 |
|---:|:---:|---:|---:|---:|
| 16 | 8 + 8 | 139 | 6.093 | 7.351 |
| 17 | 9 + 8 | 159 | 7.385 | 7.293 |
| 22 | 14 + 8 | 147 | 6.984 | 7.203 |
| 24 | 16 + 8 | 160 | 6.883 | 7.220 |
| 30 | 22 + 8 | 133 | 6.718 | 7.154 |

The 16-to-17-row cost step persists with forced M16: switching to M32 alone
is **not** its cause. At 16 rows M32 is 20.66% slower; at 17 rows M16 is
1.26% slower, not a remedy for that step. This is consistent with M16 needing
a second M tile above 16 rows and M32 already doing 32-lane tile work; kernel
resource/weight traffic costs need further profiling, not inference from a
cross-case cost difference. At sampled 22..30-row states M16 saves roughly
3.0%..6.2% of full K GPU time, with a >3% pairwise winner in every round.
21 cases prefer M16 by that conservative criterion and 11 are uncertain;
the latter include 17..21 rows. This is a shape-dependent opportunity, not
evidence for changing every wide graph to M16 or shrinking the tree budget.
Longer prefixes, unobserved widths and other GPUs are not validated here.

Fresh uninstrumented controls give LoopSpec K4 99.52 tok/s, cap16 fusion
108.02 and cap24 fusion 108.01 over 356 non-periodic decode tokens. Cycle
counts are 402/329/329 respectively; no tile-throughput improvement is being
claimed because the forced tile variants run only in the diagnostic. Complete
model text is in `fusion_K4_joint24_outputs.txt` with IDs in its JSON sibling.
Target answer/code errors and the periodic request are retained, not silently
corrected; the periodic request is excluded from primary speed statistics.
CPU regression: 2635 passed, 383 skipped, 32 subtests passed. Additional GPU
GEMM/adapter tests: 136 passed, including both tiles, bias/non-contiguous
operands and K-boundary cases. Result XML files are
`results/olmo_joint_tiles_cpu_20261005_v1.xml` and
`results/olmo_joint_tiles_gpu_unit_20261005_v1.xml`. GPU9 is released.

The throughput opt-in is `LOOPSPEC_RAVEN_JOINT_Q1_M16_WIDTHS`, a list of
**exact physical ordinary+tree model widths**, not a normal-row cap or a
change to active tree nodes. An empty/unset value preserves the native tile
policy. The measured OLMo/3090 candidate is `22,23,24,25,26,28,30`; unmeasured
widths (including 27/29/31/32) remain native. Only joined recurrent model
calls in single-step and complete-K graphs override M16 during capture.
Standalone ordinary/tree and pre/post graphs, attention, K, state/KV ownership
and replay staging remain unchanged. This table is opt-in and is not a
performance claim for Huginn, other GPUs or model widths.

`scripts/benchmark_raven_joint_tiles.py` measures real decode throughput with
fresh matched LoopSpec/old-fusion/new-fusion servers in each paired round.
The fusion order reverses on alternate rounds. Normal EOS, raw base-model
prompts, full target loops, eight tree nodes/depth6/gate3 and K4/q2=16 remain
fixed. It archives source/configuration and complete text/IDs. Both fusion
arms enable the same optional CPU-only tile ledger, exported at request end;
there are no timed diagnostic replays, synchronizations or GPU readbacks.
The ledger validates graph call counts and real K/row iterations against
existing core metrics and records how often the new tile policy is consumed.

```bash
.venv/bin/python scripts/benchmark_raven_joint_tiles.py \
  --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
  --root results/olmo_width_tiles_new --gpu 9 \
  --context-length 2048 --cap 256 --rounds 2
```

Read `tile_comparison.json` for pooled and per-order gains plus unchanged
cycle/core-work checks, and `summary.json` for primary output-qualified TPS
and the actual width/tile ledger. Baseline-periodic outputs are retained but
excluded from primary speed statistics. Full target output ID mismatches
abort the throughput comparison instead of being averaged into a speedup.

`results/olmo_width_tiles_gpu9_20261005_v1/` completes two reversed-order
rounds on GPU9, with 24 complete outputs (eight per arm) and 712 primary
decode tokens per arm. Every fusion output ID matches fresh LoopSpec,
including EOS and the retained periodic prompt. Primary pooled results:

| Arm | Primary tok/s | K4 cycles | Core model batches | Valid core row-iterations |
|:---|---:|---:|---:|---:|
| Matched LoopSpec | 99.54 | 804 | 3216 | 24888 |
| Fusion, native tile policy | 106.19 | 658 | 2632 | 29360 |
| Fusion, measured joint widths use M16 | 101.00 | 658 | 2632 | 29360 |

There is **no demonstrated throughput improvement**. Native/new are
103.96/94.59 tok/s in the first order, and 108.51/108.35 in the reversed
order (-9.01% and -0.15% respectively). The pooled -4.88% result is retained,
not discarded as an outlier; these two orders do not establish a stable
tile-induced slowdown either. The tile table is not enabled in default
presets. The primary width/tile ledger covers all 168 joint calls and 672
joint core iterations over both rounds. Only 26 joint calls (15.48%) switch
tiles, representing 104/2632 = 3.95% of total core model batches. It confirms
the policy is consumed but does not cover enough execution to convert the
isolated 3..6% K-graph gain into a comparable whole-decode gain. The changed
batch fraction is **not** a GPU time fraction or a FLOP fraction.

CPU regression: 2667 passed, 383 skipped, 32 subtests passed
(`results/olmo_width_tiles_cpu_20261005_v1.xml`). Source integrity and full
output parity are recorded in `complete.json`; per-order results, actual
width ledgers and complete model text/IDs are preserved. GPU9 is released.

### Raven-Llama-3.2: native recurrent model and matched evaluation

`models/Raven-Llama-3.2` uses a **2048-wide, pre-norm Llama block**, not
Huginn's 5280-wide sandwich block. It has 32 query / 8 KV heads, four
prelude layers, six recurrent layers and four coda layers. At S=32 this
means 200 logical attention/KV roles; the pipeline does not assume four
physical recurrent layers. Checkpoint tensor names determine the layout,
not the stale `block_class_name` metadata.

The adapter retains Llama-3 scaled, half-rotation RoPE, GQA, materialized
BF16 residuals before both norms, and the released SiLU rounding boundary.
The checkpoint is a **base model without a chat template**. Tokenizer BOS
128000 / EOS 128001 override transplanted Huginn special IDs in runtime
configuration only; downloaded model files and weights remain unchanged.
HF5 configuration/loading compatibility is local. The independent reference
uses the downloaded model's original forward and cache, not serving blocks.

```bash
.venv/bin/python scripts/benchmark_raven_final_work.py \
  --root results/raven_llama_new --model models/Raven-Llama-3.2 \
  --gpu 8 --context-length 2048 --cap 256 --rounds 2
```

Use an idle GPU other than 6. This runs native SGLang scheduling, kernel-
matched LoopSpec, fixed-tree fusion and experimental FINAL-yield budget
capping. All arms use S32/K8/q2=16, BF16, the same capacity and numeric
kernels, normal EOS and exactly the same raw completion inputs. Graphs,
ordinary causal wide batches and the pipeline stay enabled. `--cap` is an
output limit, whereas `--context-length` is the shared serving capacity;
neither changes checkpoint RoPE or recurrence depth. The benchmark rejects
a capacity too small for its input/output/speculative frontier. Large
declared 131k attention scratch can exhaust a 24 GB GPU when many joint
shapes are captured. Per-shape scratch now uses the actual joint batch
width instead of replicating the maximum ordinary width for every shape.

Every arm saves complete text/IDs, cycle counts, core batches and valid
row-iterations. Source is archived and frozen across arms. Base-model answer
errors or repeated few-shot continuations must be reported separately from
output identity and throughput; these four prompts are not an accuracy
benchmark. Independent checks are under
`results/raven_llama_layers_bf16_gpu5_20261005/` (200-role, same-SDPA math
isolation) and `results/raven_llama_hf_{arithmetic,mixed}_gpu5_20261005/`
(original HF forward/cache, 64 output tokens per prompt).
The full 256-token follow-up is in
`results/raven_llama_hf_full256_gpu8_20261005/`: the original released-RNG
reference matches all four serving outputs in full. The separate HF
position-bank diagnostic differs on the pipeline prompt at zero-based output
159, where its two logits tie at BF16 16.25. State-policy and kernel effects
are not isolated there; do not claim bitwise HF equivalence for all states.
The three serving paths themselves match all eight complete outputs. The
source-verified review, including untruncated text and explicit exclusion of
the repetitive pencil completion, is in
`results/raven_llama_support_20261005_review/`.

### Delayed FINAL-yield tree budget (experimental, default off)

`LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET=cap` optionally shrinks a tree only
from **settled FINAL non-root input yield**, not its local q1 accepted
length. The rolling window uses full-budget trees; periodic full-budget
probes avoid permanent starvation, and EOS-censored cohorts are ignored.
`LOOPSPEC_Q1_TREE_FINAL_YIELD_MIN` selects a captured minimum width (4 or
6 in the benchmark). Target recurrence, final authorization and KV ownership
remain unchanged, and the controller adds no GPU readback or forward.
Both A/B arms capture the same width buckets.

Corrected Huginn S32/K8, four official-chat prompts, normal EOS, two rounds
(2308 decode tokens) showed why lower row work alone is insufficient:

| Budget | Fixed tree tok/s | Capped tok/s | Row-iterations change | Cycle change |
|---|---:|---:|---:|---:|
| 8 to 4 | 24.49 | 23.25 | -9.48% | +7.51% |
| 8 to 6 | 24.67 | 24.46 | -5.24% | +1.50% |

All eight output ID sequences match the fresh LoopSpec control in each
experiment. Both caps remain **off by default** because lost continuous
FINAL commits increase the number of real core batches. Records/text are
in `results/raven_final_work_gpu4_20261005_v2/` and
`results/raven_final_work_min6_gpu4_20261005/`. Count joined rows once:
`row_iterations = recurrent_rows + K * q1_tree_target_rows`, and joined
model invocations once:
`core_batches = ordinary_core_model_batches + K * q1_total_forward_passes - joint_core_model_batches_saved`.
Valid row-iterations are not padded GEMM FLOPs: reducing rows inside the
same M tile may leave matrix-instruction work unchanged. Judge cycle counts,
actual batches, output quality and end-to-end decode time together.

Keeping the full tree while raising only the repair-prewarm gain floor also
has a limit. The matched Huginn follow-up
`results/raven_repair_core_gain_gpu5_20261005/` found 0.0125/0.025/0.05 at
24.74/24.75/24.59 tok/s. Valid core row-iterations fell from 143072 to
140320/136176, but cycles rose from 1998 to 2004/2030 and empty cycles from
232 to 238/266. Grouped extra FINAL tokens stayed 542/542/544; this loss is
primarily additional submission waiting, not shorter local tree acceptance.
These are controlled scheduling screens, not a new demonstrated speedup.
The existing 0.025 runtime default remains unchanged; the prior best explicit
0.0125 benchmark configuration is retained for comparisons.

### Same-context q1 state reuse (experimental, default off)

`LOOPSPEC_RAVEN_Q1_STATE_REUSE=off|store|reuse` tests reuse of real
q1 hidden/injected and physical role KV, not only cached logits. Completed
ordinary inputs and **all real tree inputs** are registered before off-path
tree KV ownership is released. The request-local key includes the complete
retained input history and absolute input identity; the shared request prompt
is fixed. Reuse additionally requires the same q1 FINAL-prefix read bound,
ready parent role prefixes and a fresh stage-zero destination. Existing
progress is never rewound. The consumer retains its own parent mapping and
runs the remaining recurrence and ordered FINAL normally.

The cache uses read-only physical-slot leases and detached endpoint state;
padding and graph scratch are never retained. `STATE_CAPACITY` (same prefix)
bounds storage independently of the unchanged tree-node budget. `store`
performs the same capture/lookup work but never promotes a consumer, and
`STATE_CHECK=1` adds diagnostic GPU transfer checks, not speed measurements.
The prototype requires greedy Raven parallel trees, ordinary causal/cache-only
execution, and deterministic initial hidden. It **rejects fresh stochastic
initialization** rather than silently changing the model's initializer.
Explicit position-indexed initialization is a controlled diagnostic policy,
not the released global-RNG HF path. Sibling-head retention may coexist;
sibling-chain scheduling and private verifiers are not supported here.

The source-frozen Huginn S32/K8/q2=16, tree8/depth6/gate2 follow-up used GPU5,
four official-chat prompts, normal EOS, a 256-token cap, two rounds and a
32-entry cache. It generated 1940 measured decode tokens (the first completion
token is excluded). Kernel-matched LoopSpec / fusion off / capture-only /
reuse measured **19.67 / 24.74 / 24.61 / 24.56 tok/s**. All fusion outputs
match the fresh control. Fusion cycles, actual core batches and valid core
row-iterations remained **1688 / 13520 / 118480** in all three arms.

Of 3790 cold-input lookups, only two could directly reuse q1; both were later
pruned without FINAL consumption. Another 28 matched histories had a changed
FINAL-prefix read bound. The `avoided_core_row_iterations=16` counter is
**gross local q1 steps skipped**, not net work saved: earlier speculative
continuation erased that saving, and the A/B total did not decrease. Cache
snapshots/leases add overhead, so this is not a new speed default. It does not
prove larger same-context redundancy is absent in other workloads, but this
screen does not support it as the dominant bottleneck. Prefer admission and
continuation tied to the surviving FINAL path over simply enlarging caches.

Full outputs, raw metrics, archived source and the CPU regression are in
`results/raven_q1_state_reuse_gpu5_20261005_v4_early_tree/`. A separate single
house-prompt diagnostic checked one real GPU state transfer and all ten role
mappings, matched output IDs, and closed all leases. Its synchronization time
is excluded from the four-arm throughput results. Output identity is not
independent HF or answer accuracy: the arithmetic answers still contain errors.

### Raven fusion: ordinary fallback continuation

Compatible greedy Raven **ordinary causal q1-tree** runs now default to
`LOOPSPEC_RAVEN_ORDINARY_REPAIR=top2_critical`, `SPAN=2` and
`LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES=4`. Actual own-context q1 top-2
prewarms bounded alternative inputs in the existing ordinary CUDA batches;
q2/final selection retains their hidden/KV and progress. Ordered final
verification remains mandatory. Plain LoopSpec, Ouro, sampling and private
block paths do not implicitly enable this policy. Set the flag to `off` for
a matched ablation; explicitly enabling it on an unsupported path fails.

The selective default uses `LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN=0.025`
when q2 is present, or `0.10` with no q2. These measured defaults can all be
overridden explicitly. A one-row budget automatically defaults to `SPAN=1`.
Explicit `REPAIR=top2` retains the old `SPAN=1`, four-row policy. Its experimental
`SPAN=2` reserves part of the same dormant-row budget for a narrow successor
from each alternative's **actual q1 readout**, not an automaton guess. It is
not a proven speedup or a bypass of parent final verification. Compare
different second proposal depths with
`scripts/benchmark_ordinary_fallback.py --q2-depth 0|16|24`; every job retains
fresh same-card controls, normal EOS, full output IDs and row/core counters.

The default `LOOPSPEC_RAVEN_ORDINARY_REPAIR=top2_critical` with `SPAN=2`
shares the same four dormant rows dynamically, without reserving tail slots.
It uses existing q1/q2 readouts and ordered FINAL statistics to estimate
full-path survival, checks existing exact-context successors, and requires
at least one predicted `K`-cycle lead. Deferred candidates may be reconsidered
after real ancestor progress; no stage or KV state is guessed. The risk
estimates are smoothed scheduling heuristics, not calibrated probabilities.
`LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN` is the minimum expected saved
logical cycles, not a GPU-time guarantee. The scope remains greedy Raven
causal q1 trees only. Compare explicit legacy and selective policies using
`scripts/benchmark_ordinary_prewarm.py --q2-depth 0|16|24`.

The experimental `REPAIR=block_critical` competes correction heads and real
readout continuations in the same four-row budget. `REPAIR_RANK=2|3` limits
own-context q1 alternatives; `REPAIR_LOSS_WEIGHT=0|1` optionally prioritizes
positions whose correction would discard more already-advanced q1 suffix
rows. These names have the `LOOPSPEC_RAVEN_ORDINARY_` prefix. Loss is a row-
iteration scheduling proxy, not GPU latency. Every input still executes its
ordinary roles and ordered FINAL; matching token, absolute index, full prefix
and role KV remain mandatory. No independent verifier or larger attention
tree is introduced. `scripts/benchmark_ordinary_block_repair.py` isolates
loss weighting, rank-3 coverage and narrow span-3. Rejection metrics record
discarded work and selected-continuation wait; waits can overlap and must not
be added as GPU time. The experimental policy is not enabled by default.

With q2 enabled, `LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION=keep|cached`
can test exact-context continuation of selected repairs. The measured
S32/K8/q2=24 critical `SPAN>=2` configuration defaults to `keep`; other
schedules (including q2=16), explicit legacy policies and one-row budgets
retain `off`. Explicit environment overrides always win.
`keep` restores saved q1/q2 readouts after all ordinary-batch results are
available, including already-finished FINAL descendants, without replaying
or resetting them. `cached` also fills existing verified q1 suffixes into
ordinary remaining loops, sharing `ORDINARY_CAUSAL_BIRTHS=6` across roots.
Only uncomputed, non-in-flight exact children can receive cached hidden/KV;
advanced rows are preserved. Ordered FINAL and existing per-role KV checks
remain authoritative. Compare q2=16/24 and off/keep/cached with
`scripts/benchmark_repair_wavefront.py --q2-depth 16|24`, which retains fresh
same-card controls, normal EOS, actual output text and full-ID checks.

`LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS=spare|tails` is a separate
q2-on, `top2_critical`, `SPAN>=2` policy. S32/K8/q2=24 defaults to `spare`;
all other schedules retain `off`. `spare`
parks q2-unselected dormant subtrees without discarding hidden/KV or FINAL
fallback, then counts only unparked repairs against the four-row compute
budget. `tails` additionally gives admissible actual-own-q1 continuations
priority over new correction roots. All still require the existing risk and
predicted cycle-lead gate; q2=2K generally leaves no pre-hit tail window.
Parked input storage is separately bounded to twice the active budget (eight
states with four active rows), so this is a compute-versus-storage tradeoff,
not a same-memory experiment. Same-stage descendants cannot consume a parked
producer's unwritten KV. New tails execute ordinary pre/core/post roles in
existing batches, never independent forwards. Compare both ablations with
`scripts/benchmark_early_repair_successors.py --q2-depth 16|24`.

Selective computed-node reuse is an independent, default-off q2=16
experiment: `LOOPSPEC_RAVEN_Q1_SIBLING_REUSE=1`, `SIBLING_SCOPE=repair`,
`SIBLING_CAPACITY=4`, `SIBLING_PER_TREE=1|2` (all flags share the
`LOOPSPEC_RAVEN_Q1_` prefix). It retains only already-computed top-2
correction heads of the selected q1 path. Exact cold ordinary repair inputs
may consume their real q1 hidden, own readout and independently-owned role
KV at birth, then enter normal remaining K graphs. Admission still shares
four dormant rows and requires the existing critical gain/lead gate. A true
tail can be born from that saved own-context readout; nothing skips FINAL.
Cache storage is separate from the active repair budget, and transfer costs
must be included in measured throughput. This does not enlarge the tree or
launch another verifier.
Optional `LOOPSPEC_RAVEN_Q1_SIBLING_CAUSAL=1` permits a checked computed
correction to share its parent's equal-stage ordinary batch. Their exact
full-context causal fork is resolved by the existing role mapping graph;
uncomputed top-2 guesses, lagging/parked ancestors and ordered FINAL remain
guarded. `scripts/benchmark_selective_q1_repair.py` isolates retained-node
reuse, causal promotion and optional `EARLY_SUCCESSORS=spare` storage.
These q2=16 switches remain experimental and default off: the October 4
normal-EOS three-prompt screening reduced 539 to 536 cycles, but the highest
single-run throughput was only 24.08 tok/s and was not a stable >25 tok/s
result. Actual output IDs matched the fresh controls. Local detailed records
and generated text are in `results/raven_q16_computed_20261004_review/`.

First-rejection diagnostics are opt-in via
`LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE=1` and optionally
`LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE_RECORDS=1`. The CPU ledger follows each
tree's selected q1 path to its first **ordered canonical FINAL** disagreement,
including the tail bonus. It distinguishes actual q1 top-2 coverage, a
computed tree child, retained state and the selected successor's progress.
Coherent full-prefix checks exclude rejected ancestors; cohort counts can
overlap, whereas canonical rejection and selected-wait counts are separate.
`PipelineLane.index` identifies the predicted completion's index, not the
offset of that lane's input token. This instrumentation adds no model work,
readback or synchronization, but timing confirmation should disable it.

Experimental `LOOPSPEC_RAVEN_Q1_SIBLING_LAYOUT=chain` with
`SIBLING_SCOPE=repair` and `SIBLING_PER_TREE=2` retains the earliest computed
top-2 correction and its **already-computed actual-own-q1 greedy tail**
before a disconnected second head. Both share the existing four-state
retention cap; no guessed tail acquires hidden/KV. Each state transfers only
after the existing full-context and all-role prefix checks, then runs normal
remaining loops and FINAL. Default layout remains `heads`.
`scripts/benchmark_first_rejection_repair.py --diagnostic` isolates heads,
connected state retention and continuation-biased allocation under the same
eight-node tree budget. Without `--diagnostic` it measures actual throughput.
The first three-prompt screen found 25 cohort first rejections, six already
computed correct children and five retained/used corrections. Twelve actual
top-2 corrections were absent from their tree; 17 rejections were tail bonus
disagreements. Ordinary progress was not entirely lost: 23/25 selected
successors were nonzero-stage. Connected retention added one FINAL-used tail
but did not reduce the 536 cycles; continuation-biased tree allocation used
541 cycles. These switches remain default-off, not a demonstrated speedup.
The uninstrumented, reverse-order two-round confirmation measured 19.59
tok/s for same-kernel native LoopSpec, 23.83 for the prior selective control
and 23.62 for connected retention. Both fusion configurations used 536
cycles and 4,288 actual core batches per three-prompt round; connected
retention was 0.88% slower, not a stable improvement. All 33 valid screening
and confirmation requests matched complete output IDs and normal EOS.
Full IDs, first-rejection records and model text are preserved under
`results/raven_q16_first_repair_20261004_review/`.

Boundary repair is a separate, default-off Raven experiment.
`LOOPSPEC_RAVEN_ORDINARY_REPAIR_BOUNDARY=frontier|aligned|both` uses exact
q1 tree root/tail identities, not an oracle for the future first rejection.
`aligned` avoids parking an already-computed correction at owner q2 when
its real completion receipt has kept pace. It requires critical top-2
repair, early parking and retained continuation. Ranked token IDs alone
cannot qualify: successful full-context, all-role hidden/KV transfer is
mandatory. The child and its existing descendants still run normal roles;
only ordered FINAL can authorize their outputs. Same-batch GPU completion
receipts avoid comparing a newly updated parent to a not-yet-updated Python
child. Active repairs remain four, resident parked states eight, sibling
snapshots four; these are compute and storage caps, not equal total memory
to unmodified LoopSpec.

Optional `LOOPSPEC_RAVEN_REPAIR_BOUNDARY_Q2_SUPPORT=2|4` retains only heads
also supported by the owner's actual q2 candidates. It implicitly enables
`LOOPSPEC_RAVEN_REPAIR_Q2_READBACK=1`. Readback-only q2 supplies scheduling
evidence, **not automaton or q1 overlay updates**, and introduces no model
forward. A separate readback-only control measures its reduction/transfer
cost. The October 4 three-prompt diagnostic kept 47 heads with support-2
(versus 59 unfiltered), used one, and pruned 46. That actual correction
reached FINAL at selection rather than stage 16. However, one added grouped
FINAL was offset by one added empty cycle: all retained 536 cycles. The
uninstrumented same-card two-round comparison measured 23.41 tok/s for the
prior selective control, 23.25 for readback only, and 23.38/23.32 for support
2/4. These are not speedups over the prior control and are not defaults.
All 99 requests across the boundary allocation, frontier, alignment and q2
support screens/confirmations matched full reference IDs and normal EOS.
Archived source hashes, work counters, rejection records and generated text
are available in `results/raven_boundary_repair_20261004_review/`.

`LOOPSPEC_Q1_TREE_RESERVE_POLICY=boundary` is another independent opt-in
allocation: keep the protected spine, then place one missing top-2 head per
parent, root first and then an exact-context or deepest remaining boundary.
It neither knows future FINAL nor adds a model query. The initial screen
increased 536 to 544 cycles, so it was not selected. Diagnostics additionally
distinguish a fresh verified top-2 token from the candidate row actually
available before tree construction; ten of the twelve missing corrections
were absent from that prebuild row. This is not proof that every unqueried
automaton entry was empty.

Experimental `LOOPSPEC_RAVEN_REPAIR_BOUNDARY_TAIL=spare|first|chain` offers a
bounded own-q1 successor of an aligned, physically computed head before
FINAL. It relaxes only the heuristic risk prior, never a dependency or
predicted K-cycle-lead gate, and shares the existing row/span caps. `first`
changes admission priority; `spare` keeps gain ordering. It is off by
default, with no claimed speed benefit. `chain` additionally requires
`LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN>=3` without increasing the four-row
compute cap. For actual own-q1 descendants of a physically retained aligned
head, it corrects the assumption that a matching q2 on a **dormant** owner
already activated the continuation: dormant owners suppress ordinary child
birth. A normal owner, existing matching child, cold/parked state or missing
role dependency retains its original gate. Each new input starts at zero
unless a separately checked computed state is available. Run
`scripts/benchmark_boundary_tail.py --diagnostic` to inspect the selected
head's actual own q1/q2 and exact-prefix successor stages; omit the switch
for timing. The matched controls and full generated text are retained.
`scripts/benchmark_boundary_chain.py` separately controls a plain span-3
increase and corrected dormant-q2 tail admission. Do not interpret a larger
span or a local FINAL stage as net saved cycles without the work counters.
On the same 343-token code request, aligned support-2 moved the selected
repair from stage 16 to FINAL and its own-q1 successor from 8 to 24, but the
next exact input remained at stage zero. The chain-3 prototype advanced that
next input to stage 16; overall cycles nevertheless increased 311 to 313
because grouped extra FINAL fell by one and empty cycles increased by one.
This is a demonstrated local progress improvement, not a throughput win.
Combining existing connected q1 retention with alignment retained the same
four snapshot states; span-2/3 both used 312 cycles, not an improvement over
311. These rejected settings stay opt-in. Complete output IDs matched in
both screens. First-rejection records also include the chosen head's actual
own-q1 prediction and the tree's computed children under that head, to
separate missing tail coverage from a failed state transfer.
The final computed-child audit found all three FINAL-used cached heads on
that request lacked their actual own-q1 continuation in the tree. For the
correction at completion index 331, the reused head predicted token 44 but
the tree's only child below it was token 295. Connected retention therefore
could not reuse that correct tail: this was missing computed coverage, not
merely a dropped matching cache consumer. The combined audit validated all
118 normal-EOS requests, frozen source archives and state/KV ownership
closures. CPU-masked full regression: 2,251 passed, 302 skipped. The experiments
remain off by default; GPU 3 was released after the screens.

Experimental `LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR=repair` re-expands the live,
q2/FINAL-selected repair wavefront from its **own complete-context q1** row.
The already-computed input keeps its state and current stage; its native
bonus becomes a fresh successor-tree root. Top-k tie order does not select
that edge. Complete context, index, absolute position, state identity and
every materialized q1 role cursor are rechecked at consumption. Checked
sibling promotions now publish their own input row, never fabricated logits
for the uncomputed bonus. All successors still finish ordinary remaining
loops and ordered FINAL. The 343-token normal-EOS code screen matched full
native IDs: 54 anchored calls produced 79 q1 inputs, with 63 eventual FINAL
inputs (17 nonroots). It retained 311 cycles / 2,488 actual core batches,
identical to the prior control: this is not a net speedup. A separate cached
birth control likewise retained 311 cycles. Diagnostics and full outputs
are in `results/raven_repair_anchor_20261004_review/`.

`LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR=repair_early` additionally allows an
already-admitted cold native-bonus tail of a physically computed dormant
head. Both input identity receipts, the head's causal q1 provenance, existing
span/active-row bounds and unparked status are required; no new dormant
admission is invented. A tree verified from this input can hand its real
selected q1 suffix to restored exact-input children. Progressed children are
never replaced, and missing roles or a different token/context fail closed.
Cached continuation shares the ordinary six-row birth budget. There is no
new target verifier, forced q1-only acceptance or enlarged eight-node tree.
The earlier GPU screen applies only to selected mode before this additional
handoff change. Early mode and the new handoff have CPU regression coverage,
but their GPU correctness/performance remain unverified: all authorized
non-6 cards were occupied when the short test was attempted. Both modes are
opt-in; no new default or speed claim. Run
`scripts/benchmark_repair_q1_anchor.py --diagnostic` for ID/coverage/work
screening, and omit `--diagnostic` for a separate timing confirmation.

Start a LoopSpec server on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-dev python -m sglang_recurrent.server \
  --model models/Ouro-1.4B \
  --host 127.0.0.1 \
  --port 30000 \
  --loopspec --first 1 --second 2
```

Once the server is ready, generate text from another terminal:

```bash
curl http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "The capital of France is",
    "sampling_params": {"temperature": 0, "max_new_tokens": 128}
  }'
```

Set `"temperature": 1.0` and `"top_p": 0.7` in `sampling_params` to use sampling.

### ECHO-style early-bonus retrieval (prototype)

This repository also includes a greedy-only ECHO integration for looped
transformers. At each q1 readout it records the top-k early bonus logits in a
per-request n-gram automaton. The optional chain mode retrieves one continuation
from verified prompt/output history, extends it through early bonus logits,
and carries its unused suffix on the q1 child lane. A chain token is proposed
only when it belongs to q1 top-k and is within the configured logit gap of q1
top-1. q2 remains the native deeper proposal, and the final LoopSpec readout
remains authoritative. Chain mode does not use tree attention or create extra
SGLang lanes. It is separate from sampling, whose proposal distributions
require exact correction.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-dev python -m sglang_recurrent.server \
  --model models/Ouro-1.4B --loopspec --first 1 --second 2 \
  --echo-ngram 4 --echo-max-breadth 8
```

Add `--echo-chain-depth 4 --echo-chain-logit-gap 1.0` for the single-chain
experiment. Omitting these flags retains the earlier single-token fusion.
For history-chain ablations, `--echo-history-min-support 2` plus
`--echo-history-min-agreement 0.75` requires at least two verified occurrences
of the proposed next token and 75% agreement among all observed successors of
that n-gram. The history chain now ranks next tokens by verified frequency,
breaking ties by recency; q1 bonus-logit extensions remain unchanged. Both
history options default to the permissive values 1 and 0.0.
`--echo-history-logit-gap` and `--echo-bonus-logit-gap` may override the common
gap independently. If history fails the support/agreement filter, retrieval
starts from the cached q1 bonus transition for the same context.
`--echo-chain-branches 2` enables the experimental two-child q1 mode: native
q1 and a distinct ECHO chain head advance as separate batched lanes. They
share one endpoint readback per pipeline cycle, but not attention/KV work.
This mode currently supports at most two q1 children, only for greedy decode.
`run_echo_chain_compare.sh` runs a 20-question GSM8K smoke comparison with
fixed seed and isolated JIT cache; its limited accuracy score is diagnostic,
not a full benchmark.

For new chain runs, each request's server-side `generation_metrics` JSON line
also records `echo_chain_{offered,selected,verified,accepted}_{history,bonus}`.
`history` means the proposed token came from a verified n-gram continuation;
`bonus` means it came from cached q1 top-1 logits. The unsuffixed counters are
totals. `echo_chain_{selected,verified,accepted}_override` counts only chain
tokens different from native q1 argmax. `offered`/`selected` include speculative
lanes that may be pruned; use `accepted / verified` (not `accepted / selected`)
to measure acceptance among proposals that reached final verification. These
diagnostics do not change draft selection and appear only in newly produced logs.
For actual overrides, `echo_chain_override_{selected,verified,accepted,native_would_accept}_{history,bonus}`
breaks the same outcomes down by source. On verified overrides,
`accepted - native_would_accept` is the net change in q1 hits attributable to
the replacement (the native choice is evaluated against the same final token).
In two-child mode, `echo_multi_alternates_{offered,verified,accepted}` and their
`_history`/`_bonus` variants count the additional ECHO child. `pre_rows`,
`recurrent_rows`, and `post_rows` report total pipeline work.

### Bounded native q1 tails (Raven diagnostic)

`LOOPSPEC_Q1_TREE_NATIVE_TAIL_STEPS=1|2` reserves part of the configured
captured-row ceiling for real singleton q1 continuations. With an eight-row
ceiling and captures `1,4,8`, the main tree uses four rows; the additional
inputs use the preceding completed input's **native prediction**, never
top-k tie order or logits borrowed from a different context. Each new input
actually completes its own q1 under the entire owned prefix. Main and tail
hidden/injected/KV states then join the ordinary causal wavefront at K;
existing parents keep their progress and all remaining loops and ordered
FINAL checks are still required. This does not authorize q1-only commits.

This optional prototype currently requires Raven parallel q1, ordinary causal
batching, greedy decoding, width-one capture, `BONUS_OVERLAP=1`,
`BONUS_CORE_GROUP=1`, `BONUS_NODES=1`, `BONUS_MIN_CANDIDATE_PATH=1`, and
`BONUS_CROSS_CYCLE=0` (all names after the first are prefixed
`LOOPSPEC_Q1_TREE_`). It is incompatible with private staircases, target
blocks, tail bridges and ordinary coalesced/patch/two-cycle experiments.
The prefix and progress receipts are parameterized by S/K, but this is not
an Ouro runtime implementation. The default is **off**.

The matched runner fixes the existing eight-row ceiling and capture arenas,
includes both four- and eight-row no-rollout controls and a fresh equally
kernel-optimized LoopSpec control, and charges **every** actual q1 forward:

```bash
.venv/bin/python scripts/benchmark_raven_native_tail.py \
  --root results/raven_native_tail_new --gpu 8 --cap 384 --ids 2,3,6 \
  --rounds 2 --timing-only --require-idle-before-arm
```

Use `q1_tree_coverage_native_wavefront_{births,first_remaining_aligned,final_used,pruned_or_stopped,pending}`
to audit actual consumption and progress, and `q1_total_forward_passes` to
count real model passes. Do not equate the mandatory root of a singleton
forward with a successfully guessed token, or omit its target computation.

The 2026-10-03 same-card GPU9 two-round screen (official chat, normal EOS,
position-indexed diagnostic initializer) found 23.47 tok/s and 1,136 cycles
for the existing eight-row tree, versus 19.14 tok/s and 1,062 cycles for two
native tail inputs. Actual core batches increased from 9,088 to 11,152.
All output IDs matched the fresh LoopSpec reference, and all 324 consumed
native inputs joined their parents at K without a progress rollback. More
continuous submission did **not** offset the extra uncovered q1 work;
leave this prototype off for speed. This screen is not an HF accuracy claim.
See `results/raven_native_tail_gpu9_20261003_v1/native_tail_summary.json`
and `model_outputs.txt` in the same directory for costs and concrete output.

### CPU-only q1 source-context witnesses (experimental)

`LOOPSPEC_Q1_TREE_CONTEXT_WITNESS=shadow|context|mix|repair` retains multiple
already-read q1 rows together with their complete source contexts. Ordinary,
selected-tree, cached and existing bonus readouts share the publisher; this
option does **not** enable a bonus forward or extra device top-k readback.
The default is `off`. It requires greedy q1 trees and existing ordinary q1
updates (`LOOPSPEC_ECHO_UPDATE_LEVELS=q1`).

Exact full-context rows keep priority. For an uncomputed input, the optional
fallback considers only source contexts that are real ancestors of the
queried branch, with matching retained origin and available cycle. It ranks
these by suffix span, recent token/bigram overlap and recency. `context`
uses the best source's row; `mix` reserves alternatives for equally specific
source rows' native top-1 predictions. `repair` preserves the old first two
candidates and uses at most one later slot for a previously absent native
prediction. An ancestor's logits remain
**approximate proposals**, never the new input's own logits or a hidden/KV
receipt. All accepted inputs still complete the ordinary remaining loops
and ordered FINAL checks. No S/K-specific stage shortcut is introduced.

`shadow` returns the existing proposal unchanged. It freezes all candidate
variants before verification and assesses them only if that full input's
real q1 result is subsequently read. These counters are conditional on
reaching verification, not a complete or independent accuracy benchmark.
Memory is bounded to 512 source rows / 24 per last token and 1,024 pending
assessment receipts. Final rejection prunes incompatible branches but keeps
consumed, compatible ancestor rows for later retrieval. Subsequent pruning
checks only the newly committed prefix delta, not every old ancestor's full
context; multi-token commits still validate the complete new segment.

The matched runner fixes the eight-node/depth-six best preset, graph arenas,
gate, warmup and kernel switches and includes a fresh LoopSpec reference:

```bash
.venv/bin/python scripts/benchmark_raven_context_witness.py \
  --root results/raven_context_witness_new --gpu 8 --cap 384 --ids 2,3,6 \
  --rounds 2 --timing-only --require-idle-before-arm
```

`context_witness_summary.json` includes candidate counters, actual core work,
continuous FINAL reuse and shadow/control execution parity. Full model
answers are retained in `model_outputs.txt`. Do not treat more retrieved
candidates or high conditional q1 agreement as demonstrated acceleration.

Initial same-card GPU9 screen (2026-10-03, three chat/EOS prompts, two rounds):
the control ran at 23.42 tok/s, 1,136 cycles and 276 extra continuous FINAL
inputs; `context` gave 22.87 tok/s, 1,144 cycles and 268 extra inputs;
`mix` gave 22.92 tok/s, 1,136 cycles and 276 extra inputs. All output IDs
matched the fresh LoopSpec reference. The matched one-round GPU8 shadow
diagnostic covered 214/364 later-computed native q1 labels versus 208/364 for the unchanged baseline,
but this small retrieval improvement did not yield more physical FINAL
reuse. These initial variants are not a new speed default. Source-frozen
results and actual answers are under
`results/raven_context_witness_gpu9_20261003_v1/` (timing) and the equivalent
`gpu8` directory (diagnostic). The conservative `repair` variant is a
separate follow-up, not part of that first screen.

The follow-up (`results/raven_context_witness_gpu9_20261003_v2/`) extends
the check to eight prompts, two rounds, normal EOS and a 384-token cap.
The fixed eight-node control achieved 22.04 tok/s, 3,068 cycles and 612
extra continuous FINAL inputs; conservative `repair` achieved 21.87 tok/s,
3,074 cycles and 606 extra inputs. Extra FINAL inputs per tree were
0.654 versus 0.652. Both had 610 no-commit cycles. All 48 output sequences
matched their same-prompt/round LoopSpec reference, with no capped requests
or independent bonus/target-block forwards. The original control remains
the performance choice; witness modes remain **off by default**.

Full-context future-input lookup hits were zero in this extended check:
retaining complete *source* identity did not make old ancestor logits the
uncomputed future input's own logits. The diagnostic top-3 coverage gain
did not turn into more physical FINAL reuse. Source archives, per-request
metrics and model answers are retained with the results. These runs use the
position-indexed diagnostic initial-state seed and are not an HF accuracy
benchmark; several arithmetic answers are wrong in the baseline as well.

### Attribute candidates to the first miss on the final surviving path

`LOOPSPEC_Q1_TREE_FRONTIER_LEDGER=1` is an **off-by-default diagnostic** for
`LOOPSPEC_Q1_TREE_CONTEXT_WITNESS=shadow`. It freezes baseline/context/mix/repair
CPU proposal trees before GPU verification, using the identical history,
node/depth budget and allocator parameters. Baseline replay must reproduce
the actual tree. Counterfactual lookups do not update memory, LRU order,
candidate receipts or lookup counters, and do not launch model work. The
initial diagnostic supports greedy main trees without independent bonus,
native-tail or bridge rollouts; no model-specific S/K shortcut is used.

The selected path's first missing q1 child is settled against ordered FINAL
commits using the root's full retained context and absolute input index.
Dead ancestors, an earlier FINAL rejection, a wrong tail bonus, exhausted
depth/budget, EOS and length limits are not credited as repair opportunities.
Even a matching bonus must subsequently be consumed as an input and reach
FINAL. An alternative qualifies only if it preserves all known preceding
q1 edges, allocates the missing token without widening the captured graph,
and that input's q1 row was not already available at launch. Cached FINAL
inputs that its allocation would remove are reported separately as risks.
Cache-use attribution checks the actual supplying tree's branch/index pair
as well as the full input prefix; a same-prefix cohort is not automatically
credited with another tree's physical state reuse.
Unique input positions are deduplicated; opportunities are **not measured
token/cycle savings**, and unseen continuations after the first miss are not
assigned oracle labels.

```bash
.venv/bin/python scripts/benchmark_raven_q1_frontier.py \
  --root results/raven_q1_frontier_new --gpu 8 --cap 384 --ids 2,3,6 \
  --rounds 2 --require-idle-before-arm
```

The runner compares the fixed eight-node/depth-six control, candidate-row
shadowing, and full frontier attribution against a fresh LoopSpec reference.
It checks exact output IDs, cycles and actual model work across shadow arms.
`frontier_summary.json` contains aggregate funnels and parity;
`frontier_cohorts.json` retains frozen trees, candidate ranks/sources, first
miss positions and FINAL outcomes; `model_outputs.txt` contains actual answers.
`--timing-only` disables detailed records but keeps frontier accounting, so
the frontier arm still measures **diagnostic overhead**, not deployment speed.

The 2026-10-04 matched screen (eight prompts, three arms, cap 384, normal EOS)
completed on GPU0/1 after an unrelated job occupied GPU8/9 during a retry.
All 24 output sequences matched the fresh same-card reference; shadow/control
cycles and model work were identical. Of 468 trees, 374 stopped at a missing
q1 candidate. FINAL attribution removed 70 dead-ancestor, 15 earlier-prefix
rejection, 44 wrong-bonus and 3 termination-censored cases, leaving 242 live
frontiers. Of these, 211 were within the first two edges after the root.
At unchanged budgets, context/mix/repair proposed respectively 11/18/9
eligible first-miss inputs, while risking displacement of 23/22/4 existing
cached FINAL inputs. These quantities are not measured net saved cycles.
All nine conservative-repair opportunities were immediately after the root.
The default proposal policy is unchanged; stronger shallow candidate
selection must also protect useful existing continuations. See
`results/raven_q1_frontier_20261004_review/report.json` and `examples.json`
for the source-verified audit, caveats and concrete token-level examples.

### Fixed-budget root graft (experimental)

`LOOPSPEC_Q1_TREE_ROOT_GRAFT=cover|repair|novel` is off by default. It requires
`LOOPSPEC_Q1_TREE_CONTEXT_WITNESS=shadow` and greedy online main trees without
independent bonus/tail/bridge rollouts or frontier replay. First build the
unchanged baseline tree. Then add at most one missing root child, paying for
it by removing the deepest terminal leaf at edge depth >= 3. All existing
depth-one/two edges and internal nodes remain; BFS indices, ancestry masks,
positions and leaf paths are rebuilt. The actual node count and captured
width do not grow, but one deep path may shorten by one input.

`cover` uses only the old root top-k; `repair` can use a compatible ancestor's
already-read native q1 top-1 in a lower-ranked slot. This historical evidence
is an approximate proposal for the new context, **not** that context's own
logits or permission to commit. Exact full-context baseline rows are left
alone. `novel` additionally requires the first missing repair candidate to
be absent from the entire old root row; otherwise keep the baseline tree
intact. It does not skip over a higher-ranked missing old candidate to hunt
for novelty. This separates genuinely new q1 evidence from indiscriminate
old top-k expansion. Ordinary remaining recurrences, joint K core/POST, KV checks and
ordered FINAL commits are unchanged. No extra model forward is introduced.
`LOOPSPEC_Q1_TREE_ROOT_GRAFT_MIN_DEPTH` defaults to 3 (edges, root at zero)
and cannot be lowered below 3.

```bash
.venv/bin/python scripts/benchmark_raven_root_graft.py \
  --root results/raven_root_graft_new --gpu 8 --cap 384 --ids 0,1,2,3 \
  --rounds 2 --heldout --timing-only --require-idle-before-arm \
  --arms tree8_control,witness_shadow,root_cover,root_repair,root_novel
```

The matched Raven S32/K8 experiment keeps the eight-node/depth-six budget,
gate and wavefront settings fixed. It includes a fresh same-card LoopSpec
reference; `--heldout` uses four new prompts independent of the earlier
eight-prompt frontier ledger. Compare shadow/control for memory overhead,
cover/shadow for allocation, and repair/cover for candidate evidence. All
outputs and token IDs are saved. Graft counters distinguish proposals,
q1 selections and physically reused inputs that reach FINAL. Diagnostic
records also identify removed leaves subsequently needed by the surviving
path. These gains/risks alone are not saved cycles: compare total cycles,
actual core batches, and timing-only throughput before enabling the policy.

The first 2026-10-04 root-graft screen completed 80 requests on GPU0/1, all
with exact same-card LoopSpec output IDs and normal EOS. Eight development
prompts gave 1534/1536/1532 cycles for control/cover/repair; four new prompts
(two rounds) gave 1576/1572/1570. Timing-only repair was 23.03 tok/s versus
23.13 for the fixed-tree control: the small cycle reduction did **not** prove
a throughput improvement. Development repair records separated 94 novel
q1 grafts (10 added cached FINAL inputs, one needed donor removed) from 300
old-candidate grafts (five added inputs, nine needed donors removed).
These are cohort-level gains/risks, not net cycle savings. They motivated the
more conservative `novel` gate, selected from development evidence. The
four new prompts are reused in follow-up screening, not a new untouched
test set. Source archives, full answers and the audit are retained under
`results/raven_root_graft_gpu{0,1}_20261004_v1` and
`results/raven_root_graft_20261004_review/report.json`.

The conservative follow-up completed another 48 exact-ID, natural-EOS
requests. On the eight development prompts, `novel` used 91 grafts, realized
nine added cached FINAL inputs and displaced one needed donor; unique extra
FINAL inputs rose 306 -> 312 and cycles fell 1534 -> 1528. Mean q1 acceptance
(including root) rose 1.887 -> 1.901. On the four other prompts (two rounds),
112 grafts realized six added cached FINAL inputs and requested no removed
leaf; unique extra FINAL inputs rose 306 -> 310, cycles fell 1576 -> 1572,
and mean q1 acceptance rose 1.824 -> 1.845. Yet timing-only throughput was
22.86 vs 23.26 tok/s for the unchanged tree. Tree calls increased 500 -> 504
and captured tree rows 3964 -> 3996 in that set. Better local candidates did
not establish an overall speedup; keep the policy experimental/off. Actual
core batches fell 12608 -> 12576, but fewer batches do not guarantee less
row work or lower latency. The row-iteration proxy in reports mixes unpadded
ordinary rows and captured tree rows; it is not physical padded-kernel FLOPs.
See `results/raven_root_novel_20261004_review/report.json` and the full
answers in `results/raven_root_novel_gpu{0,1}_20261004_v1/model_outputs.txt`.

### Raven pipeline-depth controls

`scripts/benchmark_raven_pipeline_depth.py` keeps corrected Huginn/Raven's
total recurrence count at **S=32** and sweeps `--first K` over 1/2/4/8/16:
these mean 32/16/8/4/2 pipeline levels, not different target-model depths.
The second readout stays at absolute recurrence 16 for K1/2/4/8. K16 is a
separate q1-only + FINAL boundary case; it does not have a distinct q2.
Changing K changes the q1 readout's depth as well as the pipeline depth, so
this is a schedule ablation, not an isolated causal effect of level count.

Each invocation includes three fresh, same-card arms: native LoopSpec
scheduling; the same scheduling with shared RMS/adapter and K-step graph
optimizations; and the current causal-wavefront/tree fusion with those
shared optimizations. The fusion keeps eight nodes, depth six, gate two,
warmup 32 and q1 top-k automaton updates. Witness/root grafts, independent
bonus forwards, private target blocks and diagnostic synchronizations are
off. K1 disables only K-step graph grouping (ordinary grouping requires
K>=2), keeping ordinary and regular joint core/POST graphs. Its native
lane bound is 168, so fusion capacity is never the old invalid fixed 64:
the wrapper uses `max(64, native_lane_bound)` for every schedule.

```bash
.venv/bin/python scripts/benchmark_raven_pipeline_depth.py \
  --root results/raven_pipeline_depth_new_K8 --gpu 8 --first 8 \
  --cap 384 --ids 0,1,2,3,4,5,6,7 --rounds 2 --require-idle-before-arm
```

Use an idle GPU other than 6. Official chat, normal EOS, BF16, single-split
attention, position-indexed state seed 0, and memory fraction 0.60 are
shared across the arms. The driver archives source and prompt manifests,
rejects source drift, checks exact output IDs by `(round, prompt_id)` and
request-aligned metrics, and saves `model_outputs.txt/json` and
`pipeline_depth_summary.json`. Failed arms have no speedup ratio and are
excluded from timing conclusions. Acceptance includes the input root;
cohort survival/conversion and committed-input q1/FINAL agreement are not
unconditional q1 accuracy. For every completed request, the audit checks:

`pipeline_cycles = decode_FINAL_tokens - extra_grouped_commits + no_commit_cycles`

The 2026-10-04 review, CSV and all complete model answers are under
`results/raven_pipeline_depth_20261004_review/`. K4/K8 additionally receive
cross-card confirmations on GPU2/3 with reversed arm order. Source archives
are independently verified: serving and shared harness code are identical;
only the benchmark wrapper changed to guard K1 grouping and failed-arm
reporting. These are eight-prompt, two-round schedule screens, not a full
accuracy or long-context benchmark. Output identity does not establish
independent HF reference accuracy.

The complete screen contains 336 exact-ID, natural-EOS requests (five
depths plus two cross-card confirmations, three arms, eight prompts, two
rounds). Rates are total decode tokens / total decode seconds; cycles below
are totals for 16 requests, excluding prefill's first completion token.
Primary same-card results:

| Levels (K) | Original tok/s | Shared-kernel tok/s | Fusion tok/s | Fusion/shared | Cycles: original -> fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 (1) | 5.499 | 5.615 | 5.232 | 0.932x | 33152 -> 33204 |
| 16 (2) | 12.684 | 12.982 | 11.869 | 0.914x | 13894 -> 13876 |
| 8 (4) | 19.166 | 19.554 | 19.230 | 0.983x | 6204 -> 5786 |
| 4 (8) | 18.091 | 18.546 | 21.245 | 1.146x | 3680 -> 3068 |
| 2 (16, q1-only) | 11.652 | 11.898 | 14.414 | 1.211x | 3194 -> 2554 |

Primary GPUs are 0/1/2/3/7 respectively; do not infer a hardware-controlled
global K optimum from absolute cross-GPU rates. K4/K8 were also each run on
both GPU2 and GPU3: K4 fusion/shared ratios were 0.983/0.985; K8 ratios were
1.148/1.146. Native/shared-kernel LoopSpec was faster at K4 on both cards,
while fusion was faster at K8. Against the faster of those two optimized
native settings, fusion K8 gains **1.108-1.121x overall**, 1.147-1.162x on
arithmetic and 1.059-1.069x on mixed. Comparing only identical K would
overstate the advantage over a tuned baseline.

The root-context survival fractions at K1/2/4/8/16 were
9.1/18.6/43.8/81.6/96.3%. Mean local q1 acceptance (including root) was
3.322/2.501/2.123/1.887/1.780, but extra grouped FINAL commits per tree were
only 0.042/0.126/0.372/0.654/0.742. K1's 44 extra grouped commits were offset
by 96 added no-commit cycles; K2's 144 were offset by 126. K4/8/16 added no
no-commit cycles, so their extra grouped commits equalled the saved cycles.
Thus high local acceptance at very early q1 does not demonstrate useful
target-path drafts. K4 saves 6.7% of cycles without a throughput gain; K8
saves 16.6% and decreases actual core batches from 29440 to 24544, with
98.3% of tree calls sharing their core work with ordinary rows. The row-work
proxy still increases and is not physical padded FLOPs. K16 has the largest
relative speedup, not the fastest absolute fusion: its deeper q1 and the
absence of a distinct q2 change the cost/quality tradeoff.

### ECHO q1 block verification (experimental)

For the graph-preserving prototype, use `--echo-ngram 4
--echo-q1-graph-prefetch` with `--loopspec --first 1 --second 2`. ECHO
nominates a one-token lookahead at q1. The existing pre/core/post decode CUDA
graphs evaluate it; only a q1 match seeds the next early chain token. The lane
then continues through LoopSpec's q2/final pipeline. Native q1 argmax is never
overridden, and a prefetched child waits until its parent's KV at the next
recurrence depth is ready. Graph capacity includes one extra lookahead lane.
`generation_metrics` records `q1_graph_prefetch_attempts` and
`q1_graph_prefetch_matches`.

This is **not yet a lossless or faster implementation**. On a 20-prompt GSM8K
smoke test (Ouro-1.4B, greedy, 3-shot, GPU 7), the q1-hit-gated prototype
matched the native LoopSpec token sequence on 16/20 prompts. At one divergent
final readout, the two highest BF16 logits changed from 18.875/18.75 to a
18.75/18.75 tie under the changed batch schedule. The gated version ran at
97.7 decode tok/s versus 137.6 for native LoopSpec on the same GPU and 20
prompts (0.71x throughput); its pipeline cycles rose from 2687 to 3616.
The prototype retains graph and pipeline structurally, but its extra q1 graph
replay has not shown a speedup and bitwise greedy parity is not established.
See `results/echo_q1_graph_gated_gsm8k20_gpu7_20260923/speed_summary.json`.

The older `--echo-q1-block-size` path below remains only as an eager ablation;
it disables decode graphs and does not preserve LoopSpec's overlap.

`--echo-q1-tree-nodes 4 --echo-q1-tree-depth 3` enables an experimental Ouro,
greedy, K=1 q1 tree path. A new q1 child enters the normal LoopSpec wavefront
in its birth cycle. Its ECHO `TARGET_VERIFY` tree runs on a private CUDA stream,
with separate graph inputs, Triton attention scratch, and graph memory pool,
while the other lanes' q2/final role graphs are queued on the main stream.
After target verification, a Triton selector follows the longest greedy ECHO
path on the GPU. The host receives only a pinned-memory compact record
`[accepted_length, accepted_node_indices..., next_token]` plus the accepted
nodes' small top-k lists needed by ECHO's CPU automaton; it no longer reads
all tree-node argmaxes or full logits. Only after both streams have submitted
their work is this record read back. Accepted successor q1 states and KV are
cached and released in their ordinary later birth cycles; no descendant is
advanced to q2 early.
The tree is used only when a verified history n-gram has a continuation;
otherwise q1 uses its ordinary role graph. The implementation does not silently
fall back to eager execution.
For a separate experimental attention path, set
`LOOPSPEC_TREE_DECODE_ATTENTION=1`. It packs each tree/block node's prefix and
ancestor KV into its own list and runs SGLang's ordinary split-KV DECODE
kernel without removing CUDA graphs or pipeline overlap. This is not yet a
lossless production default; see `docs/q1_decode_tree_attention.md` for
matched output and throughput checks.
`--echo-q1-tree-min-history-support N` further requires the current verified
`ngram-1` suffix to have occurred at least N times in the prompt or final
committed output. Speculative q1 branches do not increase this count. The
default is 1 (the original behavior); this is a launch filter, not a change
to token selection. `generation_metrics.q1_tree_skipped_low_support` counts
the launches it suppresses.

Speculative launches are now yield-gated. By default, after two observations
for an ECHO root-token bin, q1-tree launches are suppressed while the EMA of
accepted path length is below 2; one probe is still allowed after every eight
skips so online memory changes can reopen the bin. Set
`--echo-q1-tree-min-mean-accepted 1` to disable that gate. For the separate
q1-block probe, the default minimum path is `tree-depth - 1` (5 tokens at depth
6), and after two observations of a path length its block is suppressed if
the EMA accepted fraction is below 0.75. Override these with
`--echo-q1-block-min-tokens` and
`--echo-q1-block-min-acceptance-ratio`. A gated launch simply stays on the
ordinary lossless LoopSpec path; it does not change token selection.

The q1 tree uses two-tier online memory. Its history trie stores verified
n-grams; q1 top-k rows are now keyed by the trailing context n-gram rather than
just the last token, avoiding cross-context overwrite. Rows from q1-accepted
tree descendants remain in a bounded lane-local overlay so only that surviving
branch can use them before final verification. Final commits promote rows into
the request cache and insert verified n-grams; pruned branches never promote.
History paths keep priority and contextual q1 rows fill remaining unique-node
slots. `generation_metrics` reports staged/promoted rows, contextual refill
nodes, committed-cache/branch-overlay hits, and candidate-versus-accepted node
counts split by history/cache/overlay source. For controlled ablations,
`--echo-q1-tree-static-memory` freezes prompt-seeded history and disables row
promotion, while `--echo-q1-tree-history-only` learns verified n-grams without
top-k rows.

A same-GPU-7, three-prompt, two-round 256/512-token ablation with Ouro-1.4B,
depth 6 and 16 tree nodes found that support threshold 3 improved 512-token
aggregate decode throughput from 134.0 to 141.6 tok/s by reducing q1 tree
calls from 502 to 240 and tree GPU time from 4.72 to 2.29 seconds. Native
LoopSpec was still faster at 149.5 tok/s. Threshold 5 reached 142.9 tok/s
mostly by suppressing the tree, so threshold 3 is the more useful exploratory
setting; neither threshold is a validated default for broader tasks. See
`results/q1_automaton_history_support_{1,3,5}_gpu7_20260926/summary.json`
and `results/q1_automaton_history_native_gpu7_20260926/summary.json`.
At threshold 3, the 512-token 8/16/32-node sweep measured 137.9/141.6/135.3
tok/s respectively; 16 nodes remained the best tested budget. With 16 nodes
and explicit block commit, 512-token cycles fell from 3436 to 3122, but
throughput stayed at 141.1 tok/s because 104 block calls added 2.22 seconds
of measured block-prefix GPU work, only 0.81 seconds of which overlapped the
two-cycle role-graph window. This block-commit path remains experimental and
has no broad output-equivalence guarantee. See
`results/q1_automaton_history_support3_budget_gpu7_20260926/summary.json`
and `results/q1_automaton_history_support3_block_gpu7_20260926/summary.json`.

`--echo-q1-block-bonus-prefetch` is an additional opt-in on top of
`--echo-q1-block-commit`. While the block's final check runs, it sends the
tree's predicted bonus token through an independent q1 lane using the full
verified-tree q1 KV prefix. Only a fully accepted block whose final bonus
matches that token promotes the lane and its q1 successor; all other cases
discard it and use the ordinary continuation. The previous frontier's
deferred KV cleanup retains this new lane until that decision is made.
`generation_metrics` reports attempts, full accepts, token matches, and
promotions. On GPU 7, three matched 512-token greedy prompts produced the
same text as block commit without bonus prefetch, with 54 promotions, 1530
versus 1572 cycles, and 141.8 versus 135.3 aggregate decode tok/s. This is
a narrow experimental comparison, not a general speedup or correctness claim.

For the four-stage greedy Ouro schedule, add both
`--echo-q1-block-bonus-q2-overlap` and
`--echo-q1-block-bonus-wavefront` to carry a staggered continuation across a
full block commit: the bonus lane reaches q2, its q1 child reaches q1, and
their q1/q2 alternatives remain separate branches until final selection.
The bonus q2 and child q1 use one mixed-stage decode batch while the block's
final check runs on its private stream. A rejected block drops both lanes.
The flags are experimental and require the bonus-prefetch/commit flags;
sampling and attention-bearing pre/post roles are not supported by this path.
On the same three GPU-7 512-token prompts, text matched the earlier block
baseline; cycles fell from 1530 to 1505 relative to bonus-q1-only, while
aggregate decode throughput changed from 141.8 to 142.8 tok/s. See
`results/q1_block_bonus_wavefront_batch_fixed_gpu7_20260926/summary.json`.

Further GPU-6 checks show why this is not yet a reliable speedup. On three
512-token prompts, a fresh native LoopSpec run reached 144.8 tok/s, while the
16-node, depth-6 wavefront reached 143.0 tok/s despite reducing cycles from
1743 to 1494. Its 54 bonus q2/child batches spent 0.425 s on GPU, only 0.024 s of
which overlapped the block final stage. An experimental one-cycle-earlier bonus
lane was removed: it diverged near the start of a prompt and did not improve
the stable repetitive prompt (3.05 s versus 3.00 s). Lowering the block path
minimum from five to four, or shrinking the tree from 16 to eight nodes,
also changed that stable prompt's output at character 48, so neither is a
validated fast configuration. Separate native-only runs themselves diverged
on the other two long prompts, so those text hashes cannot establish exact
parity without a more deterministic reference. See the
`results/q1_block_bonus_wavefront_nativecheck_gpu6_20260926/`,
`results/q1_block_native_repeat_gpu6_20260926/`,
`results/q1_block_bonus_wavefront_min4_gpu6_20260926/`, and
`results/q1_block_bonus_wavefront_width8_gpu6_20260926/` directories.

An attempt to defer bonus q2 and its child q1 into the next ordinary mixed
stage batch removed the separate continuation's 0.425 s GPU work, but did not
improve throughput: 141.4 tok/s and 1528 cycles versus 143.0 tok/s and 1494
cycles for the separate batch. Its repetitive prompt changed at character 48.
A q2-only control matched that prompt but fell to 131.3 tok/s and 1602 cycles,
showing that dropping the child wavefront loses too much overlap. These
main-batch variants were removed pending a way to preserve the child lane's
state and pipeline timing exactly. Results are in
`results/q1_block_bonus_mainwavefront_q1rebase_gpu6_20260927/` and
`results/q1_block_bonus_mainwavefront_q2only_gpu6_20260927/`.

An opt-in `--echo-q1-block-bonus-tree-cache` experiment extends the ECHO q1
verification by two accepted nodes: the block-end bonus and its q1 child. The
bonus q2 row joins the ordinary role batch, and the child's KV cursor is now
materialized only after the bonus is actually promoted (allocating it earlier
allowed branch retention to reclaim it). This removed the separate continuation
read wait on the repetitive arithmetic prompt (about 364 ms to 22 ms), but did
not improve end-to-end throughput: the matched 512-token arithmetic run was
121.6 tok/s with the cache versus 176.7 tok/s without it, while tree calls rose
from 55 to 102 and pipeline cycles from 275 to 321. A matched three-prompt
512-token run completed without a cursor crash but matched native output on
0/3 prompts and reached 141.4 versus 151.0 aggregate tok/s (1448 versus 1667
cycles). That mixed run included a small next-tree suppression experiment that
was subsequently removed because it did not reduce tree calls. A final repeat
could not start: GPU 6 had only 4.26 GiB available and the benchmark's
`--mem-fraction-static=0.55` was below SGLang's reported minimum of 0.645.
Treat the mixed result as indicative, not a final-state measurement. Keep this
flag off: reducing the continuation wait is outweighed by extra tree work and
cycle overhead, and exact output parity is not established.
Logs and summaries are under
`results/q1_block_bonus_treecache_gpu6_20260927_r9/`,
`results/q1_block_bonus_treecache_ablation_gpu6_20260927/`, and
`results/q1_block_bonus_treecache_adaptive_mixed_gpu6_20260927/`.

The experimental automaton-content ablation separates the launch gate's
4-token n-gram from its verified history pattern length. Set
`LOOPSPEC_ECHO_Q1_HISTORY_SPAN=8` and
`LOOPSPEC_ECHO_Q1_HISTORY_CHAIN=1` before starting the server to insert both
4-token and 8-token final-verified windows and retrieve frequent history
chains. The longer windows are inserted at final commit only; q1-accepted
branch-local logits remain provisional until then. With support threshold 3,
16 nodes, depth 6 and root-token mean-accept threshold 3, the mixed-prompt
512-token short test increased accepted tokens per tree call from 4.00 to
4.59 while reducing calls from 240 to 210 and tree GPU time from 2.29 to
2.01 seconds. Throughput changed from 141.6 to 142.5 tok/s, a small gain
that needs broader validation. Explicit block commit under the new setting
fell to 137.9 tok/s despite more accepted block tokens; do not enable it for
speed. Rebuilding ECHO failure links every 64 final commits did not improve
acceptance or throughput in this ablation; that experimental switch was not
retained. Doubling the
frequency weight of final-committed long patterns also left the tree structure
unchanged, so it was not retained either. See
`results/q1_automaton_span8_chain_mean3_gpu7_20260926/summary.json` and
`results/q1_automaton_span8_chain_mean3_block_gpu7_20260926/summary.json`.

For 3072-token outputs, the online automaton can accumulate longer useful
chains. With 16 q1 tree nodes and the same span-8 history, raising the q1
chain/block depth from 6 to 10 improved the mixed-prompt throughput and cut
pipeline cycles. In a fresh 20-question GSM8K long-generation comparison,
depth-10 fusion reached 155.4 tok/s versus native LoopSpec's 125.9 tok/s;
18/20 questions were faster. These forced 3K continuations are throughput
tests, not answer-accuracy tests, and only 6/20 raw output sequences matched
native LoopSpec. Keep block commit experimental. The settings, crossover
checks, slower cases, and output-parity diagnosis are in
[docs/q1_long_context_depth_sweep.md](docs/q1_long_context_depth_sweep.md).

On 20 cached GSM8K test questions used as single-question prompts (one
512-token run each, **not** the few-shot accuracy benchmark), native LoopSpec
ran at 143.3 tok/s, the 4-token support-3 tree at 134.4 tok/s, and the
8-token-history chain at 135.3 tok/s. Accepted tokens per tree call rose from
4.23 to 4.65, but tree calls also rose from 731 to 809. Two independently
started native servers produced identical text on all 20 prompts; a server
with the tree configured but zero tree launches also matched native 20/20.
The old and new tree paths matched native text on only 6/20 and 7/20 prompts,
respectively. Thus actual q1-tree execution, not just graph capture or the
server configuration, is implicated in output divergence. These tree paths
remain experimental and must not be described as lossless. See
`results/q1_automaton_gsm8k20_baseline_gpu7_20260926/summary.json`,
`results/q1_automaton_gsm8k20_span8_chain_gpu7_20260926/summary.json`, and
`results/q1_automaton_gsm8k20_tree_disabled_gpu7_20260926/summary.json`.

`--echo-q2-tree-prefetch` is a separate, default-off greedy Ouro experiment.
When q1 accepts multiple nodes, it runs one q2 `TARGET_VERIFY` graph on that
same selected path, caches q2 hidden/KV and logits, and substitutes them at
the descendants' ordinary q2 cycles. It does not add q2 branches or change
final commit timing. On a three-run 512-token arithmetic prompt, it reused
444 q2 rows/request but reduced throughput from 103.2 to 80.4 tok/s; pipeline
cycles stayed at 521. See `results/q2_tree_compare_20260924.md`.

`--echo-q1-block-consume` currently runs a guarded block-overlap probe, not a
faster decoder. Its fixed block graph width follows `--echo-q1-tree-depth`
(for example, width 6 at depth 6); shorter accepted paths are padded. Once a
q1 child reaches the cycle before its parent's final readout, its accepted
path runs through q2/q3 on a private stream and shadow KV branch while the
normal LoopSpec wavefront uses the main stream. An uninitialized private `kv_indptr[0]` previously made its
KV prefix indices zero; the private buffers are now zero-initialized and the
prefix indices match the ordinary path. The root hidden still differs; the
block uses TARGET_VERIFY while the ordinary path uses DECODE (up to 0.453
in a 128-token mixed-prompt probe). A temporary commit trial did not establish
exact output equivalence, so commit is now an explicit opt-in via
`--echo-q1-block-commit`; without it, the original pipeline alone commits
tokens. On GPU 6, a 64-token arithmetic smoke run
successfully captured width-6 graphs for stages 1/2/3; 16 discard-only stage-3
probes produced 48/48 greedy-token matches against the ordinary pipeline.
This is a short token-parity check, not full-logit equality or broad correctness,
and does not enable commit by default. A matched 256-token run with explicit
commit produced identical text hashes to native, but throughput was 81.9 vs
165.8 tok/s and both modes used 264 pipeline cycles; this opens the path for
experiments, not a speedup claim. `q1_block_prefix_calls`, `q1_block_overlap_gpu_seconds`,
`q1_block_root_stage1_max_error`, and `q1_block_root_stage1_nonfinite` measure
the probe. With the commit gate closed, the stage-3 block graph now runs in a
discard-only mode; `q1_block_stage3_compared`,
`q1_block_stage3_token_matches`, and `q1_block_stage3_token_mismatches` compare
its predicted tokens against the ordinary pipeline when the same input token
reaches final. This checks greedy token parity, not full-logit equality.
The aligned q2 per-layer attention trace and repeated q1-tree correctness
baseline are in `docs/q1_attention_tree_baseline.md`. Start with depth 2 to
confirm graph capture, then try depth 6; block commit remains deliberately
disabled until the block output matches ordinary DECODE on the same prompts.

On one Ouro-1.4B, GPU-6, 32-token greedy sanity prompt, the dual-stream version
made 9 tree calls (5 accepted more than the root), reused 16 q1 rows, and ran
at 105.8 decode tok/s over 43 cycles. CUDA-event timing placed 69.2 of the
tree's 71.6 GPU milliseconds inside the concurrent role-graph time windows;
this establishes stream-timeline overlap, not necessarily simultaneous kernel
occupancy. A second 64-token math prompt ran at 99.0 tok/s over 97 cycles.
Native LoopSpec on the same code, prompts, and GPU ran at 128.1 and 118.3
tok/s respectively. Both sample outputs matched native exactly, but broad
correctness and throughput results have **not** been established. An earlier
eager eight-node run diverged by one token, so this remains experimental, not
a lossless release. With the GPU selector, one 32-token prompt matched native
on 20 consecutive repeat requests at about 100--107 decode tok/s, but an
earlier first request on a fresh server differed by one token; a second fresh
server did not reproduce that first-request mismatch. This is not evidence of
bitwise correctness or a net speedup. Keep the flag off for normal benchmarking;
`generation_metrics` reports calls, skipped lookups, cached q1 rows, accepted
lengths, CPU tree submit/join time, and CUDA-event tree/overlap windows.

`--echo-q1-block-size 4` selects a separate greedy-only, single-chain path.
The last final-readout token anchors the chain; verified-history and q1-bonus
n-grams supply up to three following drafts. SGLang causal `EXTEND` evaluates
the whole draft at q1, then the accepted q1 prefix reuses its hidden states
through the remaining recurrent iterations. The final readout verifies that
prefix again and commits only its own matching prefix. Rejected tail KV is
freed before the next block. This path has no tree attention and currently
does not overlap adjacent blocks, so it is a correctness/acceptance prototype,
not an established speedup. It cannot be combined with `--echo-chain-depth`
or sampling. Omit the flag to retain the original LoopSpec pipeline.

```bash
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m sglang_recurrent.server \
  --model models/Ouro-1.4B --loopspec --first 1 --second 2 \
  --echo-ngram 4 --echo-max-breadth 8 --echo-q1-block-size 4
```

Server `generation_metrics` records `q1_block_calls`, draft/accepted token
counts at q1 and final, rejection counts, and draft source counts. The block
path uses eager `EXTEND`; it does not capture unused decode CUDA graphs. On
installations where TileLang aborts during optional JIT KV-store setup, set
`LOOPSPEC_DISABLE_JIT_KVCACHE=1` to use SGLang's standard KV-store fallback.

### Compare decoding modes

Use the same launch command with the following decoding flags:

| Mode | Flags | Experiment config key |
| --- | --- | --- |
| Autoregressive baseline | Omit all LoopSpec flags | `baseline` |
| LoopSpec, one proposal (Ouro) | `--loopspec --first 1` | `"1"` |
| LoopSpec, two proposals (Ouro) | `--loopspec --first 1 --second 2` | `"1:2"` |
| LoopSpec, two proposals (Raven) | `--loopspec --first 2 --second 8` | `"2:8"` |

First proposal depth must divide the model's total recurrent depth, and a second proposal depth requires to be a multiple of the first proposal depth.

### Interactive demo

The terminal demo streams generated text and reports decoding speed. In [demo/config.yaml](demo/config.yaml), set `active.model` to a downloaded model, `active.config` to a config key above, and `server.gpu` to your GPU index. Then run:

```bash
bash demo/run.sh
```

Enter prompts interactively and use `/quit` to stop. See [demo/README.md](demo/README.md) for one-shot usage and other options.

## Supported Models

Use the original checkpoints below. Local model directories should use the checkpoint name, for example `models/Ouro-1.4B`.

| Model | Checkpoint |
| --- | --- |
| Ouro-1.4B | `ByteDance/Ouro-1.4B` |
| Ouro-2.6B | `ByteDance/Ouro-2.6B` |
| Ouro-1.4B-Thinking | `ByteDance/Ouro-1.4B-Thinking` |
| Ouro-2.6B-Thinking | `ByteDance/Ouro-2.6B-Thinking` |
| Raven-Llama-3.2 | `smcleish/Recurrent-Llama-3.2-train-recurrence-32` |
| Raven-OLMo-2-0425 | `smcleish/Recurrent-OLMo-2-0425-train-recurrence-32` |
| Raven-TinyLlama-3T | `smcleish/Recurrent-TinyLlama-3T-train-recurrence-32` |

To download all seven models:

```bash
uv run --locked --no-dev python download.py
```

## Citation

If you use LoopSpec in your research, please cite:

```bibtex
@misc{cho2026loopspec,
      title={LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers}, 
      author={SangLyul Cho and Langqing Cui and Sehoon Kim and Dongsu Han and Insu Han},
      year={2026},
      eprint={2609.17184},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.17184}, 
}
```
