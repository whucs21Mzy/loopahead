# ECHO

**Early-layer Collaborative Hierarchical Orchestration with Bonus Logits in Speculative Decoding**

Code for our **EMNLP 2026** paper · [arXiv:2609.17241](https://arxiv.org/abs/2609.17241)

This codebase is based on [RACER](https://github.com/hkr04/RACER). Experiments use official [LayerSkip](https://github.com/facebookresearch/LayerSkip) weights.

## Acknowledgements

- [RACER](https://github.com/hkr04/RACER)
- [LayerSkip](https://github.com/facebookresearch/LayerSkip)

## Method

<p align="center">
  <img src="assets/method.png" alt="ECHO overview" width="92%"/>
</p>

Draft-model-free speculative decoding is cheap to deploy, but it hits two walls. **Verification** still runs the full target stack on every draft, so cost barely falls when drafts are wrong (the *verification wall*). **Drafts** themselves are often stale: if bonus logits come only from the last layer, they refresh only after a full forward pass, and acceptance decays quickly with depth.

ECHO’s claim is that **LayerSkip-style early-exit SFT** changes this asymmetry. After that one-shot fine-tune, shallow layers can already score candidates well enough to **take over most of the verification load**, so the deep stack is invoked much less often. The same early layers also emit **early bonus logits**—distributions that already contain substantial *future* context, not just the next token. Feeding those logits into the retrieval automaton updates drafts at high frequency and with higher quality, instead of waiting for a last-layer refresh.

Remaining layers stay the authority: they confirm what early layers accepted and supply a final bonus to re-anchor the next cycle. No extra draft model or deployment heads are added; the speedup (about \(2.4\times\)–\(2.9\times\) in the paper) comes from using LayerSkip’s early-exit capacity for verification sharing and for richer, faster automaton updates.

See the [paper](https://arxiv.org/pdf/2609.17241) for details.

## Quick Start

### 1. Download LayerSkip weights

Checkpoints are in the Hugging Face collection [facebook/layerskip](https://huggingface.co/collections/facebook/layerskip) (gated, FAIR non-commercial license). Request access, then log in:

```bash
huggingface-cli login
```

| Family | Models |
| --- | --- |
| Llama 2 | [`7B`](https://huggingface.co/facebook/layerskip-llama2-7B) · [`13B`](https://huggingface.co/facebook/layerskip-llama2-13B) · [`70B`](https://huggingface.co/facebook/layerskip-llama2-70B) |
| Llama 3 | [`8B`](https://huggingface.co/facebook/layerskip-llama3-8B) |
| Llama 3.2 | [`1B`](https://huggingface.co/facebook/layerskip-llama3.2-1B) |
| CodeLlama | [`7B`](https://huggingface.co/facebook/layerskip-codellama-7B) · [`34B`](https://huggingface.co/facebook/layerskip-codellama-34B) |

Example ([facebook/layerskip-llama3-8B](https://huggingface.co/facebook/layerskip-llama3-8B)):

```bash
huggingface-cli download facebook/layerskip-llama3-8B \
  --local-dir ./checkpoints/layerskip-llama3-8B
```

Point `--model-path` at the local directory. Official LayerSkip checkpoints are continued pretrain on **base** models, not Instruct.

### 2. Environment

Python 3.10, CUDA 11.8 (`torch==2.7.1+cu118`). System `g++` is required to build the automaton.

```bash
conda create -n echo python=3.10 -y
conda activate echo
pip install -r requirements.txt
# fschat 0.2.31 still declares pydantic<2; overlay to match the working stack
pip install pydantic==2.12.5 pydantic_core==2.41.5 fastapi==0.120.3 uvicorn==0.38.0
pip install -e ./echo/automaton
```

Rebuild the automaton if you change Python version.

### 3. Run

From the repo root. Default decode is greedy (`temperature=0`); stop is eos only. `--bench-name`: `spec_bench` | `human_eval` | `gsm8k` | `mgsm`.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluation/inference_echo.py \
  --model-path ./checkpoints/layerskip-llama3-8B \
  --model-id layerskip-llama3-8B \
  --bench-name spec_bench \
  --intermediate-layer 10 \
  --verification-threshold 3 \
  --max-nodes 30000 \
  --no-bottleneck-log
```

Swap `--bench-name` for `human_eval` or `gsm8k`. Answers go to `data/<bench>/model_answer/<model-id>-echo-L{L}-T{T}_<timestamp>.jsonl`.

Vanilla AR (same prompts, no speculation):

```bash
CUDA_VISIBLE_DEVICES=0 python evaluation/inference_vanilla.py \
  --model-path ./checkpoints/layerskip-llama3-8B \
  --model-id layerskip-llama3-8B \
  --bench-name spec_bench
```

Speed vs. vanilla:

```bash
python evaluation/speed.py data/spec_bench/model_answer/<echo>.jsonl \
  --base-path data/spec_bench/model_answer/<vanilla>.jsonl
```

## Experimental: standalone ECHO for Looped Transformers

`echo/model/looped_ouro.py` and `echo/inference/looped_echo.py` provide a
separate Ouro backend. This path does **not** use LoopSpec's lanes or
speculative pipeline. It preserves ECHO's Aho--Corasick multi-path draft tree,
tree attention, frequent shallow-logit updates, and final-model correction,
but moves the split boundary from a physical decoder layer to a recurrent
Universal Transformer (UT) step:

```text
token embeddings
  -> shared 24-layer stack, UT steps [0, K)       # tree verification
  -> compact the accepted root-to-leaf KV path
  -> shared 24-layer stack, UT steps [K, S)       # linear target verification
```

Ouro-1.4B has `S=4`. With `--shallow-steps 2`, its 96 logical cache slots are
split into 48 shallow and 48 deep slots even though only 24 physical layer
weights exist. Rejected tentative suffixes are rolled back in all logical
slots; a target correction is then run through all four UT steps.

Use an environment with CUDA PyTorch already installed. Keep it separate from
LoopSpec because Ouro's bundled model code requires `transformers<4.56`:

```bash
python -m venv .venv-looped
source .venv-looped/bin/activate
pip install -r requirements-looped.txt
pip install -e ./echo/automaton
```

If the environment already exists, run tests with its interpreter explicitly;
`../LOOPSPEC/.venv` uses a newer Transformers version and raises
`KeyError: 'default'` while initializing Ouro's RoPE:

```bash
HF_HOME="../.hf-cache" PYTHONPATH="$PWD" \
  .venv-looped/bin/python -m unittest discover -s tests -q
```

Single-prompt smoke test:

```bash
CUDA_VISIBLE_DEVICES=3 HF_HOME="$PWD/.hf-cache" \
python evaluation/inference_echo_looped.py \
  --model-path ../LOOPSPEC/models/Ouro-1.4B \
  --shallow-steps 2 --verification-threshold 5 \
  --max-num-draft 64 --max-breadth 8 --ngram 4 \
  --prompt 'Solve: 17 * 23 ='
```

To put shallow draft recurrence on physical GPU 5 and remaining target
recurrence on physical GPU 6, expose both cards and use their process-local
indices. The model weights are replicated because Ouro reuses the same 24
physical layers at every UT step; shallow and deep KV caches stay on their
owning cards and only accepted hidden states are transferred:

```bash
CUDA_VISIBLE_DEVICES=5,6 HF_HOME="$PWD/.hf-cache" \
python evaluation/inference_echo_looped.py \
  --model-path ../LOOPSPEC/models/Ouro-1.4B \
  --draft-device cuda:0 --target-device cuda:1 \
  --shallow-steps 2 --verification-threshold 5 \
  --max-num-draft 64 --max-breadth 8 --ngram 4 \
  --prompt 'Solve: 17 * 23 ='
```

This mode reports synchronized `draft_seconds`, `transfer_seconds`, and
`target_seconds` separately. These profiling synchronizations are deliberate;
use them for stage attribution rather than peak asynchronous throughput.

GSM8K-compatible JSONL generation (use `--question-end 20` for a short run):

```bash
CUDA_VISIBLE_DEVICES=3 HF_HOME="$PWD/.hf-cache" \
python evaluation/inference_echo_looped.py \
  --model-path ../LOOPSPEC/models/Ouro-1.4B \
  --bench-name gsm8k --model-id ouro-1.4b \
  --shallow-steps 2 --verification-threshold 5 \
  --max-new-tokens 512
```

For GSM8K/MGSM the runner stops before the next `\n\nQ:` by default, matching
the benchmark's completion boundary. Repeat `--stop STRING` to override the
default with one or more explicit stop strings.

Current scope is greedy decoding, batch size 1, Ouro checkpoints with full
attention, and correctness-first dynamic cache compaction. It is suitable for
algorithm/acceptance experiments; preallocated cache kernels and CUDA graphs
are still needed before treating its throughput as a final systems result.

## Citation

```bibtex
@article{ma2026echo,
  title={ECHO: Early-layer Collaborative Hierarchical Orchestration with Bonus Logits in Speculative Decoding},
  author={Ma, Ziyang and Zhang, Zihong and Li, Zuchao and Zhang, Lefei and Qi, Baoyuan and Li, Siqi and Yu, Simin},
  journal={arXiv preprint arXiv:2609.17241},
  year={2026}
}
```
