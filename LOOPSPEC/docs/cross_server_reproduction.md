# 跨服务器安装与复测

本说明针对 `whucs21Mzy/echo-loopspec` 中的 **LOOPSPEC 融合服务器**，不是
`ECHO/requirements.txt` 的独立 ECHO 环境。两者 Python、PyTorch 和 CUDA
版本不同，请勿混装。GitHub 不包含模型、虚拟环境、GPU 编译缓存或原始结果。

温度 0 的 n-gram、q1 logits 更新时机和块流水线对照见
[对齐消融说明](aligned_ablations.md)。已有 A800 runner 可以直接导出完整
对照配置，不必复用 guava 的结果目录或固定 GPU 编号。

2026-10-09 的剩余 q1 消融已提供独立的
[固定输入迁移包及分析记录](q1_update_handoff_20261009.md)。该包不需要
旧的结果缓存或源码 runtime 绝对路径，默认只检查，源主机禁止发射任务。

## 1. 获取代码、重新建立环境

在有权限访问私有仓库的新服务器上执行：

```sh
gh repo clone whucs21Mzy/echo-loopspec
cd echo-loopspec/LOOPSPEC

# 仅本次终端的下载/安装不走代理，不修改其他会话或 Codex 的连接。
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_ENDPOINT=https://hf-mirror.com

# 使用新服务器已有的 Python 3.11，避免再次从 GitHub 下载 Python。
# 若当前 python3.11 不在 PATH，请把它替换为本机解释器的绝对路径。
python3.11 --version
uv sync --locked --no-dev --no-managed-python --python python3.11

# 测试工具是额外安装；不要改写推理依赖或 uv.lock。
uv pip install --python .venv/bin/python pytest==9.1.1
.venv/bin/python scripts/check_reproduction_env.py
.venv/bin/python -m pytest -q tests/test_raven_long_repair.py tests/test_reproduction_env.py
```

如无 Python 3.11，可先通过该服务器的 Conda 创建 `python=3.11` 的环境，
再把其解释器路径传给 `uv sync --python`。`uv` 安装见
[官方安装说明](https://docs.astral.sh/uv/getting-started/installation/)，
`--locked` 和本机 Python 选择见
[官方命令说明](https://docs.astral.sh/uv/reference/cli/)。不要复制旧 `.venv`：
它的 Python 链接指向原服务器的 Conda 路径。

当前工作环境的关键版本为 Python 3.11、PyTorch 2.11.0（本机 build
`+cu130`）、SGLang 0.5.14、Transformers 5.8.1、FlashInfer 0.6.12、
Triton 3.6.0、`sglang-kernel` 0.4.4 和 CUTLASS CU13 库 4.5.2。
以仓库 `uv.lock` 安装，不要用一个新版本 SGLang 替换整套锁定依赖。
本机版本检查只检查包元数据，**不表示 GPU kernel 已兼容**。

这套环境属于 CUDA 13 系列：新服务器驱动要兼容 CUDA 13，NVIDIA 的
[兼容表](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
列出 R580 及更新驱动分支。JIT/PTX 可能有额外限制，仍须实际短测。
不要把 CUDA 11.8 的 `CUDA_HOME` 硬套到这套环境；也不要将
`nvidia-smi` 显示的 CUDA 上限当作本机 `nvcc` 版本。
V100 等旧架构不能直接假定支持当前 CUDA 13 栈，需另做兼容适配，
不能把降级后的性能混入同一组对照。

## 2. 模型单独放置

最新 Raven 长输出脚本使用仓库相对目录 `models/huginn-0125`。
可复制完整模型目录（包括 tokenizer、generation config 和模型自定义
Python 文件），或从镜像下载：

```sh
# 新进程下载前，确认未遗留离线开关。
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
export HF_ENDPOINT=https://hf-mirror.com
.venv/bin/hf download tomg-group-umd/huginn-0125 --local-dir models/huginn-0125

# 可选，之后做 Ouro 对照时才需要。
.venv/bin/hf download ByteDance/Ouro-1.4B --local-dir models/Ouro-1.4B
```

模型也可放在其他磁盘，然后用符号链接接入以上目录。先核对链接目标，
不要覆盖现有模型或修改 `config.json` 来迎合某条实验路径。
跨机器精确复现优先复制同一 checkpoint 或按相同 HF revision 下载；
应记录权重、tokenizer、config 和 generation config 的哈希/revision。
不同 checkpoint 不能只因目录名相同就视为同一模型。

独立 ECHO 的编译自动机不参与这里的融合环境安装，不需要为了运行
Raven 融合服务器安装 `ECHO/requirements.txt`。

## 3. 选择新服务器的卡，先做兼容检查

以下命令中的 `0` 指新服务器的物理 GPU 编号，不是原服务器的 3 号卡。
先确认该卡独占空闲，不要停止其他人的进程：

```sh
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda); x=torch.ones((32,32),device="cuda",dtype=torch.bfloat16); print(torch.cuda.get_device_name(0), (x@x)[0,0].item())'
```

这一步只确认基本 CUDA/BF16 可运行，不替代模型和融合图的正确性测试。
长期 benchmark 通过 `--gpu 0` 选择卡，子进程自己设置可见设备；
不需要再给 benchmark 外层设置 `CUDA_VISIBLE_DEVICES`。
当前长输出脚本允许 0–9 中除 6 以外的编号：6 号卡保护源于原服务器
硬件故障，不是模型限制。若新机器需要更大编号或健康的 6 号卡，先调整
显式授权检查；不要绕过忙卡检查。

## 4. 最新固定长度五组对照

```sh
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 先验证提示、配置和模型可读性，不启动 GPU 服务；输出目录必须是新的。
.venv/bin/python scripts/benchmark_raven_long_repair.py \
  --root results/long_gpu0_dry --gpu 0 --length 1024 --rounds 1 --dry-run

# 长篇代码教程、算术习题 + 原短代码题的基线重复探针。
# 后台运行；每组在同一张卡上依次执行，不能把五组同时放到一张卡。
mkdir -p results
nohup .venv/bin/python scripts/benchmark_raven_long_repair.py \
  --root results/long_gpu0_1024_r3 --gpu 0 --length 1024 --rounds 3 \
  > results/long_gpu0_1024_r3.log 2>&1 < /dev/null &
```

固定 Raven `S=32/K=8/q2=16`、8 节点/深度 6/门槛 2、64 行普通图、
BF16、静态内存比例 0.60。五组分别为同 kernel LoopSpec、原融合、
缓存续接、提前修复锚点、提前锚点＋缓存续接。实验开关仍是按组指定，
提前锚点没有改成全局默认。此脚本的基线不是未修改的原生 SGLang。

脚本保存完整输出和 IDs，比较同卡完整输出一致性，排除死亡重复，
并在每组开始前检查空闲状态；中途不要编辑 `sglang_recurrent/` 或
`scripts/`，否则源码冻结检查会拒绝继续。检查运行情况：

```sh
tail -n 10 results/long_gpu0_1024_r3.log
.venv/bin/python -m json.tool results/long_gpu0_1024_r3/summary.json

# complete.json 生成后做独立核验；不要用 python -O。
.venv/bin/python scripts/audit_raven_long_repair.py --root results/long_gpu0_1024_r3
```

主要文件：`model_outputs.txt`（完整文本）、`model_outputs.json`（ID 和逐请求
指标）、`verified_report.json`（同提示吞吐、周期、实际 core 批次及状态
归属检查）、`source.tar.gz`（该次源码），以及各组 `server.log`。
`summary.json` 是阶段性结果，未完成的运行不能当作完整测评。

`ignore_eos=true` 是压力测试，不是正常 EOS 准确率测评；共享 runner 的
`raw_normal_benchmark_eligible=false` 是有意保留的标签，不能改成 true。
只有 `forced_screen_eligible` 为 true 的长篇请求进入吞吐比较；原短题
探针即便没有重复也不计入主表。重复检测是启发式，还需人工看文本。

## 5. 更长输出、显存与公平对照

当前 24GB 卡保留 BF16 和 64 行图时，0.60 内存比例约提供 45,716 个
全局 KV 槽位。Raven 每 token 约需 36 个角色位置；2k 输出加提示的
估计需求约 79k，不能直接照搬。更大显存卡可先试 `--length 2048`
（使用一个新结果目录），但先看服务日志的实际 KV 池容量和图捕获占用。
不要仅提高静态内存比例挤掉图捕获空间，也不要悄悄减少图宽、循环数或
改精度后继续称为同配置对照。当前长输出脚本没有内存比例覆盖参数。

截至 2026-10-04，原服务器一轮、两条 1024-token 长输出的结果为：

| 配置 | tok/s | 合计周期 | 实际 core 批次 |
| --- | ---: | ---: | ---: |
| 同 kernel LoopSpec | 19.16 | 2327 | 18616 |
| 原融合 | 23.76 | 1701 | 13672 |
| 缓存续接 | 23.79 | 1701 | 13672 |
| 提前锚点 | 23.53 | 1703 | 13696 |
| 提前锚点＋缓存续接 | 23.82 | 1687 | 13568 |

五组长篇输出 ID 一致；原短题 EOS 后发生死亡重复，被排除。长篇输出
仍有原模型的算术/代码错误，不能把 ID 一致当作答题正确。新锚点相对
原融合仅约 0.27% 吞吐变化，不支持稳定增益声明。

换卡后应在同卡、同提示、同 EOS 策略重新建立基线，至少多轮并交叉
执行顺序；不要直接把不同 GPU 的绝对 tok/s 相除当作算法加速比。
正式论文还应补独立 HF 正确性参考、未经修改的原生 SGLang 对照、正常
EOS/准确率以及非重复长上下文样本。最新长输出五组脚本只覆盖上述
固定配置压力测试，不能替代这些测评。
