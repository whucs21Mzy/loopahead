# 普通波前与 q1 树共享 core 模型批次

## 范围与机制

本轮先合并**同一周期已就绪的主 q1 树**与普通波前；不是把晚到的 bonus 强行标记为 q1 完成，也不是独立 TARGET_VERIFY 块提交。这样隔离合批成本，不额外引入已知的一个 K 步阶段落后。

原路径在两个流上分别执行普通 core 和树 core。新路径保留树自己的 pre、post、路径选择和角色 KV 所有权，每个 core 迭代则：

1. 收集普通行的 hidden/injected 与该行实际 stage 的 KV 映射；树行使用已执行 pre 的私有状态。
2. 普通行继续使用原有因果 DECODE 前缀；树行的 DECODE 列表是完整角色前缀加该节点的祖先和自身，绝不含兄弟或其它普通行。
3. 拼成一个行批次，执行一次共享权重的 adapter / recurrent blocks。不是把两个 forward 包装成一次 graph replay。
4. 普通输出写回原状态 bank；树输出留在任务私有状态。实际完成 K 次后才执行 q1 post，随后仍由原来的 q2/final 验证及有序提交授权输出。

`LOOPSPEC_RAVEN_JOINT_Q1_CORE=off|split|joined`，默认 off。split 与 joined 使用相同 staging、KV 和调度时间，split 在图内分别执行两次模型，joined 执行一次。所有实验臂捕获相同的两种图，避免图池差异。`LOOPSPEC_RAVEN_JOINT_Q1_CAPTURE=1` 提供只捕获、不执行的对照。

普通宽度默认最多 16（`LOOPSPEC_RAVEN_JOINT_Q1_MAX_NORMAL`），只使用确切已捕获形状，合计行数不超过 64。未覆盖形状仍走原双流路径，不填充普通行。循环数及 K 从 schedule 获取，不写死 32/8；当前模型适配范围为 Raven TP1、page1、非滑窗、每节点 DECODE attention。独立目标块、额外补算/私有阶梯不在本原型支持范围。

独立 bonus 尚未转换成共享 core 任务，本轮默认关闭。不能将主树合批通过说成跨周期 bonus 领先问题已经解决。

## 可选投影分块消融

`LOOPSPEC_RAVEN_SMALL_GEMM_TILE=adaptive32` 仅将 17..32 行 BF16 小批次的 M tile 从 16 改为 32；其它行数保持原样。K/N tile 和累积顺序不改，没有填充输入 token，也不跳过模型步骤。默认仍是 16。

在 GPU7 的真实 Huginn 投影尺寸微测中，20 组的输出均与 tile16 以及对应 singleton 行逐位相同。20 行时 adapter 约 0.249→0.158 ms、QKV 0.291→0.238 ms、down 0.367→0.254 ms；gate/up 基本不变。小于等于 16 行改成 32 反而较慢，因此不全局强制 tile32。该结果不是模型 TPS。

原始微测：`results/joint_core_gemm_gpu7_20261002_v1.json`。

## 正确性与测评协议

- CPU 最终全量回归：771 passed、51 skipped、32 subtests；包含 K=1/2/4/8/16 生命周期、提前读回拒绝、状态/映射别名及实验配置测试。
- GPU8 树 KV 索引测试 9 项通过，覆盖普通行数 1/3/8、前缀 0/3/67、分叉及 padding。
- `JOINT_Q1_CHECK=1` 对首棵树的每个 core 步骤，从同一输入/角色 KV/物理 append slot 运行 split 与 joined，比较 hidden 和所有 recurrent 层写入的 K/V。恢复 ring、映射和输入后重放，最终只留下一个真实迭代。诊断同步不用于计时臂。
- 初始 GPU8 鸭蛋题，上限 96、正常 EOS 88 token，输出 ID 与 fresh LoopSpec 完全一致。实际合并 8 次树、64 个 core 步骤；首树 8 个步骤 hidden/KV 最大误差均为 0。诊断吞吐不作为加速结果。
- 初次 benchmark v1 因报告读取了错误的 name 字段，在 baseline 后停止；已修复并保留失败目录。v2 正确性短测成功。

短测：`results/joint_core_check_gpu8_20261002_v2`。

正式筛选使用相同官方聊天模板、正常 EOS、确定性 greedy、S32/K8、树16/depth14/gate2、相同来源/预算/门控，提示 ID 2/3/6，上限 384。每卡新建 LoopSpec 参考；所有完整输出、EOS 与请求指标保存，源码冻结摘要逐臂校验。

- GPU8 正序：LoopSpec、只树、split、joined、joined+tile32。
- GPU7 反序：LoopSpec、tile32 正确性诊断、joined+tile32、joined、只树。

`joint_core_batches` 计合批图的 core 迭代次数；`joint_core_model_batches_saved` 仅在 joined 计入，split 即使 replay 次数减少也记 0。两者都不是省掉的 recurrent token 行数。

正式筛选目录：

- `results/joint_core_screen_gpu8_20261002_v1`
- `results/joint_core_screen_gpu7_20261002_v1`

本轮为三提示机制筛选，不是全量 benchmark，也不等于独立 HF 数值验证。需以完成后的同卡汇总报告判断速度，不能用投影微测代替端到端证据。

## 第一阶段结果

GPU8 五臂完成，均自然 EOS（88/176/343 token），融合组全部与 fresh LoopSpec 完整 ID 一致：

| 配置 | tok/s | 周期 | 合入普通 core 的树调用 | 真正少执行的 core 模型批次 |
|---|---:|---:|---:|---:|
| LoopSpec | 19.156 | 706 | 0 | 0 |
| 仅树，匹配捕获对照 | 19.500 | 630 | 0 | 0 |
| 同时序、仍分两次 forward | 19.211 | 630 | 54 | 0 |
| 共享 core，tile16 | 19.993 | 630 | 54 | 432 |
| 共享 core，adaptive32 | 20.292 | 630 | 54 | 432 |

各融合臂均为55次主树、850目标图行、22392普通 recurrent 行，普通 core replay 5032次；其中54棵树的6672 recurrent 图行与1680普通行共同执行，不再独立调用模型。这不是删掉计算行，而是将同一批行摊到更少的模型调用。按本配置每树 K=8，模型 core 批次从 `5032+55*8=5472` 降到 `5032+8=5040`；剩余1棵无合适普通行的树继续原路径。

合批相对同时间序的 split 对照快约4.1%；加分块调整相对 LoopSpec 快约5.9%、相对仅树快约4.1%。**这是正收益，但尚未达到大幅或倍数级加速。** 同卡单轮不足以证明小幅增益的统计显著性。

GPU7 反序的 adaptive32 诊断：三题全部 ID 一致，三棵首树共24个 core 步骤，hidden/KV 最大误差均为0；其吞吐含诊断同步，不并入性能均值。正式 adaptive32 为20.543 tok/s，对照LoopSpec19.101，约+7.6%；tile16为20.438 tok/s，仅树为19.366 tok/s。融合组周期均630。

默认仍关闭新模式；没有因微测或三提示筛选就修改全局默认。

## 第二阶段：重新筛选共享 core 的树预算

单独 core 合批的增益有限，但它改变了小树的增量验证成本。因此在不改 S/K、warmup32、gate2、q1 更新来源、EOS 的情况下，复测 8 节点/depth6、4 节点/depth4。另一组显式标记 `_coverage`，组合已有 q1 priority、suffix1/support1 和 logit-only 最小提案链3；此组不是隔离这三项各自贡献的消融。

脚本 `scripts/benchmark_joint_core_budget.py`。两个运行目录为 `results/joint_core_budget_gpu7_20261002_v1`、`results/joint_core_budget_gpu8_20261002_v1`。基线也启用相同 adaptive32 策略，不用算子后端差异制造加速比。各组完整输出和校验仍保留。

完整筛选结果如下，各卡均为三题，全部自然 EOS、融合输出 ID 与各自 LoopSpec 一致：

| GPU | 配置 | tok/s | 周期 | 相对同卡 LoopSpec |
|---|---|---:|---:|---:|
| 7 | LoopSpec | 19.179 | 706 | 1.000× |
| 7 | 16节点/depth14 合批 | 20.312 | 630 | 1.059× |
| 7 | 8节点/depth6 合批 | 20.151 | 632 | 1.051× |
| 7 | 8节点/depth6 合批 + coverage | 21.876 | 573 | 1.141× |
| 8 | LoopSpec | 19.016 | 706 | 1.000× |
| 8 | 16节点/depth14 合批 | 20.518 | 630 | 1.079× |
| 8 | 4节点/depth4 合批 | 20.619 | 641 | 1.084× |
| 8 | 4节点/depth4 合批 + coverage | 21.465 | 601 | 1.129× |

小树配合更宽松的候选覆盖使周期进一步下降，但此时包含树预算和候选策略的改变，不能把全部增益归因于 core 合批。为此第三阶段固定 8节点/depth6/coverage，单独对照 core 合批开关。

## 第三阶段：扩大提示范围，固定候选的合批消融

`scripts/benchmark_joint_core_confirm.py` 在 GPU7/8 上分别执行 fresh LoopSpec、相同策略的 `tree_8d6_coverage` 与 `joint_8d6_coverage`。GPU8 反向执行融合两臂，GPU7 正向。提示 ID 0..7、每臂每卡两轮、上限384、官方聊天及正常EOS；五条提示未参与上述三提示参数筛选。每臂均保留完整输出及逐请求指标，按 `(round, prompt_id)` 核对所有输出 ID。

目录：`results/joint_core_confirm_gpu7_20261002_v1` 和 `results/joint_core_confirm_gpu8_20261002_v1`。该测试为扩大样本的吞吐/机制核对，不是全量任务准确率评测或独立 HF 对照。

两卡全部完成、源码摘要一致。共 96 次请求（8 个不同提示 × 2 轮 × 3 臂 × 2 卡），所有请求正常 EOS，无截断；输出长度19..371。64 次融合请求完整输出 ID 均等于各自 fresh LoopSpec。以下 TPS 按 `sum(decode_tokens)/sum(decode_seconds)` 汇总，不是逐请求 TPS 的算术平均，排除首个 prefill token；周期为每卡16次请求的总数。

| 配置 | GPU7 tok/s | GPU8 tok/s | 两卡合并 tok/s | 每卡周期 |
|---|---:|---:|---:|---:|
| LoopSpec | 18.664 | 18.517 | 18.590 | 3680 |
| 同策略8节点，关闭合批 | 17.474 | 17.386 | 17.430 | 3112 |
| 同策略8节点，开启合批 | 21.000 | 20.827 | 20.913 | 3112 |

新配置相对 LoopSpec **+12.49%（1.125×）**，相对同策略关闭合批 **+19.98%**；周期相对 LoopSpec **−15.43%**。两卡同卡加速比分别1.1251×/1.1248×，执行顺序反转后仍为正收益；这不是大样本统计显著性声明。

| 提示子集（两卡合并） | LoopSpec tok/s | 不合批 tok/s | 合批 tok/s | 相对 LoopSpec |
|---|---:|---:|---:|---:|
| arithmetic，6题 | 18.912 | 18.380 | 22.101 | +16.86% |
| mixed，2题 | 18.149 | 16.231 | 19.421 | +7.01% |
| 未参与三提示筛选的5题 | 18.284 | 16.942 | 20.126 | +10.07% |

逐题说明：19-token乘法题在warmup32前结束，周期25不变、合批版约−1.9%；不能宣称所有问题都加速。购屋题从206降到150周期，汇总19.015→24.476 tok/s（+28.7%）；mixed的两题分别约+12.3%和+1.9%。所有比较都是同输出、正常EOS，不靠重复数字或强制3k维持吞吐。

### 合批的独立贡献

每卡两个融合臂都有948次主树、7514个树图行、112016个普通 recurrent 行，普通 core replay24800次；生命周期与提案完全相同。开启后936棵树（98.7%）进入普通批次，7488个 core 模型调用消失，其59456个树 recurrent 行与31600个普通行合并计算：

- 未合批实际 core 模型批次：`24800 + 948*8 = 32384`。
- 合批后：`24800 + (948-936)*8 = 24896`。
- **减少23.12%的实际模型调用**，不是仅把 replay 包在一起。没有减少每个保留行实际执行的 recurrent 迭代数。
- 独立块 `q1_block_calls=0`、独立目标core调用0；本轮加速来自树缓存与普通因果宽波前的批量最终提交，不是重新启用旧的昂贵目标块路径。

两卡 decode 时间除以周期数：LoopSpec44.88 ms/周期；未合批56.60；合批47.17。这里是包含调度/读回的平均decode周期成本，不是独占GPU kernel时间。开关合批周期一样，而单位周期成本下降16.65%，因而可以把“减少周期却降速”转成端到端正收益。

树任务的 GPU event 跨度在新路径中包含共享普通计算，不能当作独占树开销，更不能与普通时间相加推断重叠。

### 仍然限制倍数级加速的因素

每卡3070个已提交decode位置，1336被树覆盖（43.5%）；其中1178的q1预测与final匹配（覆盖位置的88.2%，所有位置的38.4%）。真实非根覆盖/额外批量提交568个，与周期减少量568一致。提高局部q1接受率并不等于所有位置都已连续覆盖。

在当前周期数不再下降的前提下，即便把单位周期成本完全压到LoopSpec水平，加速比也只有 `3680/3112=1.183×`。要达到1.5×或2×，必须继续增加可最终兑现的连续非根覆盖，不能只依赖 core 合批。后续优先把依赖已就绪的尾部bonus也变成共享core任务，维持阶段对齐和完整context/KV所有权，再测是否真正增加批量提交；不能恢复独立串行bonus追赶来换局部链长。

## 复测与启用边界

完整配置保存在上述目录的 `manifest.json`、各臂 `run_config.json` 和 `source.tar.gz`。选中配置为Raven S32/K8、8节点/depth6、spine reserve2、gate2、warmup32、q1更新、可靠根/q2祖先门控、ordinary causal wide/full births，以及上述coverage组合；独立bonus和TARGET_VERIFY块均关闭。

新功能仍为显式开关 `LOOPSPEC_RAVEN_JOINT_Q1_CORE=joined`，非Raven或不支持的实验组合不会静默启用。CPU测试覆盖不同K，不表示已经完成其它S/K、Ouro或多卡TP的GPU验证。

扩大吞吐测完后，对当前8节点配置另做一次诊断：`results/joint_core_confirm_check_gpu7_20261002_v1`，fresh LoopSpec对照、鸭蛋题、cap96/正常EOS88token。24次树合批、192个共享core步骤；首树8个逐步比较的hidden/KV最大差异均0，最终输出ID一致。该臂 `timing_eligible=false`，未并入任何性能统计。两卡扩大实验的相同源码摘要为 `c65bd8b10f9169089c96823dfac07c29765ecf8addac67edc064dadb6e1bd597`。

全部测评进程已结束，GPU7/8显存均回落至18 MiB；没有使用GPU6。

例：在空闲7卡使用一个新的输出目录，保留同策略合批开关消融及fresh LoopSpec参考：

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    .venv/bin/python scripts/benchmark_joint_core_confirm.py \
    --root results/joint_core_confirm_gpu7_repeat \
    --gpu 7 --arms tree_8d6_coverage,joint_8d6_coverage \
    --cap 384 --ids 0,1,2,3,4,5,6,7 --rounds 2 --require-idle-before-arm
```
