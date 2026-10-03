# Raven：普通因果宽波前接续（2026-10-01）

本轮目标：在本来就必须执行的普通 DECODE 宽批次中推进后续波前，不再只
额外追赶块提交后的第一条 lane。原型默认关闭；短测首次同时减少总周期并
超过仅开 q1 树的对照，尚未完成 3k、全量 benchmark 或多模型 GPU 验证。

## 结构变化

1. 块成功选择 continuation 后，开启普通因果宽波前。将已有 q1 树接受链
   中的 hidden、早期角色 KV 和局部 logits 一起物化为普通 lane；一轮最多
   消费 6 个已有缓存节点。没有执行过的 core 阶段不会被跳过，未知末端
   仍保留 stage-0 的正常出生路径。
2. 完整 context、token、绝对 index、分枝父级及 q1 来源匹配的同 stage
   父子可以进入同一个普通批次，不再强制每个后继落后父级一个外层周期。
   正在块路径中暂停的父级不能被当作同批 KV 生产者；祖先落后时仍等待。
3. 新 GPU 映射内核从稳定的已有前缀出发，将本批祖先新分配的 slot ID
   按绝对位置叠加。它不读取其他 CTA 正在写入的映射，不复制 K/V 数据，
   不引入 shadow 映射或读回；真实 cursor 仍只拥有自身新 slot。
4. 原生 Triton DECODE 在每层先写整批 K/V，再做该层 attention，因此同批
   父子能读取因果前缀。保持普通模型路径及 CUDA Graph，各 lane 仍运行全部
   S 个 core 步骤、q2 和 final。只扩大捕获的 pre/post 精确行数集合。
5. 同一批多个 final 仍按父级最终预测逐个选择、提交；父级拒绝就丢弃错误
   后代。若选中的子 lane 已有本批普通 final，则直接消费它，不重复发射
   TARGET_VERIFY 块路径。同批推测计算不是最终授权。

这不是新的私有阶梯执行器，也不是把多个逻辑周期改记成一个周期。
实际普通 core 图发射次数、普通 final 提交批次和真实 output IDs 都记录。

## 固定实验配置与口径

- GPU6；`models/huginn-0125`；S=32、K=1、q2 绝对深度 16；greedy、seed=0。
- q1 树预算 16、深度 6；branch-local q1 top-4；history span 8；history-chain；
  最小支持 1、yield 门槛 2；块最小/最大长度 5；已有 merged-final-tail 保留。
- 两种 mixed 提示（arithmetic 与 technical）；忽略 EOS，保存输出 ID。
- 三臂：旧合图块续接 `off`、新增普通因果宽波前 `on`、仅树 `tree`。
  仅树的 S/K、q2、树及自动机参数相同。原生 AR 不在本轮对照范围内。
- 为检验真实块续接，两个块模式都设置净省周期门控为 0，强制允许初始
  块发射；不是生产配置最优 admission 的独立比较。
- TPS = 总 decode tokens / 总 decode 时间，不是各请求 TPS 的算术平均。
  每请求首个 prefill token 不进入 decode 分母；256/512 请求实际 decode
  tokens 分别为 255/511。启动、图捕获和 prefill 不计入 decode TPS。
- 性能运行关闭 ledger/profile；账本另在 GPU8 单独运行，没有与性能运行
  重叠。256 是两轮 × 两提示；512 是一轮 × 两提示。

## 实测

| 长度 / 请求数 | 旧块续接 tok/s | 新宽波前 tok/s | 仅树 tok/s | 旧→新总周期 |
|---|---:|---:|---:|---:|
| 256 / 4 | 59.455 | 93.289 | 74.805 | 1219→650（−46.68%） |
| 512 / 2 | 59.099 | 104.976 | 76.211 | 1129→406（−64.04%） |

新路径相对仅树分别 +24.71%、+37.74%；相对旧块续接 +56.91%、+77.63%。
两个有效性能批次合计 6 对候选 output IDs、6 对仅树 output IDs 均与旧块
对照完全一致，且都达到指定长度。不能据此保证所有输入或中间 hidden/KV
逐位一致。

### 计算量与发射量

| 指标 | 256 旧→新 | 512 旧→新 |
|---|---:|---:|
| 普通 core 行 | 33015→35489 | 31740→32973 |
| 额外块/tail core 行 | 1800→396 | 1950→240 |
| 二者总 core 行 | 34815→35885（+3.07%） | 33690→33213（−1.42%） |
| 普通 core 图发射 | 1219→650 | 1129→406 |
| 额外块/tail core 图发射 | 720→156 | 780→92 |
| 二者总 core 图发射 | 1939→806（−58.43%） | 1909→498（−73.91%） |
| 真实额外同批普通提交 token | 0→576 | 0→698 |
| 实际块验证调用 | 72→16 | 78→10 |

上述发射量不包括 q1 树图、pre/post 图。256 普通 core 平均行数
27.08→54.60；post 总行 2503→2635，pre 行 383→499。收益不是“全部
计算不变”：256 有更宽批次及额外推测计算，但显著减少小批次图发射与
父子间隔，且避免许多重复目标验证。不能把读回等待计时全部归为 CPU 开销。

256 q1 树接受 token 都为 870（150→154 次树调用），512 为 947→943；
本轮没有证明树质量提高，证明的是已有 q1 多 token 结果能转化为更宽的
普通验证波前及真正的多 token 最终提交。中间推测分枝数略变，最终 ID
相同不意味着中间决策次数完全相同。

## 独立账本：没有把所有等待挪给下一条

GPU8、单条 256 arithmetic，旧模式 316 周期，新模式 170 周期，ID 一致。
旧模式的 147 个普通 final 提交批次全部只有 1 个 token。新模式有 30 个
实际多 token 普通 final 批次，额外提交 144 个 token：

| 周期 | 新路径实际普通 final 提交的 index |
|---:|---|
| 134 | 73…77（5 个） |
| 135 | 78…83（6 个） |
| 136 | 84…89（6 个） |
| 137 | 90…95（6 个） |
| 138 | 96…101（6 个） |
| 167 | 239…242（4 个） |
| 168 | 243…248（6 个） |
| 169 | 249…254（6 个） |
| 170 | 255 |

链式后继在后半段持续同批到达 final，不是只有第一条完成后其余又逐条等。
但初始冷启动的债务仍存在：root42→successor49 仍等 7 周期，下一根54
仍等 12；root66→下一根78 缩短为 8，末尾 root232→successor239 等 5、
下一根243 等 6。不能宣称每个块的回填等待都已消除。

账本分别为：

- `results/raven_ordinary_causal_ledger256_retry_gpu8_20261001/ledger/off/q1_block_ledger_50402_1790841986983916062_c3de8dec.json`
- `results/raven_ordinary_causal_ledger256_retry_gpu8_20261001/ledger/on/q1_block_ledger_57185_1790842062662471984_7b1d4900.json`

`ordinary_final_batches` 只记录实际普通提交，不把块的合成提交伪装为普通
final。`raven_ordinary_causal_extra_finals` 是本批可用的多余 final 行，
`raven_ordinary_causal_batched_commits` 才是最终真实提交的多余 token。

## 开关与复现

默认关闭：`LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=0`。
开启时目前只允许 greedy Raven parallel-q1-tree 路径，不与私有阶梯、
K 合图、双周期反馈、q2 树或数值诊断混用。

```sh
LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=1
LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START=block
LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS=6
```

`START=block` 要在真实块完成 continuation 选择后才激活；若成本门控
拒绝全部块，就不会激活。因此单独打开 WIDE 并不保证生产配置获得本轮
收益。`START=always` 有显式探索入口，但本轮没有 GPU 性能验证；下一轮
可用于隔离“块启动”与“普通宽波前”的贡献，不应当作已有实验结论。

在 LOOPSPEC 目录下，使用新的输出目录，避免覆盖已有记录：

```sh
sh scripts/run_raven_ordinary_causal_ab.sh 6 results/raven_causal_256_new 2 256 2
sh scripts/run_raven_ordinary_causal_ab.sh 6 results/raven_causal_512_new 1 512 2
env LOOPSPEC_RAVEN_ORDINARY_CAUSAL_LEDGER_ROOT=results/raven_causal_diag/ledger \
  sh scripts/run_raven_ordinary_causal_ab.sh 8 results/raven_causal_diag 1 256 1
```

脚本按 GPU 编号选独立端口，清除下载/请求代理，依次执行三臂、汇总 ID
对齐和指标，并清理自己的服务进程。有效性能原始汇总：

- `results/raven_ordinary_causal256_r2_gpu6_20261001/comparison.json`
- `results/raven_ordinary_causal512_retry_gpu6_20261001/comparison.json`

排除失败记录：首次256出现块暂停祖先被误当作同批生产者，修正调度后
重跑；首次512/ledger256存在旧脚本固定端口碰撞，相关目录的数据全部
弃用，改成每卡独立端口后先完成性能测试再运行诊断。没有删除这些日志。

## 回归、安全与剩余工作

- CPU 全套：224 passed、13 skipped、20 subtests passed。
- 独立 GPU8 映射测试：1 passed；逆序父子输入、兄弟分枝隔离、跨256前缀
  及20次重复执行通过。显式 GPU 测试默认跳过，不在沙盒检查 GPU。
- CPU 模拟覆盖 S/K=(8/1、12/2、18/3) 的有序提交和父final拒绝后剪枝；
  实际模型 GPU 仅测 S=32/K=1，不能宣称任意循环数/步长已实测通过。
- pre/post 捕获更多精确 batch 行数，内部请求映射容量同步扩展；启动
  耗时/显存成本增加，不包含在上述 TPS。数学依赖不变，但改变 batch
  宽度可能改变浮点数值及潜在状态随机数消费，尚未做逐层一致性证明。
- q2 替代分枝仍走正常逻辑；缓存爆发出生受 live-row 上限限制，容量紧张
  时保留预测、跳过推测出生，最终拒绝仍走原回退。
- 下一步先测试 `START=always` 与真实成本门控，确认是否可不靠冷启动
  目标块获得相同宽波前；再做 3k、更多提示及拒绝率较高的数据，最后再
  缩小 pre/post 捕获集合、调出生预算及减少物化成本。不要立刻重启昂贵
  私有目标阶梯或扩大连续块窗口。

后续启动时机消融已完成：GPU6同配置四臂、每臂12请求，直接启动且关闭
目标块在256/512获得109.894/119.525tok/s（仅树73.251/76.379），目标块
调用/core/快照/tail计数均0；36对候选输出ID一致。无需目标块启动高效
普通波前。详见 `raven_causal_start_ablation_20261001.md`，不要将新旧批次
的绝对速度混为同一组对照。
