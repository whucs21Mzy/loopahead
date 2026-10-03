# Raven：块末级与续接 tail 合图（2026-10-01）

## 结论

实现默认关闭的块末级／后继尾链合图。GPU6 同配置 256-token、两轮 mixed、
每轮两条提示：旧块模式 56.295 → 合图 59.212 tok/s（+5.18%），平均 decode
成本 17.7636 → 16.8884 ms/token（-4.93%）。72 次合图确实提交了后继状态，
但三组总外层周期均为 1219；仅 q1 树普通波前为 73.119 tok/s。

**这是减少块续接发射成本的局部收益，不是块减周期成功，也没有胜过仅树。**
不启用为默认，不替换上一轮按净收益门控的完整流水线启动配置。

## 实现与安全边界

- `LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL=1` 显式启用；默认 0。
- `LOOPSPEC_RAVEN_BLOCK_MERGED_TAIL_MAX=2` 限制合入已有后继行数。
- 只选择 token、绝对 index、完整 context、父子分枝关系匹配的已有 lane，
  且必须已越过普通 q2／其他中间 readout。不能跳过 q2 出生逻辑。
- 将这些 lane 私下追赶到当前块根最后一个 K 步批次的入口，然后将块 suffix
  与 tail 合入同一因果 TARGET_VERIFY 批次，执行剩余 core 和 final post。
  根 final 仍由普通 DECODE 给出；没有重新计算普通根 final。
- 只用已捕获的真实行数图，不补零、不改变投影或 attention 的数学表达式。
  本次 suffix 4 行 + tail 2 行使用现有 width=6 图。
- 块与 tail 分离持有 KV 槽及 cursor；tail 的绝对 prefix 包含块 suffix，
  但只拥有 tail 槽。跨流消费的私有 hidden/injected 明确保活到完成事件。
- 所有 tail 计算仍是投机计算。块完整接受后，按每个父级 **最终** 预测、完整
  前缀和逐角色 KV 校验逐行发布；不依据 q1 top-1 授权孙 lane。部分拒绝时
  尾链仍隔离，由现有回退路径释放。先检查 suffix/tail final logits 有限性。
- fused-root、已排队的独立 continuation、旧 tail-overlap、私有控制器运行时
  保守回落旧路径。本轮未证明这些原型组合的收益。

入口：`RecurrentRequest._try_merge_raven_block_final_tail`；选择／所有权辅助
函数：`sglang_recurrent/loopspec/raven_tail_merge.py`。
计划使用实际 S/K 和 endpoint stages；GPU 只验证了 S32/K1/D16，不能宣称已
在其他循环数模型上证明数值或性能一致。

## 对照配置与结果

模型 `models/huginn-0125`；GPU6；S32/K1，q2 绝对深度 D16；16 节点树、深度6、
branch-local q1 top-4、history span8/history-chain、support1/yield2。
块最多5节点、最小长度5，最多推进2条 tail。dense-state/bulk-KV 两组均开，
旧 tail-overlap、私有 staircase、K 合图、双周期反馈、连续窗口均关。
强制关闭块净收益门控是为了让合图机制实际触发，**不是最优线上配置**。
仅树组沿用相同普通波前／自动机设置，只不启用块。
`ignore_eos`，请求强制生成指定长度；性能组关闭 ledger 和 GPU profiler。

| 256-token，4 请求合计 | 分离块＋tail | 合图 | 仅 q1 树 |
|---|---:|---:|---:|
| decode tok/s | 56.295 | 59.212 | 73.119 |
| 平均 ms/decode-token | 17.7636 | 16.8884 | 13.6764 |
| 外层周期 | 1219 | 1219 | 1219 |
| 普通 core 行 | 33015 | 33015 | 34815 |
| 额外 block/tail core 行 | 1800 | 1800 | 0 |
| block/tail core 图发射 | 792 | 720 | 0 |
| block/tail post 行 | 432 | 432 | 0 |
| 块完整接受次数／接受节点 | 72 / 360 | 72 / 360 | 0 / 0 |
| 尾链发布次数／推进 stage | 72 / 792 | 72 / 792 | 0 / 0 |
| 合图次数／tail 行 | 0 / 0 | 72 / 144 | 0 / 0 |

各组实际生成 4×256 tokens；统一统计 decode 吞吐时每请求排除首个 prefill
产生的 token，因此分子为 1020。候选合图和仅树各 4/4 输出 ID 与旧块模式
一致，5 次 q1 拒绝全部由 q2 接住。没有宣称与 HF 原生模型、任务准确率或
3k 长输出完全等价。所有普通＋额外 core 行均为 34815：没有净减少模型行。

`raven_block_merged_tail_saved_launches=144` 表示相对分离执行的理论剩余
core+post 发射节省（72 core + 72 post）；实际 core 发射指标下降72。
合图的 `q1_block_seconds` 从 3.7075 降到 3.1089 秒，但该主机区间不能当作
纯 GPU kernel 时间或完全未覆盖的关键路径时间。

先行 64-token 单提示机制短测：41.007 → 41.305 tok/s，仅树44.593；均124周期，
2次块完整接受、2次真实尾链发布，core 发射22→20。样本太小，不用于推断
统计显著收益；随后256组每条请求均有相同方向的局部改善。

## 为什么尾链已提交，周期仍不下降？

另用 GPU8 跑相同64-token提示并开启逐块账本，避免污染 GPU6 性能数据。
真实请求有两个完整块。第一个例子：

1. 块根 index42 完成后，块与两条 tail 一起提交，账本记录根后额外提交6个
   token；registered/commit cycle=103。
2. 下一条尚未完成的普通 lane 是 index49，保留 stage25，没有重建为 stage0。
3. stage25→31 每周期正常执行，cycle110才完成；还需7周期。
4. 每次观察 `missing_next_roles=[]`、`ancestor_holds=[]`、`runnable=true`。
   **没有父 final 或角色 KV 缺失挡住它；缺的是该 lane 尚未执行的计算。**

第二块 index54→下一条 index61 同样 stage25，cycle115→122 等7周期。
普通稳态一次提交1token；当前一次多提交6个，却使下一条的间隔从1变7。
额外等待 `7-1=6` 恰好吃掉6token提前量。这解释了本组周期完全相同，
不是接受率不足，也不是 bonus 回退0，也不是忘记发布尾链。

## 下一步约束

不能把“再追赶队头一条”视作解决方案，它可能只把同样的债务挪给孙 lane；
此前整链私有阶梯原型也已付出大量小批次成本而未胜过仅树。
若继续减周期，首先需要证明 **块窗口关闭时的未提交波前整体 stage 前沿
得到提升**，而不只是已有若干行 final 更早。比较下一条及后续多条 lane 的
stage/KV 就绪、最终完成间隔与全请求总 core/launch 成本，必须仍按父 final
授权、不能绕过 q2 或复用错误前缀的 KV。

较低风险路线是在已有普通批次中提前编组块后下一段、共用真实因果角色 KV，
取代其之后必须执行的普通行，而非额外建立私有路径追赶。只有同时证明
减少未覆盖计算／等待和实际 tok/s 提升，才扩大窗口；否则保持成本门控
跳过此类无净周期收益的块。

## 复现与产物

```sh
sh scripts/run_raven_merged_tail_ab.sh 6 results/raven_merged_tail256_gpu6_20261001 2 256 2
```

- GPU6 256：`results/raven_merged_tail256_gpu6_20261001/comparison.json`
- GPU6 64：`results/raven_merged_tail64_gpu6_20261001/comparison.json`
- GPU8 诊断：`results/raven_merged_tail64_ledger_gpu8_20261001/ledger/`
- 真正64-token账本：`q1_block_ledger_15290_1790838090626794025_3abe3702.json`

CPU 回归：215 passed、12 skipped、20 subtests passed。新增真实 cursor 分离
所有权和跨流输入保活的 mocked 测试，另覆盖错误 token/context/stage/q2
边界。`py_compile`、shell 语法检查、`git diff --check` 通过。
GPU6/8 的本轮服务均已退出并释放显存。
