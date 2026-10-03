# 固定预算的关键后继覆盖与缓存成本

承接 `q1_sibling_reuse_20261002.md`。本轮不增加模型循环数、树图节点上限、
私有目标执行路径或 CPU 诊断同步；新策略默认关闭。模型为修正架构后的
Huginn-0125，S32/K8，官方聊天模板、正常 EOS、输出上限384。

## 实现

`LOOPSPEC_Q1_TREE_RESERVE_POLICY`：

- `breadth`：原先的广度优先分配。
- `spread`：保留相同 q1 主干，在主干多个位置先放第一个备选，再放更低
  排名的备选；只使用当前已可见的上下文 logits/历史，不读取未来 final。
- `continuation`：保留相同主干，选出备选根后，优先给它补上已知的首选
  续写候选。续写仍是草稿，必须经实际 q1 图验证后才能进 sibling cache。

三者最大8节点、深度6、reserve2、门槛2相同，实际节点/行数另行报告。
若主干不足6节点，空余预算也按各自策略分配；没有通过减少主干保留预算
来增加备选。输出树保留完整祖先闭包，适用于可配置预算/深度。

`LOOPSPEC_RAVEN_Q1_SIBLING_STORE_ONLY=1`：保留全部缓存生产、读回、查找
和生命周期管理，但不把缓存安装到新 lane；用无缓存对照隔离这部分成本。
该组没有安装开销，不能单独用它估算完整复用开销。

`LOOPSPEC_RAVEN_Q1_SIBLING_PROFILE=1`：测量选中路径/all-row top-k与argmax
读回、缓存快照、查找、安装、释放。CUDA events 只在请求统计时解析，
不在每次安装处等待。诊断臂排除吞吐排名；CUDA span 包含主机发射间隙和
同卡竞争，不等于纯 kernel 时间，CPU/GPU 统计重叠，不能相加冒充关键路径。
selection/readback 包含缓存替换后的整段选择读回，不能全部归因于新增缓存。

缓存所有权逻辑保留：完整 context/index/token/祖先一致、所有角色 KV 游标
先校验后转移、已在途 lane 不覆盖，只有父级 final 授权提交。新增 receipt
记录安装后真正进入有序提交的 lane（`final_used`），并单独统计未消费或
剪枝的安装；命中缓存不再等同最终有用。

## 测试与口径

CPU：1214 passed、222 skipped、32 subtests passed。CUDA skip 不计作通过。
覆盖多组预算/深度的祖先闭包与节点上限、原主干保留、只存不安装、
完整前缀/KV转移条件、不同 S/K 的流水线输出不变、最终使用/剪枝账本。

模型组均有同卡 fresh LoopSpec 与同样 K+RMS 优化的 LoopSpec 控制。
每组保留输入 ID、输出 ID、停止原因、原始指标和源码归档；跨卡不直接比速。
初始化沿用诊断性 position-indexed seed0，并非官方 HF 全局 RNG 采样策略，
因此输出 ID 一致不是独立 HF 准确率证明。

源码 digest：`ebf83e194f7bd36db2125045506b9b53aa60ef6ce7ce795112fc9d086c6ebf2f`。

- `results/sibling_coverage_screen_gpu7_20261003_v1`：三题、七臂，不带计时诊断。
- `results/sibling_coverage_diagnostic_gpu8_20261003_v1`：三题，缓存成本及转移诊断。

## 三题同卡计时结果（GPU7，已完成）

鸭蛋、购屋、保序去重，输出88/176/343 token，均自然EOS。每臂604 decode
token（每个请求首 token 属于 prefill），输入和完整输出 ID 全部一致。

| 配置 | tok/s | 周期 | 实际 core 批次 | 总 core 行迭代 | 缓存保存/复用/最终使用 |
|---|---:|---:|---:|---:|---:|
| LoopSpec |19.1597|706|5648|23008|—|
| LoopSpec K+RMS |19.6242|706|5648|23008|—|
| 无 sibling 缓存融合 |23.3232|568|4544|33264|—|
| 只存不复用 |23.2897|568|4544|33264|686/0/0|
| 原 breadth + suffix 复用 |23.4013|564|4512|33160|676/12/7|
| spread |23.1988|570|4560|33336|570/13/7|
| continuation |23.0775|571|4568|33544|546/13/6|

总 core 批次计算：`ordinary_core_model_batches + K*q1_tree_calls -
joint_core_model_batches_saved`。总行迭代：`recurrent_rows +
K*q1_tree_target_rows`。这些臂无额外 target block/private/bonus 路径。
不能把 graph replay 次数当作真实 core 模型批次，也不能漏算独立树。

两种重排相对原 breadth 分别降速约0.87%、1.38%，没有优化成功。
每轮基准只测一次，不对小差异作统计显著性声明。

### 为什么命中多一点，却反而慢了

- 主树非根 token 最终覆盖135→129/129；额外成组提交138→132/132。
- 无提交周期98→98/99，故 `604 - extra + no_commit` 精确得到
  564→570/571。不是把等待藏进另一条 lane 的计数错觉。
- 缓存命中12→13/13，但最终使用7→7/6，未消费/剪枝5→6/7。
- 虽然保护了相同的**检索预测主干**，它不是已知的真实 q1 贪心路径；
  将浅层备选预算挪给更深分枝，仍可能降低实际 q1 路径覆盖。
- 改后保存的节点更少，缓存成本应更低，但实际 core 批次仍更多。
  这说明不能靠减少缓存安装来解释或弥补这次主路径覆盖损失。

三组共同的已提交 q1/final 一致率为537/604=88.91%。它说明真实 q1 预测
可靠，但不等于自动机提前检索的深主干、或 off-path 子树也有同样可靠性。

## 缓存成本（GPU8 独立 profile 臂，三题）

该臂188次树调用，保存676个候选，复用12个、最终使用7个。
下表 GPU 为 CUDA event span，不是隔离的 kernel 时长；CPU 为主机调用区间。
profile 本身的 event 开销也在区间内，不能混入正式吞吐排名。

| 操作 | 次数 | CPU 累计 ms | GPU span 累计 ms | 平均 CPU ms/次 |
|---|---:|---:|---:|---:|
| 全行 top-k/argmax 及读回 |188|58.958|23.960|0.314|
| 快照全流程（含元数据整理） |188|48.758|—|0.259|
| 其中：索引/hidden/injected gather |186|32.892|25.484|0.177|
| 查找 |91|5.691|—|0.063|
| 缓存安装 |12|6.567|6.149|0.547|
| 未消费缓存释放 |664|4.503|—|0.0068|

snapshot gather 已包含于 snapshot 全流程，二者不能再相加；CPU/GPU
区间也不能相加。全行读回替代了原有选中行 top-k，因此不能把整段
58.958ms 都算作新缓存的增量。

安装平均 GPU span 0.512ms/节点。总安装 state 253440B，mapping
117240B，总共370680B；即约30.9KB/节点。从小数据量和大量逐角色操作看，
更像发射/管理开销而非带宽上限（推断，非单 kernel profiler 证明）。
快照总量14277120B，读回29800B。

安装累计只有约26秒 decode 的0.025%，不值得把它作为当前主要提速方向。
同卡只存不复用消融：decode 25.896975→25.934204s，增加37.23ms
（0.144%），core 行数/批次/周期完全相同。单轮差异接近波动范围，
只能作为增量成本很小的佐证，不能给出确定的百分比开销上界。

spread 和 continuation 的 CHECK 臂各转移13个节点、核对130个角色，
hidden/injected/前缀映射/物理槽转移均通过，完整输出与对照一致。
CHECK 比较的是缓存和安装后的值，不声称重新执行了独立 q1 数值参考。

所有完成臂逐请求满足：保留槽=释放槽+转移槽，pending=0；
复用=最终使用+剪枝/未消费，unsettled=0。

## 八题反序确认

`results/sibling_coverage_confirm_gpu8_20261003_v1`，同源码、同正常 EOS
配置，独立同卡对照，按 continuation→spread→breadth 反序。

八题输出19/206/88/176/49/371/343/291 token，均自然EOS，每臂1535
decode token，完整输入/输出 ID 一致。

| 配置 | tok/s | 总周期 | 实际 core 批次 | 总 core 行迭代 | 保存/复用/最终使用 |
|---|---:|---:|---:|---:|---:|
| LoopSpec |18.5080|1840|14720|60256|—|
| LoopSpec K+RMS |18.9354|1840|14720|60256|—|
| 原 breadth + suffix |21.7993|1522|12176|85272|1648/28/19|
| spread |21.4156|1537|12296|85408|1386/28/18|
| continuation |21.5283|1541|12328|85864|1339/28/16|

spread 与 continuation 相对原策略分别慢1.76%、1.24%，core 批次增加
120、152（与周期增加15、19乘K=8相符）。三题与八题均未显示增益。
每配置仍只有单次进程运行，反序确认不是严格随机化多轮显著性检验。
原 breadth 相对原始 LoopSpec 为1.178倍，相对同样 K+RMS 优化的
LoopSpec 为1.151倍；这是既有融合整体优势，不是本轮候选重排增益。

| 提交收益 | 原 breadth | spread | continuation |
|---|---:|---:|---:|
| 主树非根最终覆盖 |299|285|283|
| 成组额外提交 |304|290|288|
| 无提交周期 |291|292|294|
| 安装后未消费/剪枝 |9|10|12|

八题 q1/final 一致率1332/1535=86.78%，各策略相同。真实 q1 可靠性未改变，
改变的是草稿候选覆盖及已验证结果的兑现。预算重排没有改善后者。

## 决策与下一步

保留 breadth + suffix 作为本轮较好配置，新策略只保留为可复现消融开关，
不自动替换默认；也不把已有相对 LoopSpec 的优势归功于这次未成功的重排。

更合理的下一步不是统一加深备选或优先融合安装 kernel，而是：

1. 区分 exact/局部分枝 q1 行与 suffix-backoff/历史预测的主干可靠性。
   本轮保护的是检索预测主干，不能保证保护实际 q1 选中的路径。
2. 对近似检索根保留浅层纠偏预算；只有上下文足够可靠且实测主路径覆盖
   不降时，才把剩余预算给深处后继。先做只计数的因果机会账本，再调排序。
3. 排序目标改为最终使用且缩短等待/减少真实 core 批次，而不是保存数、
   局部树接受长度或缓存命中率。不能用未来 final 作为本轮发射的 oracle。

缓存安装单次有小操作成本，但总量极低；仅优化这部分无法带来期望的
倍速提升。后续仍应优先提升主树连续非根 token 的最终覆盖与成组提交。

## 最终复核

三个实验目录全部完成，共76个请求：逐请求输入 ID、完整输出 ID、停止
原因与各自同卡 LoopSpec 一致；全部自然EOS。KV槽和receipt账本全部闭合，
诊断臂均被排除出计时排名，归档/当前runtime源码digest一致。测试进程已
退出，GPU7/8模型显存已释放；未使用GPU6，也未停止其他人的负载。

入口为 `scripts/benchmark_sibling_coverage.py`；例如使用空闲卡复现：

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  -u http_proxy -u https_proxy -u all_proxy \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/benchmark_sibling_coverage.py \
  --root results/sibling_coverage_repeat_new_directory --gpu 8 \
  --ids 0,1,2,3,4,5,6,7 --cap 384 \
  --arms cache_breadth,cache_spread,cache_continuation \
  --require-idle-before-arm
```

新结果目录必须不存在。完整原始输出见每个实验目录下
`gpu*_raven_sibling_coverage/screen/<arm>/<mode>/requests.json`。
