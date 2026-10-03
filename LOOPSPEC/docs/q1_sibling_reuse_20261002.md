# Raven：复用已计算的 q1 备选节点，减少纠正分枝回填

## 目标

承接 `core_wait_20261002.md`：RMS-only 保留，adapter 和 conflict parking
关闭。上一轮暂缓分枝减少行数，但实际 core 批次/无提交周期未下降。

本轮检验另一项实际重复工作：主树已计算、随后未选中的直接子节点，在
父普通 q2 选中同一 token 时，之前会重新执行一次 pre/K-step core/post。
既有机会账本在八题发现14次最终有效 q2 命中，故本轮不是预期倍速突破，
而是先证明少算真实 q1、减少回填空档，不增加额外目标前向。

## 实现及安全边界

`LOOPSPEC_RAVEN_Q1_SIBLING_REUSE=1`，默认关闭。Raven parallel q1 树、
greedy、始终启用普通因果宽波前；不与私有 staircase、target block、
额外 patch/coalesced pass、two-cycle 或 bonus probe 混用。

- 只保留 q1 已选路径上父节点的**已计算直接备选子节点**；不保留其未经
  选中祖先链的孙节点，不把 padding 算作计算结果。
- 独立复制 q1 末端 hidden/injected；保留该候选 pre、每个 core 角色及
  q1 post 的物理槽。它们由 cache 单独拥有，不塞进主路径所有权。
- 所有节点 top-k 在已有读回事件里带回；另外保留真实 argmax，不能把
  `topk()[0]` 的 tie-break 当成普通 greedy 的 argmax。
- 容量32个候选、TTL=S/K+1 周期；过期、逐出、请求结束释放未消费槽。
  消费后所有权逐角色转移到真实子 lane，绝不再次由 cache 释放。
- 按源树真实祖先、父绝对 index、完整 context、子 token 精确匹配。
  先核对所有父级角色的 cursor 长度和 pending 状态，再修改状态/映射。
- q2 新生子 lane 从 stage K 接续，并立即出生其普通 q1 子 lane。
  下一周期 K..2K 进入已有普通批次，无额外 core replay；保留原 q2
  origin，最终是否接续仍由父级完整 final 决定。
- 不覆盖已经有进度/树任务/缓存或后继的 lane。KV 不就绪、容量不足均
  保留普通回退；S/K 和角色区间来自 schedule，不硬编码32/8。

原型以 q2 子 lane 为入口，没有将 final 新生根开放。

第二个独立开关 `LOOPSPEC_RAVEN_Q1_SIBLING_SUFFIX=1`（仍默认关闭）：
从备选子节点继续按**实际已算出的 q1 argmax**沿树往下走，保留该连续
路径的状态/KV。只有本次成功复用的 q2 头，其新生 q1 后继才能递归消费
这些条目；不把任意同 token 的 q1 lane 作为复用者。整组从stage K进入
同阶段普通因果批次，仍逐个由父 final 授权，不额外运行任何 core。

## 验证协议

`scripts/benchmark_sibling_reuse.py`：每卡 fresh 原始及 K+RMS LoopSpec，
上一版 RMS 融合对照与复用臂。正确结构 Huginn-0125、S32/K8、8节点/
depth6/reserve2/gate2，官方聊天、正常 EOS，计时上限384、诊断上限96。
不使用GPU6，不停止外部负载；源码冻结归档逐臂核对。

沿用诊断性 position-indexed seed0 初始化，不是独立 HF 准确率评测。

`SIBLING_CHECK=1` 只检查安装后 hidden/injected、完整 prefix 映射和所
追加物理槽与 cache/source 一致。它包含同步，不进入吞吐；也不把这个
检查称为逐层重新计算 q1 的数值证明。最终输出还须与 fresh LoopSpec
逐 token 对照。

最终 CPU 全量1149 passed、222 skipped、32 subtests。包含不同S/K完整 mock
波前、父 final 纠正、q1/q2都错误时普通回退、拒绝重复转移及无效prefix
不得修改目标bank；可选suffix只沿真实argmax接续、q2头/其q1后继保持
不同origin、同stage接入普通波前。CUDA项目skip不视作通过。

## 模型实验

- `results/sibling_reuse_check_gpu8_20261002_v1`：一题转移诊断及对照。
- `results/sibling_reuse_screen_gpu7_20261002_v1`：三题单节点复用计时筛查。
- `results/sibling_reuse_suffix_check_gpu8_20261002_v2`：三题连续路径转移诊断。
- `results/sibling_reuse_confirm_gpu7_20261002_v2`：八题三种融合臂反序确认。

v1源码digest：`def83242810cff6326732585d589bbce8a4d480410f989407fcc0d34db09c632`。
它完整结束后才添加suffix消融，未中途修改计时源码。
v2源码digest：`cc8d46763518c64a9a1442092cc555d9bfd44a39a46bbcd331cef841f7179f3b`。

### v1 一题诊断（完成）

鸭蛋题88token自然EOS，四臂完整输出与fresh LoopSpec一致。确实命中一个
备选节点，hidden/injected及10个角色prefix/物理slot转移检查通过，结束
pending/pending_slots均0。缓存690个槽，转移10个、释放680个，所有权
账闭合。该臂同步诊断吞吐不纳入速度结论。

无提交15→14，但额外成组提交15→14，因此总周期87未变。单次命中消掉
一个纠正空档，不保证全请求总周期必然下降。

### v1 三题计时（GPU7，完成）

604 decode token/臂，输出88/176/343，全部自然EOS、完整ID一致。

| 配置 | tok/s | 周期 | 普通core模型批次 | 普通core行迭代 | 无提交 | 额外成组提交 |
|---|---:|---:|---:|---:|---:|---:|
| LoopSpec |19.1323|706|5648|23008|102|0|
| LoopSpec K+RMS |19.6303|706|5648|23008|102|0|
| 上一版RMS融合 |23.3158|568|4528|21160|102|138|
| 单节点复用 |23.2873|565|4504|21168|98|137|

实际普通core模型批次−24（−0.53%），不是只减少graph replay；无提交−4，
成组额外提交−1，净周期−3。吞吐−0.12%，基本持平，不能宣称提速成功。
7次命中直接避免56个q1行迭代，但普通行数反而+8；树图行1513→1505，
加上树的8轮后总行迭代33264→33208，净−56。表中普通core行不能单独
等同全部core工作，备选/波前调度变化也必须纳入。

包含独立树后的总模型core批次为4544→4520，同样净减24。计算公式为
`ordinary_core_model_batches + K*q1_tree_calls - joint_core_model_batches_saved`：
这两臂没有bonus/patch/target block，合批树与普通core只计一次。不能把
所有树调用都直接加到普通批次上而重复计数，也不能遗漏独立树批次。

缓存562个候选，复用7个；5620槽=释放5550+转移70；无容量逐出、无prefix
回退，结束pending为0。存在真实节省，但命中密度低，缓存/读回/安装开销
足以抵消小幅计算收益。

### v2 八题确认及连续路径诊断

三题非计时诊断已完成：全部ID一致，自然EOS；7个q2头和5个q1后继实际
复用，12次hidden/injected及120个角色映射转移检查通过。676个候选，
6760槽=释放6640+转移120；结束无未释放cache槽。周期564，无提交98。
该配置包含同步检查，23.1966 tok/s不作为计时结果。

八题五臂全部完成。每臂1535
decode token，输出长度19/206/88/176/49/371/343/291，全部自然EOS，完整
ID与本轮fresh原始LoopSpec一致。原始参考之后反序执行，不能和GPU8
诊断速度混合。

| 配置 | tok/s | 总core模型批次（含独立树） | 总行迭代（含树） | 周期 | 无提交 | 额外成组提交 |
|---|---:|---:|---:|---:|---:|---:|
| LoopSpec |18.6510|14720|60256|1840|305|0|
| LoopSpec K+RMS |19.0715|14720|60256|1840|305|0|
| 上一版RMS融合 |21.6940|12272|85824|1534|305|306|
| 单节点复用 |21.9156|12192|85344|1524|291|302|
| 连续路径复用 |21.9301|12176|85272|1522|291|304|

连续路径相对上一版，吞吐约+1.09%，总core批次/周期−0.78%，总行迭代
−0.64%，无提交周期−4.59%。不是n倍突破；仅一轮八个独立提示，速度的
小幅变化不具备显著性证明。单节点三题筛查曾基本持平，不能忽略这个结果。

这次真正减少了空档，但不是每个复用节点都转换成净周期：
旧配置 `1535−306+305=1534`，连续复用 `1535−304+291=1522`。
少14个空档，同时少2个额外成组提交，净省12周期。对比只复用头节点，
suffix多接上8个q1后继，但仅多省2周期，无提交相同。

连续路径共保存1648个候选、复用28个（20个q2头、8个q1后继）。直接避免
224个q1行迭代，但全请求净减少552行：普通行56152→56176，树图行
3709→3637，各树节点仍真实执行8轮。树数量468→459。使用全请求账本，
不能把224直接当成净工作量，或把28当成最终有效token数。

16480缓存槽=释放16200+转移280，末尾pending及pending_slots均0。没有
prefix回退或容量逐出。当前限制主要是候选的真实命中密度，而非容量。

对同样启用K图/RMS的LoopSpec为1.150×，对原始LoopSpec为1.176×。
前者是公平通用优化对照；这两个比值都包含此前树/宽波前的已有收益，
不能把它们全部归因于本轮cache。只复用头节点比上一版约+1.02%；连续
路径比头节点仅+0.07%，不宣称这点速度差显著。

| 提示ID | 上一版周期→连续复用 | 上一版无提交→连续复用 |
|---|---:|---:|
|0|25→25|7→7|
|1|187→185|35→31|
|2|87→86|15→14|
|3|150→149|31→30|
|4|57→57|12→12|
|5|344→339|62→57|
|6|331→329|56→54|
|7|353→352|87→86|

值得注意，普通/共享graph发射1694→1703（增加9次），但总模型core
批次12272→12176（减少96次）。新增宽度改变K合图命中率，进一步说明
graph发射数不是目标模型计算量。三种融合均保留CUDA Graph和普通
宽波前，无独立TARGET_VERIFY/patch/bonus前向。

## 结论与复现

本轮先证明了真实计算批次和回填等待都可减少，但吞吐只约+1%。大部分
缓存候选未被消费，新增生命周期成本仍需控制；优先提升同预算下关键
纠正上下文的候选覆盖，不能仅扩大cache容量或把每个备选都继续算下去。
另需减少每次候选快照/读回/角色安装的成本；本轮尚未证明这些子项各自
占据多少GPU关键路径时间，不以猜测代替新的profile。

新开关默认关闭，作为下一轮候选配置保留：

```sh
LOOPSPEC_RAVEN_Q1_SIBLING_REUSE=1
LOOPSPEC_RAVEN_Q1_SIBLING_SUFFIX=1
LOOPSPEC_RAVEN_Q1_SIBLING_CHECK=0
```

完整设置需沿用脚本的上一版RMS/shared-core/POST/普通宽波前配置，不是
只开这三个开关即可复现。同卡新输出目录复测示例（仅GPU7空闲时）：

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    .venv/bin/python scripts/benchmark_sibling_reuse.py \
    --root results/sibling_reuse_next --gpu 7 \
    --ids 0,1,2,3,4,5,6,7 --cap 384 --rounds 2 \
    --arms fusion_previous,fusion_sibling,fusion_sibling_suffix \
    --require-idle-before-arm
```

四目录共65条模型请求全部完成，源码完整性检查通过；各组相同提示的
输入token、完整输出ID、停止原因一致，全部正常EOS。cache所有权逐请求
核对：保留槽=释放槽+转移槽，末尾pending为0。执行服务已全部退出；
没有使用6号卡，没有停止外部负载。输出一致不等于答题正确，本轮仍是
诊断初始化下的执行路径与吞吐对照，不是完整数据集/HF准确率结论。

八题实际文本与token ID：
`results/sibling_reuse_confirm_gpu7_20261002_v2/gpu7_raven_sibling_reuse/screen/fusion_sibling_suffix/online8/requests.json`。
