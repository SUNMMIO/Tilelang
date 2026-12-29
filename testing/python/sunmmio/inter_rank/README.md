# Inter-rank 测试

本目录的功能测试验证从 DSL 到最终 device TIR 的编译流程。
SUVM MLIR 生成和 A4E 编译约束由[点对点 codegen 测试](../codegen/test_dist_basic_opt_validate.py)
和[集合通信 codegen 测试](../codegen/test_dist_integration_opt_validate.py)验证。
正式测试按功能归档；新增回归用例放回对应功能文件，不再按开发阶段或审查批次新建文件。

## 功能分工

| 文件 | 覆盖内容 |
| --- | --- |
| `test_dist_foundation.py` | world_size、rank_id、MeshTensor rank placement 与元数据 |
| `test_dist_p2p.py` | 基础 `put` / `wait_signal`、SRAM/DRAM payload、完整 lowering 与单卡边界 |
| `test_dist_signal_planning.py` | signal/SignalList 声明、kind/scope、容量分配与 sender 约束 |
| `test_dist_signal_state.py` | expected/generation 状态推进、多目的端、重复 wait 与循环复用 |
| `test_dist_state_storage.py` | 普通软件状态的 RSRAM/i32 存储、padding、布局传递及信号边界转换 |
| `test_dist_memory_state.py` | MEMORY uint32 软件存储、累计上界检查及 i64 接口零扩展 |
| `test_dist_expected*.py` | 逻辑 u8 expected 最终峰值、分支合并和数值摘要的边界回归 |
| `test_dist_auxiliary_scope.py` | 通信辅助数组的 RSRAM 准入、显式 copy、非零 region 和标量 delta 边界 |
| `test_dist_region_validation.py` | dist 通用 region 检查接入、完整尾 tile、covered extent 与检查开关边界 |
| `test_dist_control_flow_admission.py` | SunMMIO 显式 return/break/continue 的前置临时准入及 scope/target 边界 |
| `test_dist_expect_control_flow.py` | 分支和 For/While 中的 expected 推导、auto/manual 合法性与通信阶段顺序 |
| `test_dist_manual_expect.py` | 用户指定 expected 增量、动态 member 索引和协议 manual 接入 |
| `test_dist_completion.py` | Completion 快照、pending、wait_any/wait_all 与复用限制 |
| `test_dist_row_routing.py` | 对端/跨 row/同 Rank 路由、src_rank、offset 和 staging |
| `test_dist_routing_memory_signal.py` | MEMORY signal 与跨 row 路由的组合、自动回退与约束 |
| `test_dist_collective_all*.py` | 各 collective 的前端、展开、协议接入与代表性 device TIR |
| `test_dist_collective_signal_ownership.py` | collective 聚合 signal 的独占、混用和复用边界 |
| `test_dist_submit.py` | 发送队列、显式提交、编译器插入的发送完成等待与退出收尾 |
| `test_dist_barrier.py` | put_signal、barrier_arrive 和 barrier 语法糖 |
| `test_dist_pipeline_admission.py` | dist op 与自动 pipeline 的准入边界 |
| `test_lowering.py` | lowering 工具的 pass 快照与 device kernel 提取 |

`lowering.py` 提供真实编译流水线和 pass 快照；`tir_test_utils.py` 提供公共 TIR 查询与单阶段 lowering。
kernel factory 留在所属功能文件中，测试文件之间不相互导入。

多 rank kernel 的 `T.dist.RankId` 取值范围为 `[0, world_size)`。编译器利用该范围消除可证明冗余的访存检查，普通整数参数不使用该范围。
通过 `CommGroup` 启动时由适配器注入 RankId。直接启动时，调用方须传入范围内的整数，Sunsim 和 SuDeck 适配器会在启动前校验。
在分配通信资源和登记计算任务前，适配器会逐 Rank 检查张量归属、dtype、Rank 形状、芯片内分片方式和每核容量。
本地输入和输出按各自的物理布局计算容量，包括 padding，地址可以不同。远端可写的 DRAM 参数还须同址，并覆盖所有发送方所需的最大范围。
[RankId 范围测试](test_dist_foundation.py) · [多芯片启动测试](../jit/test_multi_chip.py)

多 rank kernel 在 DSL 检查 copy 区域、分配形状和 signal 数量时，以及在绑定 SunMMIO target 后的首次 TIR 化简前，使用同一套定宽规则。可证明保值的整数转换沿用原表达式。
标量窄化显式保留目标宽度的低位。8、16、32、64 位的同宽符号转换保留位模式，扩宽同时改变符号时先按源类型扩展。
需要回绕的动态向量窄化或无法证明为静态分配大小的回绕形状会在编译时诊断。
在 `T.Tiles` 内，局部值按实际标量或 tile 操作数转换，地址仍按标量索引处理。FLAGREG 的接收期望值在编译期检查上限 255。MEMORY 的接收期望值上限为 `2**32 - 1`。可证明安全的更新直接写回，编译期已知超限时报错，其余更新在写回前检查。
[整数转换 codegen 测试](../codegen/test_dist_integer_cast_policy_opt_validate.py)

在 Sunsim 的 `CommGroup` 中，显式声明的 `DRAM_MEMORY` 和规划器自动选择的 DRAM 内存信号共用一个隐藏的设备参数。
例如，向 DRAM 发送时，单个同类型的 `T.dist.signals(33)` 信号组超过了两种 FLAGREG 各自的容量。在每个接收成员只有一个物理发送方时，规划器可以将整组放入 DRAM。
JIT 缓存保存信号总数。Host 在每核 SuComm 控制块之后预留对齐的信号区，每个槽位占 8 字节。每次启动前清零，跨启动只复用空间。
扩容前按分配器的对齐要求检查剩余容量，空间不足以翻倍时按实际需要申请。若连最小申请也无法满足，在登记第一个 Rank 之前报错。
调用者无需提供额外参数。信号总数为零时，设备签名不包含信号区指针。
[信号资源测试](../codegen/test_dist_basic_opt_validate.py) · [自动回退、扩容和重复启动测试](../jit/test_multi_chip.py)

**接收可见性。** SuComm 保证同一写通道上 payload 与 MEMORY signal 的可见性顺序。
发送端先写入 payload、再更新 MEMORY signal 时，接收端一旦观察到这次 signal 更新，对应的 payload 已经可见。
显式指定 MEMORY 和规划器自动回退到 MEMORY 都适用这一保证。跨写通道时不能据此推断可见性顺序。

[多芯片测试](../jit/test_multi_chip.py)中，`test_payload_wait_before_first_read_at_flag_boundary` 检查 32/33 成员组的信号选择及等待和读取的顺序。
`test_dram_signal_ring_reuses_pool` 用两轮传输、两次启动和独立 ACK 检查收到的每个元素。
`test_dram_signal_boundary_completion` 用显式 MEMORY 和 `wait_any` 检查跨 ODMA 块的两个成员、访问次数和重新启动后的状态。
后两项需要运行时环境。

普通 `put` 的本地 copy、跨 row 搬运和远端发送共用拓扑规划确认的源。嵌套 signed 64 位循环的次数证明使用可验证的外层逻辑 IV 范围。
消费式 `T.dist.wait_any` 的调用链须位于 kernel 或 `@T.macro` 中。需要按条件等待时，在显式 `if T.dist.has_pending(c)` 分支中取得成员，再将索引传给普通 Python helper。
[路由与惰性宏测试](../codegen/test_dist_semantics_opt_validate.py) · [循环边界测试](../codegen/test_dist_audit_kernel_opt_validate.py)

ROW 域 `all_to_allv` 要求同列每条有向边的计数配对。发送核按目标 Rank 和行查 `send_counts`，接收核按来源 Rank 和行查 `recv_counts`。
正计数搬运整槽，零计数保留目标原值。同 Rank 跨行传输只按计数选择数据收发，整列仍须按相同顺序执行屏障。只有活跃的远端来源进入完成集合。
[收发掩码与外层分支测试](test_dist_collective_alltoallv.py) · [两轮槽位复用数值测试](../jit/test_row_alltoallv.py)

### 纯数据写入与批次通知

`T.dist.put(src, dst, peer, signal=ready)` 同时发送数据和通知。`T.dist.put_data(src, dst, peer, *, dst_row=None, submit=False)` 只传输数据，不分配信号，也不增加接收端的预期计数。两者遵循相同的区域、行路由和源缓冲区复用规则。
同行直达的 `put_data` 可以由每核的局部条件控制，例如只让第 0 行或掩码非零的核发送。跨行转发要执行列内屏障，同一列的各行必须按相同顺序参与。可用 Rank 或列号控制跨行转发。将每核读取绑定到局部变量或保存快照不会消除这一限制。
[行路由检查](test_dist_row_routing.py) · [循环和批次测试](../codegen/test_dist_batch_opt_validate.py)

在同一发送核向同一远端 Rank 的同行同列核写入多段数据时，可以在同一批次的末尾用一次 `put_signal` 通知接收方。以下示例假设各 Rank 组成环，`src` 和 `dst` 为每核至少 512 个 int32 元素的 DRAM 区域。

```python
peer = (rank_id + 1) % world_size
ready = T.dist.signal(kind=T.dist.SignalKind.DRAM_FLAGREG_INC)
T.dist.put_data(src[:256], dst[:256], peer)
T.dist.put_data(src[256:512], dst[256:512], peer)
T.dist.put_signal(ready, peer)
T.dist.submit()
T.dist.wait_signal(ready)
```

`put_signal` 没有 `dst_row` 参数。跨行写入不能直接套用上面的通知方式，可用带 `signal` 的 `put` 将通知路由到对应的接收行。
`submit=True` 只适用于空队列。提交不保证接收端可以读取数据，纯数据写入需要由调用方安排接收端同步。即使没有信号，远端写入仍需要 SuComm，DRAM 目标仍要满足对称地址约束。
[单批多段写入测试](../codegen/test_dist_basic_opt_validate.py) · [双 Rank 数值与缓存测试](../jit/test_multi_chip.py)

**已知限制**　当前 SuComm 每核有 512 个任务槽，每个打开的批次占用一个管理槽，每段物理传输和每次通知各占一个槽。多个批次共享任务池，非连续写入也可能拆成多段。超限时 gem5 可能返回成功但没有写入数据。请按物理分段核算，避免在单次提交前累积过多任务。
编译器在已提交发送的源缓冲区可能被覆盖或释放前插入发送完成等待。接收侧在读取目标缓冲区前使用 `T.dist.wait_signal()`。
GEMM 的 `write_final_out` 决定可能覆盖的缓冲区。恒真时写 final_out，恒假时写累加器，动态选择时保护两个候选目标。cumsum 和 pack 的原地或显式输出也受同一规则约束。
[提交与发送源保护测试](test_dist_submit.py) · [GEMM 输出和提交顺序](../codegen/test_dist_batch_opt_validate.py) · [静态信号成员别名](test_dist_manual_expect.py)

## 日常验证

使用 `my-tilelang` 环境，在仓库根目录按文件或用例运行，例如：

```bash
conda run -n my-tilelang python -m pytest -q testing/python/sunmmio/inter_rank/test_dist_completion.py
conda run -n my-tilelang python -m pytest -q testing/python/sunmmio/inter_rank/test_dist_submit.py -k early_return
```

前端参数检查尽量停在前端；单 pass 规则使用必要的前置 pass；每条主要 lowering 路径保留代表性的完整 device TIR 检查。
同一语义的参数变体优先参数化。不同层次的有效覆盖保留，公共规则的重复用例集中到负责该规则的文件。
优先检查 op 参数、Buffer 关联与控制流结构，避免依赖自动变量后缀或整段 TIR 文本。

日常按涉及的功能选择上表中的测试文件或用例。

## 显式打印 TIR

原 `test_dist_pass_tir_print.py` 已改为 `show_dist_tir.py`，保留全部 20 个正向展示和关键断言，不再被普通 pytest 收集。

```bash
# 列出示例，不编译
conda run -n my-tilelang python -m testing.python.sunmmio.inter_rank.show_dist_tir --list

# 默认通过 mod.show() 显示；不指定 --case 时运行全部示例
conda run -n my-tilelang python -m testing.python.sunmmio.inter_rank.show_dist_tir --case collective_all_gather

# 指定写入日志
conda run -n my-tilelang python -m testing.python.sunmmio.inter_rank.show_dist_tir --case cross_row_routing --output log
```

生成的 TIR 日志保存在本地。
