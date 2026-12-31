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
| `test_dist_state_storage.py` | SignalList 的标量 expected、RSRAM 数组、padding、布局传递及信号边界转换 |
| `test_dist_memory_state.py` | MEMORY uint32 软件存储、累计上界检查及 i64 接口零扩展 |
| `test_dist_expected*.py` | 逻辑 u8 expected 最终峰值、分支合并和数值摘要的边界回归 |
| `test_dist_auxiliary_scope.py` | 通信辅助数组的 RSRAM 准入、显式 copy、非零 region 和标量 delta 边界 |
| `test_dist_region_validation.py` | dist 通用 region 检查接入、完整尾 tile、covered extent 与检查开关边界 |
| `test_dist_control_flow_admission.py` | SunMMIO 显式 return/break/continue 的前置临时准入及 scope/target 边界 |
| `test_dist_expect_control_flow.py` | 分支和 For/While 中的 expected 推导、auto/manual 合法性与通信阶段顺序 |
| `test_dist_manual_expect.py` | 用户指定 expected 增量、动态 member 索引和协议 manual 接入 |
| [`test_dist_test_signal.py`](test_dist_test_signal.py) | 单个接收信号的只读查询、累计目标与参数检查 |
| `test_dist_completion.py` | Completion 快照、pending、wait_any/wait_all 与复用限制 |
| [`test_dist_try_wait_any.py`](test_dist_try_wait_any.py) | 非阻塞查询、命中后消费、调用位置和跨轮复用检查 |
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

`LowerDistCommunication` 默认用零初始化的 `local.var` 保存静态单成员组的接收端 expected。
多成员组还要求信号为 INC、计数模式为 auto，且每个计数更新都在循环和分支外、增量均为常量。
动态索引或 Completion 需要整组保留 RSRAM 数组。当 `all_gather` 或
`all_reduce` 向多个远端 Rank 发送同一份数据，并通过 `signal=signals[i]` 聚合通知时，
该组也保留数组。四 Rank A4E gem5 复测中，这能避免标量化改变 SuComm 初始化代码布局导致的整核回退。
独立 `signal()` 和双 Rank 交换不受这项保护影响。
物理信号分配、索引检查、累计上界检查和发送端 generation 布局保持不变。
[集合通信代码生成测试](../codegen/test_dist_integration_opt_validate.py) 检查 barrier 与数据计数相互独立，
以及成员等待与整组等待交替使用时各自的累计目标。[普通局部变量测试](../codegen/test_alloc_var_opt_validate.py)
检查外层和宏内同名计数器在循环、分支中保持独立。

多 rank kernel 的 `T.dist.RankId` 取值范围为 `[0, world_size)`。编译器利用该范围消除可证明冗余的访存检查，普通整数参数不使用该范围。
通过 `CommGroup` 启动时由适配器注入 RankId。直接启动时，调用方须传入范围内的整数，Sunsim 和 SuDeck 适配器会在启动前校验。
在分配通信资源和登记计算任务前，适配器会逐 Rank 检查张量归属、dtype、Rank 形状、芯片内分片方式和每核容量。
本地输入和输出按各自的物理布局计算容量，包括 padding，地址可以不同。远端可写的 DRAM 参数须绑定同一项对称分配，并覆盖所有发送方所需的最大范围。
[RankId 范围测试](test_dist_foundation.py) · [多芯片启动测试](../jit/test_multi_chip.py)

多 rank kernel 在 DSL 检查 copy 区域、分配形状和 signal 数量时，以及在绑定 SunMMIO target 后的首次 TIR 化简前，使用同一套定宽规则。可证明保值的整数转换沿用原表达式。
标量窄化显式保留目标宽度的低位。8、16、32、64 位的同宽符号转换保留位模式，扩宽同时改变符号时先按源类型扩展。
需要回绕的动态向量窄化或无法证明为静态分配大小的回绕形状会在编译时诊断。
在 `T.Tiles` 内，局部值按实际标量或 tile 操作数转换，地址仍按标量索引处理。FLAGREG 的接收期望值默认在编译期检查上限 255。MEMORY 的接收期望值上限为 `2**32 - 1`。可证明安全的更新直接写回，编译期已知超限时报错，其余更新在写回前检查。
[整数转换 codegen 测试](../codegen/test_dist_integer_cast_policy_opt_validate.py)

对于按运行时数据跳过部分通信的循环，若仅凭迭代次数无法证明单个 VALUE 信号的计数上界，可在返回 PrimFunc 时显式启用 `return main.with_attr("tl.dist.checked_flagreg_value", True)`。

- 每次通过 `put` 或 `put_signal` 递增 VALUE 发送代次前检查是否小于 255。在推进等待目标前，用原始增量与剩余空间比较，超限则触发 trap。检查覆盖标量、信号组和 completion。单次常量增量超过 255 仍可在编译时拒绝。
- 同一发送者的代次和接收者的累计目标仍要匹配。应在通信开始前验证协议，运行时保护不能用作跨 Rank 的正常退出或重试机制。其他 Rank 可能仍在等待。
- `test_signal` 只读，INC 的静态检查和 MEMORY 的检查方式保持不变。见[收发与 255/256 边界测试](test_dist_checked_value.py)。

### SunSim 对称内存

在 Sunsim 的 `CommGroup` 中，显式声明的 `DRAM_MEMORY` 和规划器自动选择的 DRAM 内存信号共用一个隐藏的设备参数。
例如，向 DRAM 发送时，单个同类型的 `T.dist.signals(33)` 信号组超过了两种 FLAGREG 各自的容量。在每个接收成员只有一个物理发送方时，规划器可以将整组放入 DRAM。
JIT 缓存保存信号总数。

跨 Rank 写入 DRAM 时，用 `SymmetricMemory.create` 一次声明通信组中的所有远端目标。声明按顺序分配，每个目标在各 Rank 上相对于本地 SuComm 控制块的字节偏移相同。直接申请的普通 Tensor 可用于本地读写和发送，即使各 Rank 的地址相同，也不能用作远端 DRAM 目标。

下面以 [dram_signal_ring](../jit/test_multi_chip.py) 为例。每个 Rank 的 `inbox` 都会被对端写入。`src` 和 `observed` 只在本地访问。

```python
import numpy as np
import sunsim
from tilelang.jit.adapter.sunmmio import SymmetricMemory, SymmetricTensorSpec
from testing.python.sunmmio.jit.test_multi_chip import dram_signal_ring

kernel = dram_signal_ring.compile(world_size=2)
group = sunsim.CommGroup(devices=2)
placement = sunsim.S16(0)
memory = SymmetricMemory.create(
    group=group,
    kernels=[kernel],
    tensors={"inbox": SymmetricTensorSpec((4096,), np.int32, placement)},
)

args = []
for rank, inbox in enumerate(memory["inbox"]):
    inbox.array = np.full(4096, -1, np.int32)
    src = group[rank].global_tensor(data=np.arange(8192, dtype=np.int32) + rank * 10000, placement=placement)
    observed = group[rank].global_tensor((8192,), np.int32, placement=placement)
    args.append((src, inbox, observed))

result = kernel(group=group, rank_args=args)
assert result.exit_code == 0
for rank, (_, inbox, observed) in enumerate(args):
    expected = args[1 - rank][0].array
    np.testing.assert_array_equal(observed.result, expected)
    np.testing.assert_array_equal(inbox.result.reshape(16, 256), expected.reshape(16, 512)[:, 256:])
```

- 每个 `CommGroup` 只构建一次。建议先声明对称资源，再申请普通 Tensor。构建时各 Rank 已声明的 SunSim slot 数量必须一致。如果普通分配失败导致 slot 游标与成功记录不符，请重新创建 `CommGroup`。对称分配自身的容量预检失败时，可以在同一组内调整规格后重试。
- `shape` 描述单个 Rank 的逻辑形状，`placement` 和 `layout` 沿用 SunSim 规则。每个条目返回按 Rank 排列的原生 `GlobalTensor`。跨次仿真如需沿用上次输出，请显式设置 `tensor.array = tensor.result`。
- 可选的 `heap_bytes` 限制每核控制块之后的地址跨度，包括信号池和分配间隙。SunSim 只分配实际需要的 slot。
- `kernels` 传入共享这组资源的已编译 kernel。Host 取各 kernel 的 `dram_memory_signal_count` 最大值，按 ODMA 粒度对齐后分配独立信号池。每个信号占 8 字节，使用前清零。信号数为零的 kernel 不接收信号池指针。
- 没有远端 DRAM 目标时，adapter 可以在第一次通信时自动构建控制块和所需信号池。后续启动不可扩容。若多个 kernel 的需求不同，请在首次启动前用 `SymmetricMemory.create(group=group, kernels=[...])` 统一声明。

各 Rank 的逻辑形状不同时，可用 `SymmetricTensorSpec.per_rank` 按 Rank 顺序声明，所有 Rank 共用 dtype、placement 和 layout。
例如，下面的双 Rank 规格可作为 `tensors={"B": spec}` 传给 `SymmetricMemory.create`。
两个 Rank 的逻辑长度分别为 257 和 129，每核都预留 512 个 float32 元素，即 2048 字节。

```python
spec = SymmetricTensorSpec.per_rank(
    shapes=[(257,), (129,)],
    dtype=np.float32,
    layout=sunsim.layout.HLayout(((512,),), ((1,),)),
)
```

各 Rank 的每核物理容量必须相同，且足以覆盖所有发送方所需的最大范围。同一 Rank 内共享的动态维度仍需一致。
发送端用本端的设备布局计算远端写入地址。启动前会检查远端目标在各 Rank 的元素起始偏移和各级步长是否一致。
例如，分块矩阵 `(64, 128)` 和 `(128, 64)` 即使占用相同字节数，也会因行步长不同而被拒绝。
逻辑形状可以不同，调用者仍需保证写入区域在接收端的有效范围内。
启动前会检查组内所有待暂存数组的 dtype、逻辑形状和分片容量，包括本次未传入 kernel 的张量。纯输出张量可以保留 `array=None`。

[信号资源测试](../codegen/test_dist_basic_opt_validate.py) · [对称内存测试](../jit/test_symmetric_memory.py) · [异址通信和重复启动测试](../jit/test_multi_chip.py)

### 通信语义

**接收可见性。** SuComm 保证同一写通道上 payload 与 MEMORY signal 的可见性顺序。
发送端先写入 payload、再更新 MEMORY signal 时，接收端一旦观察到这次 signal 更新，对应的 payload 已经可见。
显式指定 MEMORY 和规划器自动回退到 MEMORY 都适用这一保证。跨写通道时不能据此推断可见性顺序。

[多芯片测试](../jit/test_multi_chip.py)中，`test_payload_wait_before_first_read_at_flag_boundary` 检查 32/33 成员组的信号选择及等待和读取的顺序。
`test_dram_signal_ring_reuses_pool` 用两轮传输、两次启动和独立 ACK 检查收到的每个元素。
`test_dram_signal_boundary_completion` 用显式 MEMORY 和 `wait_any` 检查跨 ODMA 块的两个成员、访问次数和重新启动后的状态。
后两项需要运行时环境。

普通 `put` 的本地 copy、跨 row 搬运和远端发送共用拓扑规划确认的源。嵌套 signed 64 位循环的次数证明使用可验证的外层逻辑 IV 范围。
`T.dist.wait_any`、`T.dist.try_wait_any` 和 `T.dist.test_signal` 的调用链须位于 kernel 或 `@T.macro` 中。用独立语句保存返回值，再将结果传给普通 Python helper。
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
提交不保证接收端可以读取数据，纯数据写入需要由调用方安排接收端同步。即使没有信号，远端写入仍需要 SuComm。在 SunSim 中，远端 DRAM 目标须通过 `SymmetricMemory.create` 分配。
[单批多段写入测试](../codegen/test_dist_basic_opt_validate.py) · [双 Rank 数值与缓存测试](../jit/test_multi_chip.py)

**已知限制**　当前 SuComm 每核有 512 个任务槽，每个打开的批次占用一个管理槽，每段物理传输和每次通知各占一个槽。多个批次共享任务池，非连续写入也可能拆成多段。超限时 gem5 可能返回成功但没有写入数据。请按物理分段核算，避免在单次提交前累积过多任务。
编译器在 `LowerDistSync` 中按逻辑任务数检查下界。单批确定需要超过 511 个任务时会报错，动态发送次数和额外物理分段仍需调用方核算。

### 提交与发送源保护

发送侧用 `T.dist.submit()` 提交队列。队列为空时，也可以用 `T.dist.put(..., submit=True)` 或 `T.dist.put_data(..., submit=True)` 提交单次发送。
从 `put` 或 `put_data` 入队到提交前，必须保留发送源数据。若写入可能覆盖尚未提交的发送源，编译器会拒绝该操作。
在 SuComm Direct 模式下，同一计算核最多有一个发送批次在途。提交非空批次时，SuComm 会等待上一批完成。空提交不改变在途状态。
若编译器无法确定本次提交是否为空，会合并新旧两批的候选发送源。在写入可能覆盖候选源或源缓冲区即将释放时，编译器插入发送完成等待。
一次等待会清空全部在途候选源，尚未提交的队列不受影响。核退出前仍会等待未完成的发送。
使用信号通知时，接收侧在读取目标缓冲区前调用 `T.dist.wait_signal()`。
GEMM 的 `write_final_out` 决定可能覆盖的缓冲区。恒真时写 final_out，恒假时写累加器，动态选择时保护两个候选目标。cumsum 和 pack 的原地或显式输出也受同一规则约束。
[提交与发送源保护测试](test_dist_submit.py) · [GEMM 输出和提交顺序](../codegen/test_dist_batch_opt_validate.py) · [静态信号成员别名](test_dist_manual_expect.py)

## 非阻塞查询

| 要回答的问题 | 接口 | 命中后的状态 |
| --- | --- | --- |
| 指定槽的回包到齐了吗 | [`test_signal`](#查询一个指定的信号) | 返回 `True`，累计等待目标不变 |
| 一组待处理成员中谁已经就绪 | [`try_wait_any`](#在待处理成员中找一个就绪成员) | 返回成员下标，从 completion 的待处理集合中移除它 |

### 查询一个指定的信号

`T.dist.test_signal(signal, expected_delta=d)` 读一次本核的接收信号，返回布尔值 `观测值 >= 当前等待目标 + d`。未达到目标立即返回 `False`。重复查询不会推进等待目标，也不会消费通知。

以下是接收端的扫描片段。假设 `done` 由 `T.dist.signals(3, kind=T.dist.SignalKind.DRAM_FLAGREG_INC, expect="manual")` 创建。每个活动槽的 `counts[slot]` 用 `uint32` 保存本代要等的回包数。

```python
for slot in T.serial(3):
    if active[slot] != 0:
        delta = counts[slot]
        hit = T.dist.test_signal(done[slot], expected_delta=delta)
        if hit:
            T.dist.wait_signal(done[slot], expected_delta=delta)
            # 此处可读取本槽已到齐的数据。
            active[slot] = 0
```

假设上次正式等待的目标为 2，本次还要等 2 份。观测值为 3 时查询未命中，可继续检查其他槽。观测值升至 4 后，连续两次查询都会命中。对同一信号用同一增量正式等待一次，目标才从 2 推进到 4。复用这个槽之前仍要等完本代回包并读完数据。

- **信号和增量。** 只接受显式 `expect="manual"` 的单个信号或信号组成员。`expected_delta` 默认为 0，只检查当前目标。目标初始为 0，想查第一份通知要传 1。增量须为非负整数，Python 整数上限为 `2**32 - 1`，TIR 表达式限 8、16、32 位有符号或无符号整数标量。使用有符号动态增量时，编译器必须能证明它非负。正式等待的累计目标仍受对应信号的容量限制。
- **调用位置。** 在独立语句中用名字接收布尔结果，再用 `if hit` 判断。也可用独立的 `T.evaluate(T.dist.test_signal(...))` 丢弃结果。不要直接嵌入 `if`、`while` 条件或复合表达式。每次需要新观测值时，重新执行查询语句。
- **数据可见性。** 查询命中表示信号值已达标，累计等待目标仍由正式等待推进。对 FLAGREG 的 `wait_signal` 返回后，发送方在更新信号前发往同一存储空间的数据对接收端可见。上例用 DRAM 信号保护 DRAM 数据。MEMORY 信号的可见性遵循上文 SuComm 的同一写通道顺序保证。
- **阻塞范围。** 查询本身不重试，正式等待、发送缓冲区保护和同步仍可能阻塞。

[两轮双槽示例](kernel/test_dist_kernel_08_test_signal_opt_validate.py)展示了首次未命中、下一次扫描命中，以及复用前对剩余槽的阻塞等待。

### 在待处理成员中找一个就绪成员

`T.dist.try_wait_any(c)` 从逻辑成员 0 开始，跳过零增量和已消费的成员。每个待处理成员最多读一次信号。遇到第一个达到累计目标的成员就消费它，返回其 `int32` 逻辑下标。若这次扫描没有命中，或已经没有待处理成员，返回 `-1`，保留原有状态。扫描过程中各信号的读取时刻可能不同。

```python
member = T.dist.try_wait_any(c)
if member >= 0:
    ready[member] = 1
# 此处可继续处理不依赖回包的工作。
while T.dist.has_pending(c):
    remaining = T.dist.wait_any(c)
    ready[remaining] = 1
```

命中后即使丢弃返回值也会消费该成员。每次阻塞等待前须确认还有待处理成员，避免刚好取走最后一项后继续等待。`has_pending` 只检查剩余数量。需要复用信号组时，在创建下一代 completion 前处理完剩余成员。复杂循环可用 `T.dist.wait_all(c)` 收尾，它不会逐项返回索引或替调用方处理数据。

非阻塞表示扫描失败后不重试。单次读信号、内存同步和发送端缓冲区保护仍有成本。可用信号种类与 `wait_any` 相同。
[SUVM 扫描轨迹测试](../codegen/test_dist_wait_any_opt_validate.py) · [三轮信号复用示例](kernel/test_dist_kernel_07_try_wait_any_opt_validate.py)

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
