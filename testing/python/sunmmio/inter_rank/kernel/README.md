# Rank 间通信 Kernel

本目录包含六类通信与计算组合 kernel 和两个独立的通信示例，覆盖 2 Rank 和 4 Rank 下的数据交换、计算重叠和缓冲复用。
每个用例通过生产 lowering 生成 device TIR 和 SUVM MLIR，再由 `npuir-opt` 验证 A4E 编译约束。
这些用例由 SunMMIO 的 pytest 套件收集，验证范围是编译和生成的 IR。

## Codegen 示例与日志

| Codegen 文件 | 组合数 |
| --- | --- |
| [01 AllGather-GEMM](test_dist_kernel_01_allgather_gemm_opt_validate.py) | 4 |
| [02 GEMM-ReduceScatter](test_dist_kernel_02_gemm_reduce_scatter_opt_validate.py) | 6 |
| [03 AllGather-MoE](test_dist_kernel_03_allgather_moe_opt_validate.py) | 2 |
| [04 MoE-ReduceScatter](test_dist_kernel_04_moe_reduce_scatter_opt_validate.py) | 2 |
| [05 FlashDecode](test_dist_kernel_05_flash_decode_allgather_opt_validate.py) | 2 |
| [06 EP MoE Dispatch/Combine](test_dist_kernel_06_moe_dispatch_combine_opt_validate.py) | 6 |
| [07 非阻塞查询与跨轮复用](test_dist_kernel_07_try_wait_any_opt_validate.py) | 2 |
| [08 单槽只读查询与按需等待](test_dist_kernel_08_test_signal_opt_validate.py) | 2 |

在仓库根目录使用已构建 SunMMIO 后端和 `npuir-opt` 的 Python 环境运行全部用例。

```bash
python -m pytest -c testing/pytest.ini -q testing/python/sunmmio/inter_rank/kernel
```

可以指定一个用例和产物目录，并在终端显示 MLIR。

```bash
SUNMMIO_TEST_PRINT=1 python -m pytest -c testing/pytest.ini -q -s \
  'testing/python/sunmmio/inter_rank/kernel/test_dist_kernel_06_moe_dispatch_combine_opt_validate.py::test_full_workload_codegen_validates[sender-2]' \
  --basetemp=build/inter-rank-codegen-logs
```

产物在 `build/inter-rank-codegen-logs/test_full_workload_codegen_val0/`：

- `input_tir.py`：进入生产 lowering 前的 kernel TIR。
- `device_tir.py`：交给 codegen 的最终 device TIR。
- `generated_suvm.mlir`：生成并交给 npuir-opt 校验的 SUVM MLIR。
- `phase.txt`：最后进入的阶段，06 成功后为 `validated`。

`-s` 关闭 pytest 输出捕获；`SUNMMIO_TEST_PRINT=1` 打印 MLIR 和 npuir-opt 命令。
不设 PRINT 也会保存上述快照。pytest 每次重建 basetemp，需保留多轮结果时使用不同目录。

`SUNMMIO_TEST_PRINT` 和 `SUNMMIO_TEST_LOG_IR` 默认关闭，可在运行时通过环境变量开启。
`SUNMMIO_TEST_LOG_IR=1` 保存 `.kernel.log`、`.tir.log`、`.mlir.log`；
默认目录是 `testing/python/sunmmio/codegen/_debug/<测试文件名>/`，
可通过 `SUNMMIO_TEST_LOG_DIR=<目录>` 覆盖根目录。这些日志与上面的 pytest 快照同时保留。
01～06 也支持通过 Python 模块运行。例如下面的命令会额外保存 IR 日志。独立示例 07、08 的运行方式见各自小节。

```bash
SUNMMIO_TEST_LOG_IR=1 python -m \
  testing.python.sunmmio.inter_rank.kernel.test_dist_kernel_01_allgather_gemm_opt_validate -q
```

直接调用 `codegen_sunmmio_suvm_mlir` 时，落盘还需指定 `log_case_name`；仅设置环境变量
不会为缺少 case 名的调用自动保存文件。`validate_sunmmio_codegen_with_npuir_opt` 已接好
kernel、最终 TIR、MLIR 三类日志，适用于使用该通用入口的 codegen 测试。

### 查看关键 pass 的 TIR

使用已有 `inter_rank/lowering.py` 调试入口，不重复执行手工 pass 序列。例如在 Python 中运行：

```python
from testing.python.sunmmio.inter_rank.kernel.test_dist_kernel_06_moe_dispatch_combine_opt_validate import (
    moe_dispatch_combine_sender_wait_any_kernel_factory,
)
from testing.python.sunmmio.inter_rank.lowering import lower_and_print_device_tir
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir

result = lower_and_print_device_tir(
    moe_dispatch_combine_sender_wait_any_kernel_factory.get_tir(world_size=2),
    print_after_passes=(
        "tl.LowerDistCommunication",
        "tl.LowerDistSync",
        "tl.InjectSunmmioSync",
    ),
    print_pass_pipeline=True,
)
mlir = codegen_sunmmio_suvm_mlir(result.device_mod, print_ir=True)
```

按顺序可查看通信展开、expected/pending 更新展开、同步插入后的 TIR，随后显示最终
device TIR 和 MLIR。需要布局完整 metadata 时增加 `show_meta=True`；需要写文件时给
`lower_and_print_device_tir` 传入 `file=<已打开的文件>`。MLIR 保存可使用
`codegen_sunmmio_suvm_mlir(..., log_ir=True, log_case_name="sender_2", log_dir="build/key-ir")`。

## 01. AllGather-GEMM：QKV 投影

[编译测试](test_dist_kernel_01_allgather_gemm_opt_validate.py)

用于 token 分布在不同 Rank、QKV 权重按输出通道切分的场景。每个 Rank 收集输入 token，
计算自己负责的 QKV 输出；Rank 内由多个 core 协作完成矩阵乘法。

| 版本 | 特点 | 适用场景 |
| --- | --- | --- |
| Direct chunked | 分块直传，两个缓冲交替使用；确认数据已消费后复用，使通信与 GEMM 重叠 | 输入较大，希望按块推进，并限制输入缓冲占用 |
| Ring | 只向相邻 Rank 转发；计算当前来源的数据时，发送该分片并等待下一份 | 希望通信对象固定，采用逐轮转发与计算重叠 |

## 02. GEMM-ReduceScatter：分片矩阵乘法与归约

[编译测试](test_dist_kernel_02_gemm_reduce_scatter_opt_validate.py)

用于矩阵乘法的归约维度 K 分布在不同 Rank 的场景，例如张量并行的输出投影。
各 Rank 计算局部贡献，交换并累加后，每个 Rank 只保留自己负责的 token 输出。

| 版本 | 特点 | 适用场景 |
| --- | --- | --- |
| Direct | 各目的端和来源保留独立缓冲；算完即发送，接收端按到达顺序累加 | 缓冲较充足，希望减少等待特定来源的阻塞 |
| Direct dual-slot | 两组收发缓冲轮换，收到消费确认后复用 | 缓冲较紧，愿意用额外同步换取较小的缓冲占用 |
| Ring | 局部结果沿相邻 Rank 逐轮累加、转发，与下一份计算重叠 | 偏好固定邻居通信、能够按统一轮次推进 |

## 03. AllGather-MoE GroupGEMM：TP MoE 上投影

[编译测试](test_dist_kernel_03_allgather_moe_opt_validate.py)

用于专家权重按计算维度拆到多个 Rank 的张量并行（TP）MoE。
收集 token 及其 expert 编号后，按 expert 分组计算上投影，得到扩展后的中间特征。

当前版本 `allgather_moe_gemm_summa` 优先处理本地 token，随后按统一来源顺序处理远端数据，
让各 core 的矩阵分块交换保持一致。适合观察 Rank 通信与核间协作计算的衔接。
输出为 BF16，可直接衔接 04 的输入布局。

## 04. MoE GroupGEMM-ReduceScatter：TP MoE 下投影

[编译测试](test_dist_kernel_04_moe_reduce_scatter_opt_validate.py)

用于 TP MoE 的下投影：将中间特征映射回 hidden 维度，并把各 Rank 的局部贡献归约到
对应 token 所在的 Rank，与 03 配套组成专家的两段投影。

当前版本 `moe_gemm_reduce_scatter_summa` 按 32-token 块计算并直传，利用 `wait_any`
按来源到达顺序归约。各块保留独立接收位置，适合缓冲允许、希望分块重叠计算与通信的场景。
03、04 当前均采用固定 expert 路由、top-k=1 和单位路由权重。

## 05. FlashDecode-AllGather-Combine：分布式解码注意力

[编译测试](test_dist_kernel_05_flash_decode_allgather_opt_validate.py)

用于 KV 序列分布在多个 Rank 的 GQA 解码。每个 Rank 计算局部 attention 结果，
再交换 softmax 统计量和局部输出，合并得到完整结果。

当前版本 `flash_decode_allgather_overlap_meta_wait_any` 流水读取本地 KV，按 head group
推进计算与发送；将 maximum/denominator 合并传输，并按来源到达顺序做稳定的 FP32 合并。
适合研究长 KV 序列下的计算流水与跨 Rank 合并重叠。

## 06. Low-Latency Dispatch/Combine：EP MoE 分发与回收

[编译测试](test_dist_kernel_06_moe_dispatch_combine_opt_validate.py)

用于专家分布在不同 Rank 的专家并行（EP）MoE：将 token 发往目标 expert，处理后返回，
再按路由权重回填到原 token。重点是 expert 就绪检测和分发、回收阶段的通信组织。

| 版本 | 特点 | 适用场景 |
| --- | --- | --- |
| Expert INC | 每个 expert 的分发、返回各有独立 INC signal，按活跃 sender 数等待 | 本地 expert 较少；当前支持最多 3 个 |
| Batched INC | 每批 7 个 expert，阶段 barrier 保护缓冲与 signal 复用；使用 8 个 INC，count 另用独立 signals | expert 较多，希望固定 INC 和 payload 缓冲的占用，能接受分批同步 |
| Sender wait-any | 每个 sender 一个 VALUE/MEMORY signal，固定 expert 顺序，按来源到达顺序处理 | 不希望 signal 数量随 expert 数增长，且希望逐来源处理就绪数据 |

输入需预先按 expert 和目标 Rank 打包。当前使用 identity compute 代替专家 MLP；
非零 count 发送固定容量，零 count 跳过，用于验证通信数据通路。

路由索引、路由权重和发送计数使用 1024 字节对齐的行主序布局。当前每个核负责 32 个路由条目，
每行实际占用 256 个 32 位元素。调用方需按分片后的行距准备数据，专家数量和路由容量保持原值。
编译测试还会执行 SUVM 到 LLVM 的 lowering，以检查 DRAM 拷贝和 ODMA 同步。

## 07. 用 try_wait_any 回收就绪成员

[独立通信 Kernel](test_dist_kernel_07_try_wait_any_opt_validate.py) 让每个 Rank 向下一个 Rank 发送数据，从上一个 Rank 接收。每个核使用三个槽，每槽一行 256 个 `int32`。第一、三轮使用槽 2 和槽 0，第二轮全部为空，三轮共用同一组计数器。

| 观察点 | 第一、三轮的预期结果 |
| --- | --- |
| 屏障前先查询，所有 Rank 都还未发包 | 返回 `-1`，状态不变 |
| 只发槽 2，用 `wait_signal(expected_delta=0)` 确认该槽已达到当前累计目标 | `try_wait_any` 返回 2 并消费它 |
| 第二个屏障前再查一次，此时槽 0 尚未发送 | 返回 `-1`，槽 2 不会再次被选中 |
| 发送槽 0，在 `has_pending` 成立时调用 `wait_any` | 返回 0 |
| 再次查询空集合 | 返回 `-1` |

每轮的 `Trace` 行首依次保存上面五项和收到的两份数据的首元素。第二轮跳过阻塞等待，七个位置都保留 `-1`。屏障和单槽等待用于固定测试时序，普通查询无需这两步。

从仓库根目录运行下列命令可核对 CPU 参考结果，并生成设备 TIR、SUVM MLIR 和 ELF。将 `--world-size` 改为 2 可测试双 Rank。省略 `--elf` 时只需编译到 SUVM 并通过 A4E 校验。命令不启动模拟器。

```bash
python -m testing.python.sunmmio.inter_rank.kernel.test_dist_kernel_07_try_wait_any_opt_validate \
    --world-size 4 --output build/try-wait-any-r4 --elf
```

## 08. 用 test_signal 查询指定槽

[独立通信 Kernel](test_dist_kernel_08_test_signal_opt_validate.py) 中，每个 Rank 向下一个 Rank 发送两个包，从上一个 Rank 接收两个包。每核在 RSRAM 中为每个槽留出 32 个 `int32`，每槽一个手动管理的 INC 信号。发送端先将槽 1 入队，再将槽 0 入队，一次提交。

接收端按槽 0、1 的顺序扫描两遍。每次只检查尚未消费的槽。[`test_signal`](../README.md#查询一个指定的信号) 未命中时继续扫描，命中后用同一增量调用 `wait_signal`，读取包的首元素并标记已消费。两遍后仍未收到的包由最后的阻塞等待收齐。轮末屏障保证所有 Rank 都已读完，下一轮可以覆盖原槽。每轮重置消费标记，累计等待目标跨轮保留。

下表给出一组注入 SUVM 控制流的观测值。两个槽每轮各等一份通知。

| 轮次与目标 | 第一遍扫描 | 第二遍扫描 | 最后还要等谁 |
| --- | --- | --- | --- |
| 第一轮，目标 1 | 槽 0 读到 0，槽 1 读到 1 并消费 | 只查槽 0，读到 1 并消费 | 无 |
| 第二轮，目标 2 | 两槽都读到 1，仍是上一轮的计数 | 槽 0 仍为 1，槽 1 读到 2 并消费 | 槽 0 的目标 2 |

另一个用例让两个槽在每轮首次查询时都已到齐，检查第二遍不会重复消费。测试对每个 Rank 解释生成的 SUVM，核对发送描述符、查询顺序和等待目标。轨迹中的信号值由测试提供，未执行实际数据传输或设备计时。

从仓库根目录运行下列命令可生成设备 TIR、SUVM MLIR 和 ELF。将 `--world-size` 改为 2 可验证双 Rank。省略 `--elf` 仍执行 A4E 校验和两组轨迹检查。

```bash
python -m testing.python.sunmmio.inter_rank.kernel.test_dist_kernel_08_test_signal_opt_validate \
    --world-size 4 --output build/test-signal-r4 --elf
```
