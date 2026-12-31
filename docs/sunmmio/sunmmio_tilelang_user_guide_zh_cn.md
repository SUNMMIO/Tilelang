# SunMMIO TileLang 用户指南

[English](sunmmio_tilelang_user_guide.md) | [快速入门](sunmmio_tilelang_getting_started_zh_cn.md)

BF16 偶数/奇数位置抽取接口 `T.pack_even` / `T.pack_odd`、布局限制及 lowering 见 [lane packing](lane_packing.md)。
`T.slide_up` / `T.slide_down` 的移动距离、跨向量块语义和前缀和用法见[逻辑 buffer slide](buffer_slides.md)。

本文面向已经熟悉基础 TileLang、但需要在 SunMMIO 目标上编写、迁移或调试 kernel 的用户。重点说明用户在前端编程时需要理解的硬件结构、编程模型、前端函数和常见写法。

文档里的硬件名称使用 `SunMMIO`，TileLang target 使用规范的小写字符串 `sunmmio`；target 解析器仍兼容 `Sunmmio`。

## 1. 硬件结构特点

### 1.1 架构总览

SunMMIO NPU 的核心硬件特征可以概括为：多核 2D mesh、每 core 独立 DRAM、分层片上 SRAM、多类硬件引擎。

SunMMIO 采用 core-level 的执行组织。每个 core 拥有自己的计算、搬运和片上存储资源，core 之间通过二维 mesh 互联。用户编写 kernel 时通常需要显式考虑当前 core 负责哪一块数据，以及需要和哪些相邻或同组 core 交换数据。

硬件上数据流是显式的：数据需要进入对应 SRAM 区域，再由 ODMA、Tensor Core、Vector Core、HLink/VLink 等不同硬件单元消费或转移。因此，SunMMIO 程序通常围绕数据分布、数据搬运、局部计算和核间通讯来组织。

### 1.2 2D Mesh Core

SunMMIO 由多个 core 组成二维 mesh。当前默认设备配置为 `(4, 4)`，即 4 行、4 列，共 16 个 core。

mesh 有明确的 row / column 方向。横向方向连接同一行内的 core，纵向方向连接同一列内的 core。全 mesh 范围的数据移动通常需要横向与纵向链路组合完成。

core 可以用二维坐标 `(row, col)` 表示，也可以线性化为 id：

```text
core_id = row * ncol + col
```

这个坐标体系是数据分布和核间通讯的基础。

### 1.3 每 Core 的计算与搬运引擎

每个 core 内部有多类可并行工作的硬件单元：

- Tensor Core：面向 GEMM / MMA。
- Vector Core：面向 tile 内逐元素算术、比较、类型转换、fill/clear、局部归约等批量处理。
- ODMA：负责本 core DRAM 与片上 SRAM 之间的块级数据搬运。
- HLink / VLink：负责 core 间横向/纵向核间通讯。

这些引擎是独立硬件资源，可以并行工作。用户在组织 kernel 时，需要理解计算、搬运和核间通讯可以形成重叠执行空间。

### 1.4 每 Core DRAM 与 SRAM Scope

SunMMIO 的存储层次包含每个 core 配套的 DRAM 和 core 内 SRAM。每个 core 的 DRAM 主要承载该 core 负责的输入 shard、输出 shard 以及片上 SRAM 之外需要保存的数据。

相比片上 SRAM，DRAM 容量更大，但访问延迟更高，带宽也更容易成为瓶颈。片上 SRAM 离计算单元更近，容量有限，适合承载 tile / block 级计算所需的数据。

典型数据流是：每个 core 从自己的 DRAM 搬入某个片上 SRAM 区域，由 Tensor Core、Vector Core 或核间通讯链路消费；计算或核间通讯产生的结果再经由片上 SRAM 写回该 core 的 DRAM。

SunMMIO 的片上 SRAM 按用途分成不同 scope：

- `shared.asram`：主要服务 Tensor Core 的左操作数数据通路。
- `shared.wsram`：主要服务 Tensor Core 的右操作数数据通路。
- `shared.rsram`：承载 Tensor Core 的结果操作数、Tensor Core 输出结果和 Vector Core 数据处理，同时承担 DRAM、Tensor Core 结果和 Vector Core 结果之间的数据交换中枢。

不同 SRAM 区域对应不同硬件数据路径。某个硬件单元能否直接消费一块数据，取决于数据当前所在的 SRAM 区域。

### 1.5 Tensor Core / MMA

Tensor Core 是 core 内面向矩阵乘/矩阵累加的计算单元。它通过固定的片上 SRAM 路径获取矩阵数据。

在 Tensor Core 的 MMA 数据通路中：

- `ASRAM` 为 Tensor Core 提供左操作数。
- `WSRAM` 为 Tensor Core 提供右操作数。
- `RSRAM` 通常承载结果操作数以及 Tensor Core 输出结果，并作为后续 Vector Core 处理、核间通讯或写回 DRAM 的中转区域。结果操作数承担 GEMM / MMA 的累加和输出角色。

ASRAM、WSRAM、RSRAM 的区分既是 TileLang scope，也对应 Tensor Core 的硬件数据路径。

### 1.6 ODMA 与块级数据搬运

ODMA 是每个 core 内负责本 core DRAM 与片上 SRAM 之间块级数据搬运的硬件单元。它服务的是本 core 的 DRAM 访问路径，主要完成“片外 DRAM shard 与片上 SRAM buffer/region 之间”的数据移动。

在典型 kernel 中，ODMA 负责把输入 shard 从本 core DRAM 搬入片上 SRAM，也负责把片上计算得到的输出 region 写回本 core DRAM。常见方向包括 DRAM 到 RSRAM、DRAM 到 ASRAM/WSRAM，以及 RSRAM 到 DRAM。具体可用路径受 SRAM scope 和硬件数据通路约束，用户在编写 copy 时需要让目标 SRAM 区域匹配后续消费者。

ODMA 独立于 Tensor Core、Vector Core 和 HLink/VLink。一个 core 内可以形成“搬运、计算、核间通讯”并行工作的执行形态：ODMA 准备下一块数据时，Tensor Core 可以消费已经准备好的矩阵 tile，Vector Core 可以处理片上中间结果，HLink/VLink 可以在 core 间传递片上 buffer。用户层面需要明确数据当前位于 DRAM 还是某个 SRAM scope，以及该数据下一步会被哪个硬件单元消费。

### 1.7 Tile 执行粒度与 Vector Core

SunMMIO 的局部计算和访存常以 tile 为基本组织单位。tile 是一块具有明确形状、对齐和访问方向的数据区域，既影响片上 SRAM 中的数据组织，也影响 Vector Core 处理数据的方式。

Vector Core 是 core 内面向 tile 级数据处理的计算单元。它适合处理 tile 内的算术、比较、类型转换、fill/clear、mask 处理、局部归约以及 GEMM 后处理等操作。例如 bias 加法、scale、clamp、局部 reduce、softmax 中的部分片上处理，都属于 Vector Core 适合承载的计算形态。

Vector Core 通常围绕 RSRAM 中的数据工作。Tensor Core 产生的结果操作数进入 RSRAM 后，可以继续由 Vector Core 做后处理，再写回 DRAM 或参与 HLink/VLink 核间通讯。DRAM 搬入 RSRAM 的普通输入 tile，也可以直接由 Vector Core 处理。

Tile 的形状、对齐和访问方向会影响 Vector Core 的执行效率。常见高效写法会让 tile 形状贴合硬件处理宽度，并尽量让片上访问保持规则。对用户而言，选择合适的 tile shape、保持输入输出 region 对齐、避免复杂散乱访问，是写出稳定 SunMMIO kernel 的重要前提。

### 1.8 HLink / VLink 核间通讯

SunMMIO 的核间通讯通过专用链路完成：

- HLink：连接同一行内的 core，主要承载横向核间通讯。
- VLink：连接同一列内的 core，主要承载纵向核间通讯。

HLink / VLink 独立于 ODMA、Tensor Core 和 Vector Core。它们用于在 core 之间传递片上 buffer 数据，常见核间通讯形态包括 broadcast、point-to-point put、all-gather 和 all-reduce。

横向核间通讯通常沿 HLink 在同一行传播，例如把某个 core 上的分块数据广播给同一行的其他 core。纵向核间通讯通常沿 VLink 在同一列传播，例如把某个 core 上的分块数据广播给同一列的其他 core。需要覆盖整个 mesh 的核间通讯会组合横向和纵向链路，形成多阶段数据移动。

核间通讯除了数据传输本身，还涉及源 core、目标 core、核间通讯方向、接收 buffer 形状以及跨 core 可见性。用户在写程序时应明确当前数据位于哪个 core、要沿哪个方向传输，以及接收端 buffer 是否预留了足够的形状。

## 2. 编程模型

### 2.1 Kernel 执行模型概览

SunMMIO kernel 采用 SPMD（Single Program, Multiple Data）编程形式：所有 core 执行同一份 kernel 程序，输入输出数据由 `MeshTensor` 的 placement 分配到各个 core；kernel 内通过 `cid`、`row`、`col` 定位当前 core 对应的 shard，并决定片上 buffer 使用方式和核间通讯角色。用户通常不需要为每个 core 编写不同的程序分支，而是在同一份程序中用 core 坐标描述数据划分和协作方式。

SunMMIO kernel 也是 persistent kernel：一次 kernel 启动后，各个 core 常驻执行同一份程序，并在 kernel 内通过循环处理分配给自己的 tile 或 work item。已经启动的 core 会持续完成本次 kernel 覆盖的工作，直到程序执行到 kernel 结束位置。一次 kernel 启动中的所有 core 都执行结束后，整个 kernel 才一起完成退出。

在 SPMD 模型下，`MeshTensor` 描述逻辑完整 tensor 的全局形状和分布方式；进入 kernel 后，当前 core 访问的是 sharding 之后分配到该 core 的本地 shard，通常对应该 core 的 DRAM 侧数据分片。跨 core 数据依赖通过 HLink / VLink 相关接口显式表达，片上计算仍然写成当前 core 上的局部计算。

下面的简化骨架展示了 SunMMIO kernel 的典型结构，省略了边界处理和完整循环映射细节。

```python
import tilelang
import tilelang.language as T
from tilelang.layout import make_zz_layout

M, N, K = 1024, 1024, 1024
BM, BN, BK = 32, 32, 128
dtype = "float16"
accum_dtype = "float32"

A_placement = T.placement.row_shard(0)
B_placement = T.placement.col_shard(1)
C_placement = T.placement.full_shard(0, 1)
A_layout = make_zz_layout((M, K), [0, 1], (32, 32))
B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
C_layout = make_zz_layout((M, N), [0, 1], (32, 32))

A_ty = T.MeshTensor((M, K), A_placement, dtype, layout=A_layout)
B_ty = T.MeshTensor((K, N), B_placement, dtype, layout=B_layout)
C_ty = T.MeshTensor((M, N), C_placement, accum_dtype, layout=C_layout)

@tilelang.jit(target="sunmmio")
def gemm_kernel():
    @T.prim_func
    def main(A: A_ty, B: B_ty, C: C_ty):
        with T.Kernel() as _cid:
            sharded_M, sharded_K = A.local_shape
            _, sharded_N = B.local_shape

            A_shared = T.alloc_shared((BM, BK), dtype)
            B_shared = T.alloc_shared((BK, BN), dtype)
            C_shared = T.alloc_shared((BM, BN), accum_dtype)

            for bm in T.serial(T.ceildiv(sharded_M, BM)):
                for bn in T.serial(T.ceildiv(sharded_N, BN)):
                    T.clear(C_shared)
                    for bk in T.Pipelined(T.ceildiv(sharded_K, BK), num_stages=3):
                        T.copy(A[bm * BM, bk * BK], A_shared)
                        T.copy(B[bk * BK, bn * BN], B_shared)
                        T.gemm(A_shared, B_shared, C_shared)

                    T.copy(C_shared, C[bm * BM, bn * BN])

    return main
```

SunMMIO 的编程模型可以概括为：

1. 用 `target="sunmmio"` 选择目标。
2. 用 `MeshTensor`、placement 和 layout 描述逻辑 tensor 如何分布到 2D mesh 以及如何在 DRAM 中组织。
3. 用 `T.Kernel()`（等价于 `T.Kernel(T.mesh_ncores())`）在符号化目标 mesh 上启动；只有算法需要显式坐标时才映射 `cid -> (row, col)`。
4. 每个 core 从 sharding 分配给自己的 DRAM shard 搬入片上 SRAM。
5. 需要跨 core 数据时，用 HLink / VLink 对应的核间通讯接口组织 broadcast、put、all-gather 或 all-reduce。
6. 用 `T.gemm`、`T.Tiles`、`T.reduce*` 等接口表达片上计算。
7. 将本 core 负责的结果写回 MeshTensor shard。

### 2.2 Target 设置

设置 target 的目的是告诉 TileLang 当前 kernel 要按照 SunMMIO 的硬件结构和目标规则处理。它会影响 device mesh 配置、memory scope 解释、layout 选择、数据搬运、核间通讯和 GEMM 等目标相关语义。

推荐使用：

```python
kernel = tilelang.compile(func, target="sunmmio")
```

或：

```python
@tilelang.jit(target="sunmmio")
def kernel_factory(*args, **kwargs):
    ...
```

当前 `auto` 不会自动探测 SunMMIO，因此建议始终显式指定 target。

### 2.3 Kernel 启动模型

SunMMIO kernel 在目标的符号化 mesh 上启动。`T.Kernel()` 默认使用 `T.mesh_ncores()` 作为 extent，循环变量 `cid` 是当前 core 的线性 id。显式整数 extent 可能与编译 target 绑定的 mesh 不一致，因此当前实现会拒绝这种写法。

```python
with T.Kernel() as cid:
    row = cid // T.mesh_ncols()
    col = cid % T.mesh_ncols()
    ...
```

显式等价写法是 `T.Kernel(T.mesh_ncores())`。SunMMIO 不使用 thread extent，因此不要设置 `threads`。

用户通常需要用 `cid`、`row`、`col` 决定当前 core 负责哪一块数据，以及核间通讯时当前 core 处于哪一行或哪一列。

从执行语义上看，`T.Kernel()` 启动的是一组同时参与同一 kernel 的 persistent core 实例。每个 core 在一次 kernel 启动内持续执行，通常通过循环处理本 core 被分配到的多个 tile 或 work item。即使某些 core 在某个阶段没有实际计算任务，也应按照同一份程序走到 kernel 结束位置；整个 kernel 的完成以所有参与 core 都执行结束为准。

### 2.4 MeshTensor 与 Placement

`T.MeshTensor` 是 SunMMIO 多 core 输入/输出的主要抽象。它写在函数参数位置，用来描述一个逻辑完整 tensor 如何分布到 2D mesh 上；进入 kernel 后，每个 core 看到的是 sharding 之后分配到该 core 的本地 shard。

```python
A: T.MeshTensor(
    (M, K),
    T.placement.full_shard(0, 1),
    dtype,
)
```

`MeshTensor` 需要用户明确给出逻辑全局 shape、placement 和 dtype；device mesh config 可以显式传入，也可以省略并使用目标的符号化 mesh。`layout` 参数通常也可以省略：普通 dtype 的 rank-1 tensor 默认使用 1024-byte 对齐的 row-major，rank >= 2 tensor 默认在最后两维使用 32x32 分块的 ZZ；MX dtype 的 rank >= 2 tensor 默认使用 MXZZ，rank 1 不受支持。这里的 `global` 是 TileLang 对 DRAM 侧 tensor 的 scope 命名，对应当前 core 的 DRAM 侧 shard。

Placement API 与 torch-sunmmio 使用相同的术语和调用形式。`T.placement` 提供五个构造函数，每个函数都返回不可变的 `PlacementSpec`：

```python
full = T.placement.full_shard(row_dim=0, col_dim=1)
by_row = T.placement.row_shard(dim=0)
by_col = T.placement.col_shard(dim=1)
replicated = T.placement.replicated()
across_mesh = T.placement.mesh_as_line(dim=0)
```

`full_shard(0, 1)` 表示 mesh row 轴按 `nrows` 切分 tensor 第 0 维，mesh col 轴按 `ncols` 切分第 1 维。row 和 col 具有物理含义，因此 `full_shard(0, 1)` 与 `full_shard(1, 0)` 不等价。对于矩阵类 kernel，通常需要让 placement 和算法的数据流一致：例如按 M 维分布输出行、按 N 维分布输出列，或者在 K 维上配合 `all_gather` 收集计算所需分块。

`mesh_as_line(0)` 将 2D mesh 按 row-major 顺序视为一条线，并把 tensor 第 0 维按 `nrows * ncols` 切分；core 的 shard index 为 `row * ncols + col`。非整除 shape 的本地 slot 使用向上取整，靠后的 core 可能具有较短的有效 extent；kernel 不应假设每个 core 的有效数据完全等长。

为了兼容已有程序，旧的 `T.MeshShardingPolicy` 和 `T.MeshReplicationType` 仍然可用，但新代码应优先使用 `T.placement`：

| 旧 API | 等价的新 API |
|---|---|
| `T.MeshShardingPolicy(y=a, x=b)` | `T.placement.full_shard(a, b)` |
| `T.MeshShardingPolicy(y=a, replicate=T.MeshReplicationType.ROW)` | `T.placement.row_shard(a)` |
| `T.MeshShardingPolicy(x=b, replicate=T.MeshReplicationType.COLUMN)` | `T.placement.col_shard(b)` |
| `T.MeshShardingPolicy(replicate=T.MeshReplicationType.ALL)` | `T.placement.replicated()` |
| `T.MeshShardingPolicy(cross_mesh_dim=d)` | `T.placement.mesh_as_line(d)` |

`full_shard(a, a)` 仍然保留 row 和 col 两个 mesh 轴的物理含义：先按 row 切分，再在每个 row shard 内按 col 切分，因此与旧 `MeshShardingPolicy(y=a, x=a)` 的行为一致。它不同于 `mesh_as_line(a)`；后者才会按 row-major 线性 core id 将 mesh 视为一条线。

旧的 `sharding_policy=` 关键字也继续作为 `placement=` 的别名支持；同一次调用不能同时指定两者。

### 2.5 Layout

Layout 描述 tensor 或 buffer 在内存中的组织方式。它和 sharding 是两个不同层面的概念：sharding 决定完整 tensor 分到哪个 core，layout 决定每个 shard 内部如何排布。

高级场景可用的 layout 构造包括：

```python
from tilelang.layout import (
    make_row_major,
    make_zz_layout,
    make_nz_layout,
    make_zzz_layout,
    make_zzn_layout,
)
```

如果 `MeshTensor` 不显式传 `layout`，当前实现会按 rank 和 dtype 分别为 global shape 与 shard shape 构造默认 layout：普通 dtype 的 rank 1 使用 1024-byte 对齐的 row-major，rank >= 2 使用最后两维为 32x32 分块的 ZZ；MX dtype 的 rank >= 2 使用 MXZZ，rank 1 不受支持。GEMM、块级搬运和核间 gather 等场景下，用户通常不需要手动声明 layout。

mesh 维度解析后，对于普通、按字节存储 dtype 的静态连续 rank-1 DRAM shard，若本地有效数据不足 1024 字节，编译器会使其物理覆盖至少达到 1024 字节；全局 tensor 显式指定 compact row-major 时也适用。逻辑 shape 和有效元素数不变。如果因此调整了用户显式声明后派生的 shard 布局，编译器会输出包含 buffer 名称、逻辑长度及调整前后覆盖字节数的 warning；host 必须提供对应的每核 padding。例如 BF16 `[1536]` 沿四个 mesh 列分片，每核仍有 384 个有效元素，但使用 512 元素（1024 字节）的物理覆盖。更大的显式布局、带 stride 的 view，以及非 MeshTensor 的原始 buffer 不由此规则改写。

对相同 shape 的完整 DRAM↔RSRAM buffer copy，布局推导会将带 padding 的 rank-1 row-major 覆盖传播到没有冲突约束的 RSRAM buffer，避免仅因 padding 不一致触发布局转换。普通 RSRAM 对齐要求仍为 64 字节；采用更强的 1024 字节覆盖是为了配合 DRAM 搬运。归约输出与写回等非 strict 的一维 row-major 布局请求若仅覆盖长度不同，可保留更大的覆盖范围。显式或 strict 的 SRAM 布局不被覆盖；padding 也不会成为有效计算或归约输入。同一个 RSRAM buffer 用于输入和输出拷贝时，两端 DRAM shard 需要兼容的物理覆盖。例如，144 个 FP32 元素的输入覆盖 1024 字节、输出覆盖 2048 字节时，当前后端无法生成所需的一维布局转换。

显式 layout 主要用于高级场景，例如需要与外部固定数据格式对接、复现已有 layout、或调试 layout 相关问题。此时可以手动构造 layout：

```python
A_layout = make_zz_layout((M, K), [0, 1], (32, 32))
B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
C_layout = make_zz_layout((M, N), [0, 1], (32, 32))
```

### 2.6 TileView

TileView 描述一个 buffer 如何被划分为 tile。它不描述内存物理布局，重点描述 tile loop 和 tile 内计算如何理解 buffer 的逻辑分块。

TileView 的核心信息包括：

- `buffer_shape`：原始 buffer shape。
- `tile_shape`：每个 tile 的 shape。
- `index_map`：哪些维度参与 tiling，支持负索引。

例如：

```python
from tilelang.tileview import make_tileview

T.annotate_tileview({
    A_shared: make_tileview(A_shared, [32, 32], [-2, -1]),
})
```

也可以使用简写：

```python
T.annotate_tileview({
    A_shared: ([32, 32], [-2, -1]),
})
```

对于 shape 为 `(64, 128)` 的 2D buffer，`tile_shape=(16, 32)`、`index_map=(-2, -1)` 表示按最后两个维度切 tile，逻辑 tiled shape 为 `(4, 4, 16, 32)`。

### 2.7 Copy 语义

用户通常使用 `T.copy` 表达数据搬运：

```python
T.copy(A[local_m, k * block_K], A_shared)
T.copy(C_shared, C[local_m, local_n])
```

下表中的 `DRAM` 指当前 core 的 DRAM 侧 shard。

| 路径                              | 用户语义                         |
| ------------------------------- | ---------------------------- |
| DRAM -> RSRAM                   | 从本 core DRAM shard 读取到 RSRAM |
| RSRAM -> DRAM                   | 从 RSRAM 写回本 core DRAM shard  |
| DRAM -> ASRAM/WSRAM             | 把输入搬到 Tensor Core 对应操作数区域；不支持的直接路径可由 legalization 经 RSRAM 中转 |
| RSRAM -> ASRAM/WSRAM            | 从 RSRAM 准备 Tensor Core 操作数   |
| RSRAM -> RSRAM                  | 片上 RSRAM 内部拷贝                |
| ASRAM/WSRAM -> DRAM             | 不支持                          |
| ASRAM <-> WSRAM                 | 不支持                          |
| ASRAM -> ASRAM / WSRAM -> WSRAM | 不支持                          |

`T.copy` 可以接受完整 buffer，也可以接受切片或 region。用户应尽量让源、目标 shape 对齐，并让目标 scope 符合后续计算单元的需求：左操作数进入 ASRAM，右操作数进入 WSRAM，结果操作数和多数中间结果放 RSRAM。

DMA 和 link 搬运要求源、目标 dtype 一致。改变 dtype 的 copy 只在 RSRAM 到 RSRAM 的 Tile 路径上受支持；先在 RSRAM 中完成暂存和转换，再搬到其他 SRAM scope。

### 2.8 T.Tiles

`T.Tiles` 用来表达 tile-level 循环，适合对片上 buffer 做 tile 内逐元素算术、fill/clear、局部 reduce 等操作。

推荐写法：

```python
for i, j in T.Tiles([block_M, block_N], parallel=True):
    C_shared[i, j] = C_shared[i, j] + Bias_shared[i, j]
```

兼容写法：

```python
for i, j in T.Tiles(C_shared, parallel=True):
    C_shared[i, j] = C_shared[i, j] + Bias_shared[i, j]
```

`parallel=True` 表示不同 tile 迭代之间没有 loop-carried dependency。若循环内存在累加、归约或跨迭代依赖，应使用更明确的 reduce 写法，或避免把该循环标成并行。复杂访问模式建议配合 `T.annotate_tileview` 使用。

调优时先记录推断结果，再优先尝试较大的合法 tile，提高 Vector Core 寄存器利用率。混合精度示例和小尺寸限制见 [Tile Loop 调优](#35-tile-loop)。

使用约束：

- 不支持嵌套 `T.Tiles`。
- scope 内需要有可分析的 buffer access。
- access pattern 需要能绑定到可行的 1D 或 2D TileView。
- 隐式 reduction 不支持，reduction 应使用显式 reduce 或 `T.comm.all_reduce`。

### 2.9 核间通讯语义

核间通讯接口用于在 2D core mesh 上交换片上 buffer 数据。核间通讯方向支持：

```text
horizontal / h
vertical   / v
all        / a
```

core 可以用线性 id，也可以用 `(row, col)` 坐标表示。一般来说，沿行方向交换数据使用 `horizontal`，沿列方向交换数据使用 `vertical`，跨全 mesh 的 collective 使用 `all`。

常用接口：

```python
T.comm.broadcast(A_shared, B_shared, src_core=(0, 0), direction="horizontal")
T.comm.put(A_shared, B_shared, src_core=(1, 2), dst_core=(2, 3))
T.comm.all_gather(A_local, A_gathered, direction="horizontal", axis=-1)
T.comm.all_reduce(A_shared, Out_shared, "sum", direction="all")
```

选择接口时可以按语义判断：

- `broadcast`：一个源 core 向某个方向上的多个 core 发送相同数据。
- `put`：一个源 core 向一个目标 core 发送数据。
- `all_gather`：多个 core 各自贡献一段数据，并在接收 buffer 中拼接。
- `all_reduce`：对多个 core 上相同位置的元素做 reduce。它保留完整的本地 shape，不会归约本地 tensor 的某个维度。

`all_gather` 的 recv shape 需要与 direction 和 axis 匹配：

- `axis=None`：recv shape 为 `[K, *send_shape]`。
- `axis=0`：沿第 0 维拼接。
- `axis=-1`：沿最后一维拼接。

当前 `axis` 只支持 `0` 或 `-1`。其中 K 是参与 gather 的 core 数：horizontal 为 `ncols`，vertical 为 `nrows`，all 为 `nrows * ncols`。

### 2.10 GEMM

SunMMIO 下 `T.gemm` 表达 Tensor Core GEMM / MMA 计算。左操作数、右操作数和结果操作数在硬件上分别对应 ASRAM、WSRAM、RSRAM 路径；编译器可以根据 `T.gemm(A, B, C)` 中的参数角色推断合适的 SRAM scope。

下面的写法用于说明三类数据在硬件上的对应关系；实际 kernel 中可以先使用普通 shared buffer，让编译器完成 scope 推断：

```python
A_shared = T.alloc_shared((block_M, block_K), dtype, scope="shared.asram")
B_shared = T.alloc_shared((block_K, block_N), dtype, scope="shared.wsram")
C_shared = T.alloc_shared((block_M, block_N), accum_dtype, scope="shared.rsram")

T.gemm(A_shared, B_shared, C_shared)
```

scope 对应关系：

- 左操作数放 `shared.asram`。
- 右操作数放 `shared.wsram`。
- 结果操作数放 `shared.rsram`。

用户真正需要关注的是调用 `T.gemm` 前左右操作数数据是否已经准备好，结果操作数是否已按算法需要初始化或保留累加值。

在 MeshTensor GEMM / SUMMA 类 kernel 中，常见模式是：

1. 每个 core 从自己的 MeshTensor shard 读取局部数据。
2. 使用 `T.comm.all_gather` 在行/列方向收集完整计算所需分块。
3. 调用 `T.gemm`。
4. 将 C 的本地结果写回 MeshTensor shard。

在 SunMMIO A4E 上，GEMM v2 可以用 FP32 保存部分和，并在最后一个 K 块直接写入独立的 BF16 tile。

```python
C_fp32 = T.alloc_shared((block_M, block_N), T.float32)
D_bf16 = T.alloc_shared((block_M, block_N), T.bfloat16)

for k in T.Pipelined(num_k_blocks, num_stages=2):
    # 准备当前 K 块的 BF16 操作数。
    T.gemm(
        A_shared, B_shared, C_fp32,
        clear_accum=(k == 0),
        final_out=D_bf16,
        write_final_out=(k == num_k_blocks - 1),
    )
```

在 K 循环结束后读取 `D_bf16`。当编译器能证明只有最后一个逻辑 K 块写入 D 时，Greedy 和 ILP 都可对该模式进行流水规划。

### 2.11 Pipeline

用户一般通过 `T.Pipelined` 表达循环流水线意图：

```python
for k in T.Pipelined(T.ceildiv(sharded_K, block_K), num_stages=3):
    T.copy(...)
    T.comm.all_gather(...)
    T.gemm(...)
```

`T.Pipelined` 适合用于 K-loop 或连续 tile 处理，表示循环体中的搬运、核间通讯和计算存在流水化机会。`num_stages` 表示希望保留多少阶段的流水线空间。用户只需要保证循环体内的数据依赖语义正确，底层控制由编译器处理。

## 3. 前端函数说明

本节按类别组织用户会直接接触的前端接口。每个类别下逐个说明函数签名、参数含义和 SunMMIO 使用注意点。示例中的 `buffer` 可以是完整 buffer，也可以是切片或 region。

### 3.1 编译与设备信息

**`tilelang.compile`**

```python
tilelang.compile(func, target="sunmmio")
```

`tilelang.compile` 用于把 TileLang kernel 编译到指定目标。

- `func`：要编译的 `PrimFunc`。如果入口是带参数的 kernel factory，应使用 `tilelang.jit`。
- `target`：目标后端。SunMMIO 用户应显式写 `target="sunmmio"`，让编译流程按 SunMMIO 的 mesh、scope、layout、copy、核间通讯和 GEMM 语义处理。

**`tilelang.jit`**

```python
@tilelang.jit(target="sunmmio")
def kernel_factory(*args, **kwargs):
    ...
```

`tilelang.jit` 用于定义可 JIT 编译的 kernel factory。

- `target`：目标后端。SunMMIO kernel 建议显式写 `target="sunmmio"`。
- 被装饰的函数：通常返回一个 `@T.prim_func` 或内部 `main` 函数。

**`get_sunmmio_target_mesh_config`**

```python
from tilelang.utils.target import get_sunmmio_target_mesh_config

nrows, ncols = get_sunmmio_target_mesh_config("sunmmio")
```

`get_sunmmio_target_mesh_config()` 返回指定编译 target 中编码的具体 mesh 形状。简写 target `"sunmmio"` 当前解析为默认的 `(4, 4)`。

- `target`：可选 target 字符串或 `tvm.target.Target`。省略时优先读取当前 target context；如果没有当前 target，则使用默认 SunMMIO target。
- 返回值：`(nrows, ncols)`。
- `nrows`：mesh 的行数，对应纵向 core 数。
- `ncols`：mesh 的列数，对应横向 core 数。
- 常见用途：为 sunsim 等 host 侧调用提供具体整数。kernel 类型、启动 extent 和 buffer shape 应使用 `T.mesh_nrows()`、`T.mesh_ncols()`、`T.mesh_ncores()`，它们由同一个编译 target 负责解析。

**`driver.get_sunmmio_device_properties`**

```python
props = driver.get_sunmmio_device_properties()
```

`get_sunmmio_device_properties()` 返回仓库当前静态定义的 A4E 每 core 存储描述，尚不会查询 runtime device。mesh 不属于这个对象；mesh 统一由编译 target 描述。

- `device_id`：可选 device 索引，当前未使用，默认值为 `0`。
- 返回值：`SunmmioDeviceProperties`，包含 `RsramPerCore`、`WSRAMperCore` 和 `ASRAMPerCore` 字段。
- 常见用途：host 侧检查；不要把这些值当作 runtime capability query。

### 3.2 MeshTensor、Placement 与 Layout

**`T.placement` / `PlacementSpec`**

```python
full = T.placement.full_shard(row_dim, col_dim)
by_row = T.placement.row_shard(dim)
by_col = T.placement.col_shard(dim)
replicated = T.placement.replicated()
across_mesh = T.placement.mesh_as_line(dim)
```

这些构造函数返回 `PlacementSpec`，可以直接传给 `T.MeshTensor`。`T.MeshTensor` 不接受裸列表形式的 placement。

- `full_shard(row_dim, col_dim)`：row 和 col 两个 mesh 轴分别切分指定的 tensor 维度。
- `row_shard(dim)`：仅 row 轴切分，col 轴复制。
- `col_shard(dim)`：row 轴复制，仅 col 轴切分。
- `replicated()`：两个 mesh 轴都复制。
- `mesh_as_line(dim)`：把 2D mesh 按 row-major 顺序线性化，并沿整个 mesh 切分指定维度。

`row_dim`、`col_dim` 和 `dim` 都是从 0 开始的 tensor 维度索引。传入 `T.MeshTensor` 后会根据 tensor rank 进行范围检查。

**`T.MeshTensor`**

```python
# 推荐的符号化 mesh 写法
T.MeshTensor(shape, placement, dtype="float32", layout=None)

# 具体 mesh 特化写法
T.MeshTensor(shape, placement, (nrows, ncols), dtype="float32", layout=None)
```

`MeshTensor` 用在 kernel 函数参数处，声明一个分布在 SunMMIO mesh 上的输入或输出 tensor。

- `shape`：逻辑完整 shape，例如 `(M, K)`。这是用户视角下的全局 tensor shape。
- `placement`：由 `T.placement` 构造的 `PlacementSpec`，描述全局 tensor 如何切分或复制到各个 core。
- `device_mesh_config`：形如 `(nrows, ncols)`。普通 kernel 应省略它并使用符号化目标 mesh；只有需要把 tensor 类型特化到某一 mesh 时才传入具体 tuple。
- `dtype`：元素类型，例如 `"float16"`、`"bfloat16"`、`"float32"`。
- `layout`：DRAM 中的全局数据布局。省略时，普通 dtype 的 rank 1 默认使用 1024-byte 对齐的 row-major，rank >= 2 默认使用 ZZ；MX dtype 的 rank >= 2 默认使用 MXZZ，rank 1 不受支持。用户通常不需要手动传入该参数。

进入 kernel 后，`MeshTensor` 参数对应当前 core 可见的本地 shard。使用 `A.global_shape` 查询逻辑完整 shape，使用 `A.local_shape` 查询统一分配的本地 slot shape，使用 `A.get_local_extent()` 查询当前 core 的有效 extent。

**`make_row_major`**

```python
from tilelang.layout import make_row_major

layout = make_row_major(shape)
```

`make_row_major` 构造 row-major layout。

- `shape`：tensor 的逻辑 shape。
- 返回值：可传给 `T.MeshTensor(..., layout=layout)` 或 `T.annotate_layout` 的 layout 对象。
- 常见用途：高级场景下需要显式表达 row-major，或调试 layout 相关问题。普通 kernel 通常依赖按 rank 和 dtype 选择的默认 layout。

**`make_zz_layout`**

```python
from tilelang.layout import make_zz_layout

layout = make_zz_layout(shape_or_buffer, axes=None, block_shape=(32, 32))
```

`make_zz_layout` 构造块级 ZZ layout。普通 GEMM 或块级访存通常由编译器推断或派生所需布局；该函数主要用于外部固定格式对接、复现已有 layout 或调试。

- `shape_or_buffer`：可以是 shape，也可以是 buffer、buffer load 或 buffer region。
- `axes`：参与分块布局的维度。省略时默认使用最后两个维度；因此 rank 至少为 2。
- `block_shape`：每个布局 block 的形状，常见值为 `(32, 32)`。
- 返回值：layout 对象。

显式构造示例：

```python
A_layout = make_zz_layout((M, K), [0, 1], (32, 32))
B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
C_layout = make_zz_layout((M, N), [0, 1], (32, 32))
```

**`make_nz_layout`**

```python
from tilelang.layout import make_nz_layout

layout = make_nz_layout(shape, axes, block_shape)
```

`make_nz_layout` 构造 NZ layout。

- `shape`：tensor 的逻辑 shape。
- `axes`：参与布局变换的维度。
- `block_shape`：分块形状。
- 返回值：layout 对象。
- 常见用途：需要特定矩阵操作数格式时显式指定。

**`make_zzz_layout`**

```python
from tilelang.layout import make_zzz_layout

layout = make_zzz_layout(shape, axes, block_shape, cluster_shape)
```

`make_zzz_layout` 构造带 cluster 组织的 ZZZ layout。

- `shape`：tensor 的逻辑 shape。
- `axes`：参与布局变换的维度。
- `block_shape`：每个 block 的形状。
- `cluster_shape`：cluster 级组织形状。
- 返回值：layout 对象。

**`make_zzn_layout`**

```python
from tilelang.layout import make_zzn_layout

layout = make_zzn_layout(shape, axes, block_shape, cluster_shape)
```

`make_zzn_layout` 构造带 cluster 组织的 ZZN layout。

- `shape`：tensor 的逻辑 shape。
- `axes`：参与布局变换的维度。
- `block_shape`：每个 block 的形状。
- `cluster_shape`：cluster 级组织形状。
- 返回值：layout 对象。

Layout 形式名称按照从最内层 block 向外层读取，与 NPU-IR 术语保持一致。
`make_zn_layout` 和 `make_nzz_layout` 仍作为 `make_nz_layout` 和
`make_zzn_layout` 的弃用兼容别名保留。

**`T.annotate_layout`**

```python
T.annotate_layout({buffer: layout})
```

`T.annotate_layout` 给 buffer 显式附加 layout，属于高级用法。

- 参数：一个 dict，key 是 buffer，value 是 layout 对象。
- `buffer`：需要标注布局的对象。
- `layout`：由 `make_row_major`、`make_zz_layout` 等函数构造。
- 常见用途：外部固定格式对接、复现已有 layout，或调试 layout 相关问题。普通 kernel 通常依赖编译器推断。

**`make_tileview`**

```python
from tilelang.tileview import make_tileview

tileview = make_tileview(buffer, tile_shape, index_map)
```

`make_tileview` 描述 buffer 如何被切成 tile，常和 `T.Tiles` 配合使用。

- `buffer`：要切分的 buffer、buffer load 或 buffer region。
- `tile_shape`：每个 tile 的形状，例如 `[16, 32]`。
- `index_map`：参与 tiling 的 buffer 维度，例如 `[-2, -1]` 表示最后两个维度。
- 返回值：TileView 对象。

SunMMIO 上常见 2D tile 的最后一维为 32，高度常取 8、16 或 32。复杂访问模式建议显式使用 TileView。

**`T.annotate_tileview`**

```python
T.annotate_tileview({buffer: make_tileview(buffer, tile_shape, index_map)})
T.annotate_tileview({buffer: (tile_shape, index_map)})
```

`T.annotate_tileview` 给 buffer 标注 TileView。

- 参数：一个 dict，key 是 buffer。
- value 可以是 `make_tileview(...)` 的返回值。
- value 也可以写成 `(tile_shape, index_map)` 的 tuple shorthand。
- `tile_shape`：tile 形状。
- `index_map`：参与 tiling 的维度。

当 `T.Tiles` 中的访问模式较复杂，或需要稳定表达 tile domain 时，建议使用该接口。

### 3.3 片上存储

**`T.alloc_shared`**

```python
T.alloc_shared(shape, dtype, scope="shared.dyn", bank=None, *, reuse_group=None)
```

`T.alloc_shared` 申请 core 内片上 SRAM buffer。

- `shape`：buffer shape，例如 `(block_M, block_N)`。
- `dtype`：元素类型，例如 `"float16"`、`"bfloat16"`、`"float32"`。
- `scope`：片上 SRAM scope。默认 `"shared.dyn"`；SunMMIO 常用 `"shared.rsram"`、`"shared.asram"`、`"shared.wsram"`。
- 返回值：可在 kernel 中读写的 buffer。

常用 scope：

- `shared.asram`：Tensor Core 左操作数路径。
- `shared.wsram`：Tensor Core 右操作数路径。
- `shared.rsram`：结果操作数、中间结果、Vector Core 处理数据。

普通 GEMM 代码可以先使用默认 shared buffer；需要明确绑定硬件路径时再显式写 scope。

**手排 SRAM 复用**

`bank` 指定 ASRAM 或 WSRAM 的物理 bank。对流水版本化的 buffer，
它指定逻辑迭代 0 使用的 bank。`reuse_group` 指定同一 bank 内共享零偏移基址的面板。
以下示例仅展示两次 GEMM 的权重声明，省略搬运和计算。

```python
upgate_panel = T.alloc_shared(
    (128 * T.mesh_nrows(), 640), T.bfloat16,
    scope="shared.wsram", bank="ping", reuse_group="weight",
)
down_panel = T.alloc_shared(
    (320 * T.mesh_nrows(), 224), T.bfloat16,
    scope="shared.wsram", bank="ping", reuse_group="weight",
)
```

分组键为（设备函数、存储作用域、最终物理 bank、组名）。同一个设备函数内允许跨
`T.block` 使用同一组名。流水拆分出的 ping 和 pong 各自独立分组。以 4×4 mesh 为例，
这两个稠密权重面板分别占 640 KiB 和 560 KiB，复用计划需要 640 KiB。
物理布局占用最大的成员提供底层存储类型，大小相同时选择先声明的成员。

第一版要求非空白组名、显式 bank 和静态 BF16 面板。切换成员后，再读原面板前必须完整重填。
同步能等到在途访问结束，无法恢复被覆盖的数据。规划器检查整块传输和规则全网格
all-gather。无法确认当前数据归属时，读取会报错。硬件单元同步会考虑组内别名。

流水线可以在同一个 bank 中分配多个槽位。每个槽位都要在首次读取前完整填充。
不同面板的物理步长可能不同，因此切换成员后，原成员的所有槽位都会失效。

批量复制权重时，按 batch 顺序连续写入每个完整矩阵，合起来算一次完整重填。
最后一个矩阵写完前，不能读取该组或切换成员。通信方向上只有一个参与者时，
覆盖整个面板的 all-gather 也算完整重填。

两趟 BF16 GEMM 在动态次数的循环（包括 `while`）内重复使用循环外收集的激活矩阵时，编译器
在原位置执行一次 all-gather，循环内从 RSRAM 做本地复制。计算 RSRAM 用量时，
应计入收集后的矩阵和末尾额外预留的一行 ZZ 块。第二趟传输的源地址会偏移一个
条带，传输字节数与第一趟相同。

可在 `OptimizeForTarget` 之后检查设备 TIR。每个成员保留原有逻辑形状和布局，
`Allocate` 携带 `tl.sunmmio_reuse_group_id`、`tl.sunmmio_reuse_bytes`
和 `tl.sunmmio_reuse_backing`。Codegen 在设备函数入口为每组创建一个
`suvm.alloc`，每个成员用 `suvm.reinterpret_cast` 直接引用该分配。
起点是源布局的全零逻辑坐标，视图保留各自的形状和布局，无需额外搬运。
即使最大的成员在另一个 block 中较晚声明，所有视图也都能访问底层分配。
省略 `reuse_group` 时沿用原有分配路径。

本功能依赖支持 [`suvm.reinterpret_cast`](https://github.com/SUNMMIO/NPU-IR/pull/455)
的 NPU-IR。切换子模块版本后需要一起重建 TileLang 和 NPU-IR 工具。

下方命令中的 SwiGLU 测例
在两段流水之间复用 `x_panel` 和 `mid_panel` 所占的 ASRAM，同时复用上面的权重面板。
每轮都要先用完 `x_panel`，再完整写入 `mid_panel`。下一轮读取 `x_panel` 前，
需要重新执行输入的 all-gather。若要提前预取下一轮输入，请为仍在使用的中间结果保留独立空间。

在仓库根目录运行以下命令，可检查 Greedy 和 ILP 两种调度生成的 LLVM IR 中各 bank 的分配大小。
安装 SunMMIO 工具链、sunsim 和 gem5 后，去掉 `-m` 筛选条件可同时验证数值结果。

```bash
python -m pytest -q testing/python/sunmmio/pipeline/test_sunmmio_mlp_reuse.py -m "not sunmmio_closed_runtime"
```

**使用 `T.decl_buffer` 改变连续 RSRAM 的视图形状**

两个视图可以共用同一份 RSRAM 分配。形状改变时，要求两者均为紧凑行主序、数据类型和元素总数相同、起始偏移为零。视图沿用原分配及同步依赖，不产生搬运。

```python
raw = T.alloc_buffer((2048,), T.bfloat16, scope="shared.rsram")
matrix = T.decl_buffer((32, 64), T.bfloat16, data=raw.data)
```

此时 `matrix[i, j]` 读取 `raw[64 * i + j]`。截取 32 列后，相邻行的起点仍相差 64 个元素。建议先让 `T.Tiles` 自动推断分块。这个 BF16 例子还可显式使用 `tile_size=(1, 32)`。强制按连续的 32×32 块读取无法表达该行跨度，编译器会拒绝。类型变化、有填充的布局、MX 字段和非零偏移不适用这种形状变换。

一维视图也可以使用连续向量的较短前缀。前缀必须从第零个元素开始，保持原有数据类型，且不能超过向量的逻辑长度。对齐所需的填充不计入可用长度。

**`T.clear`**

```python
T.clear(buffer)
```

`T.clear` 把 buffer 或 region 清零。

- `buffer`：完整 buffer、slice 或 region。
- 返回值：表达清零操作的语句。
- 常见用途：GEMM 前初始化结果操作数，或初始化临时 buffer。

**`T.fill`**

```python
T.fill(buffer, value)
```

`T.fill` 用指定值填充 buffer 或 region。

- `buffer`：完整 buffer、slice 或 region。
- `value`：填充值，类型应能转换到 buffer dtype。
- 返回值：表达填充操作的语句。
- 常见用途：初始化常量、设置 mask 默认值、准备 reduce 初值。

### 3.4 数据搬运

**`T.copy`**

```text
T.copy(
    src,
    dst,
    *,
    coalesced_width=None,
    disable_tma=False,
    eviction_policy=None,
    annotations=None,
    loop_layout=None,
)
```

`T.copy` 是推荐的数据搬运入口。

- `src`：源 buffer、slice、region 或标量位置。
- `dst`：目标 buffer、slice、region 或标量位置。
- `coalesced_width`：合并访问宽度提示，默认 `None`。
- `disable_tma`：复制路径选择开关，SunMMIO 用户通常保持默认。
- `eviction_policy`：缓存/替换策略提示，可取 `"evict_normal"`、`"evict_first"`、`"evict_last"` 或 `None`。
- `annotations`：附加标注 dict。若和单独参数同时出现，dict 中的值优先。
- `loop_layout`：复制循环的布局提示，普通 SunMMIO 代码通常不需要填写。
- 返回值：表达 copy 操作的语句。

SunMMIO 常见路径包括 DRAM -> RSRAM、RSRAM -> DRAM、DRAM/RSRAM -> ASRAM、DRAM/RSRAM -> WSRAM、RSRAM -> RSRAM。不支持路径见 2.7。

**`T.transpose`**

```python
T.transpose(src, dst)
```

`T.transpose` 通过 A4E ODMA 在 RSRAM buffer 之间完成矩阵转置。

- `src`：shape 为 `[M, N]` 的完整 rank-2 RSRAM buffer。
- `dst`：shape 为 `[N, M]` 的完整 rank-2 RSRAM buffer，不能与 `src` 指向同一 buffer。
- 源和目标的 dtype 必须一致，当前支持 `bfloat16` 和 `float32`。
- shape 必须是静态值，且每一维都是 32 的倍数。两个 buffer 必须使用同一种两级 32x32 blockwise layout，即 ZZ 或 NZ。
- 返回值：表达转置操作的语句。

ODMA 转置是异步操作，编译器会在后续依赖访问之前插入同步。当前不支持 slice、局部 region 或 RSRAM 之外的 buffer。

### 3.5 Tile Loop

**`T.Tiles`**

```python
for i, j in T.Tiles(domain, parallel=False, unroll=None, unroll_and_jam=None, tile_size=None):
    ...
```

`T.Tiles` 构造 tile-level 循环。

- `domain`：循环逻辑域。推荐写显式 shape，例如 `[block_M, block_N]`；也可以传 buffer，表示使用 `buffer.shape`。
- `parallel`：是否声明不同 tile 迭代之间无跨迭代依赖，默认 `False`。
- `unroll` 指定循环展开因子，可选 `1`、`2`、`4`、`8`、`16`。单个整数只作用于最外层循环。使用元组时，每个逻辑轴对应一个因子。例如，`unroll=(None, 4)` 表示第一轴不指定展开因子，第二轴请求展开 4 次。
- `unroll_and_jam` 请求展开循环并融合内层循环。取值与元组形式和 `unroll` 相同。多个作用域融合时，每个共享循环的两种提示分别取显式指定的最小因子。回退为标量循环时，两种提示都会被移除。
- `tile_size` 是仅限关键字的参数，精确指定当前循环的执行 tile 尺寸。按 `domain` 的逻辑轴顺序传入元组或列表，每轴一个静态正整数。同一个 buffer 在不同循环中可以使用不同尺寸。
- 返回的迭代变量个数与 `domain` 的秩相同。

当循环体中存在累加、归约或跨迭代依赖时，不要把 `parallel` 设为 `True`。
`unroll` 不会启用 fast-math，也不保证最终后端一定展开循环。后续优化可以保留、修改或忽略该提示，因此优化后的 LLVM IR 和最终 ELF 可能完全不变。应把它作为 kernel 调优参数，并针对目标 workload 检查正确性、代码尺寸、寄存器/栈使用量和 cycle 数。

#### 让行归约匹配上游循环的分块

通过 `pass_configs={"tl.sunmmio_match_reduction_tiles": True}`，可以让行归约尝试沿用紧邻的上一个 `T.Tiles` 循环的行分组。该选项默认关闭。上游循环需要显式指定完整物理块的 `tile_size`，并无条件写满二维输入区域。归约沿最后一维进行，且需要清空累加器。

规划器会检查输入和输出布局、对齐及尾块条件，保留手动指定的 TileView、归约宽度和累加顺序。一次处理更多行可能减少临时读写，也可能增加寄存器压力。建议先固定输入和循环提示对比开关效果，再分别调优两种配置下的循环提示。

#### 实验性通信屏障优化

通过 `pass_configs={"tl.sunmmio_mesh_barriers": "whole"}` 请求静态全核屏障。默认值 `"lines"` 保留原分组。只有能证明所有核按相同顺序参与整行或整列通信时，编译器才会复用一个全核屏障。数据路由和各链路的完成等待保持不变。全核屏障可能让独立的行或列互相等待。

设置 `tl.sunmmio_share_mcast_barriers=True`，允许同批 HLink 和 VLink 在两条配置就绪后共享启动屏障。只有两条链路已完成且在同一位置结束时，才共享完成屏障。此开关默认关闭，要求已证明可用全核屏障，单独开启不会扩大参与范围。实验中的 `"batch"` 是 `"whole"` 加共享的简写，显式指定共享开关时以开关为准。

设置 `tl.sunmmio_overlap_banked_tc=True`，可让 HLink 和 VLink 成对发起传输，同时 TC 继续读取另一组 BF16 激活和权重 bank。任一传输与 TC 可能冲突时，保留原有等待。该选项默认关闭，保留行列屏障时也可使用。

设置 `tl.sunmmio_defer_tile_units=True`，可将与局部 RSRAM 上静态 `T.Tiles` 循环无关的 TC、DMA 或链路等待移到循环出口。进入循环前仍要等待输入就绪，即使循环执行零次也会完成后移的等待。此选项默认关闭，可独立于控制普通 tile 访存等待的 `tl.sunmmio_delegate_tile_waits` 使用。

[配置和逐项消融数据](sync_ablation/README.md)

#### 实验性 tile 同步优化

在 SunMMIO 上，实验选项 `tl.sunmmio_delegate_tile_waits` 可以让 NPU-IR 为符合条件的普通 tile 读写安排 Vector 和 RSRAM 等待。该选项**默认关闭**，启用时需要运行 SUVM 同步插入 pass。通过 `tilelang.compile` 或 `tilelang.jit` 的 `pass_configs` 设置，对应的 Python 枚举为 `tilelang.PassConfigKey.TL_SUNMMIO_DELEGATE_TILE_WAITS`。

跨版本使用时，先检查实际加载的编译器是否支持该选项。下面假设 `func` 是已有的 SunMMIO `PrimFunc`。

```python
import tilelang

key = "tl.sunmmio_delegate_tile_waits"
if key in tilelang.transform.PassContext.list_configs():
    candidate = tilelang.compile(func, target="sunmmio", pass_configs={key: True})
```

例如，循环写入的数据供 `T.exp_refined` 使用时，逐次写入后的等待可以移到调用前，只执行一次。即使操作数互不重叠，库入口也可能需要等待。后续读取库写入的结果时，TileLang 仍保留必要的等待，包括读取 `T.topk` 原地修改的输入。用户显式写入的等待以及涉及其他单元的联合等待沿用原有规则。

对比时固定 `tile_size`、`unroll` 和 `unroll_and_jam`。TIR 中的 `tl.sunmmio_tile_wait` 只表示候选位置。请检查 `suvm-insert-syncs` 之后的 IR，核对输出并对比开关两种状态下整个 kernel 的耗时。可参考[混合 kernel 回归测试](../../testing/python/sunmmio/codegen/test_tile_wait_delegation.py)。

#### 调优目标与 Vector Core 寄存器利用率

**保留自动推断作为基线，优先试较大的合法 tile。** `tile_size` 的首要用途是提高 Vector Core 寄存器利用率。增大 tile 可以让更多向量通道参与有效计算，减少循环迭代次数。即使一个寄存器已经填满，继续增大 tile 也可能让编译器一起调度更多独立计算，但同时存活的数据也会增多。

**为什么一个 FP32 操作数会影响整个循环？** A4E 的一个向量寄存器为 4096 bit，能容纳 256 个 BF16 元素或 128 个 FP32 元素。[早期的规划器](https://github.com/SUNMMIO/Tilelang/blob/163a5e02cefc705b29b039adf5e812d78c8d704d/src/tileview/tileview_planner_common.cc#L114-L125) 按每个 buffer 的 dtype 分别限制单个操作数只能占用一个寄存器。固定列宽为 32 时，BF16 每个寄存器能放 `256 ÷ 32 = 8` 行，FP32 只能放 `128 ÷ 32 = 4` 行。全 BF16 的循环可以使用 `(8, 32)`。一旦加入一个覆盖整个计算块的 FP32 输入或输出，所有操作数共用的执行 tile 就可能被迫缩到 `(4, 32)`。此时每个 BF16 tile 的有效数据只有 `4 × 32 × 16 = 2048` bit，占寄存器位宽的一半。这里说的是完整的 FP32 计算块，标量和仅沿一轴广播的向量要按各自的访问范围分析。

[当前 TileView 推断](../../src/tileview/tileview_planner.cc) 在 A4E 上默认使用 256 个逻辑元素的共享预算，在布局、访问偏移和手工 TileView 等约束下优先选择较大的兼容 tile。显式指定尺寸时可以超出这个默认预算。即使有完整的 FP32 操作数，仍可选用 `(8, 32)`，该操作数的数据量相当于两个寄存器。自动推断会尽量选出高效的合法尺寸，具体工作负载上哪种尺寸最快还需实测。

[逐元素加法示例](../../examples/sunmmio/elementwise/elementwise_add.py) 将 `tile_size` 暴露为 kernel 参数。下面摘录计算循环，省略分配、DMA 和外层循环。

```python
# --m 256 --n 256，4×4 网格。每核负责独立的 64×64 分片。
# 外层循环每次把一个 32×32 的 ZZ 块搬入 RSRAM。
# A_shared 和 B_shared 为 BF16，C_shared 为 FP32。
for i, j in T.Tiles([block_M, block_N], tile_size=tile_size):
    C_shared[i, j] = A_shared[i, j] + B_shared[i, j]
```

| `tile_size` | 元素数 | 每个 BF16 输入的数据量（寄存器位宽） | FP32 输出的数据量（寄存器位宽） | 每个 32×32 块的逻辑 tile 数 |
|---|---:|---:|---:|---:|
| `(32, 32)` | 1024 | 4 | 8 | 1 |
| `(16, 32)` | 512 | 2 | 4 | 2 |
| `(8, 32)` | 256 | 1 | 2 | 4 |
| `(4, 32)` | 128 | ½ | 1 | 8 |

表中按单个操作数的有效位数除以 4096 计算。峰值寄存器用量还取决于临时值、物理分块和变量活跃区间。查看本例的 `kernel.mlir` 可以看到，`(4, 32)` 会先加载 `8×32` 的 BF16 tile，再通过 `suvm.tile.extract_slice` 取出 `4×32`。逻辑尺寸减半，单次加载的数据量仍可能相同。

**用户和 agent 的 autotune 顺序**

1. 省略 `tile_size`，在合法化和融合后的 TIR 中记录 `tile.tile_size` 与 `tile.execution_domain_axes`。回填时先把执行轴映射回逻辑轴。例如，`for j, i in T.Tiles([N, M], tile_size=(32, 16))` 中的 `A_shared[i, j]` 对应 `16×32` 的矩阵 tile。串行轴填 1。
2. 固定输入、dtype、布局、并行语义和展开参数，一次只调一个循环。上例依次试 `(32, 32)`、`(16, 32)`、`(8, 32)`。下面的命令从仓库根目录运行，最后加测较小的 `(4, 32)` 作为对照。
3. 排除编译失败的候选，对同一调用产生的相同 ELF 去重。校验数值和尾块，检查寄存器溢出引起的额外访存，在相同条件下比较完整 kernel 的周期数。把自动基线也纳入比较，保留最快的正确配置。改变尺寸会改变剩余迭代次数，随后再调 `unroll` 和 `unroll_and_jam`。

```bash
python examples/sunmmio/elementwise/elementwise_add.py --m 256 --n 256
for rows in 32 16 8 4; do
    python examples/sunmmio/elementwise/elementwise_add.py --m 256 --n 256 --tile-size "$rows" 32
done
```

#### 什么时候指定小 tile

小逻辑域、偏移限制较强，或大 tile 引起寄存器溢出、实测变慢时，可以直接指定较小尺寸。显式尺寸与自动推断共用布局、偏移和访存检查，并须满足已有的 `T.annotate_tileview` 约束。无法精确实现时编译器会报错。

- **一维向量**。连续 BF16 向量的 `tile_size=(512,)` 对应两个寄存器宽度。也可指定 `(128,)` 直接读写，或用 `(16,)` 从 64 字节对齐的 32 元素块中提取 16 个元素。切片写回时还要保留其他元素，可能增加一次读取。
- **二维矩阵**。BF16 ZZ 矩阵可以从 `8×32` 的物理 tile 中提取 `(4, 4)`。这类窄切片需要完整落在一个物理 tile 内，并能整除循环域的两轴。例如，`[64, 64]` 可使用 `(4, 4)`，`[55, 55]` 可改用支持尾块谓词的全宽 tile，如 `(4, 32)`。

物理行比逻辑行宽时，窄切片需要逐行打包和解包，以保持行广播、列广播的对应关系。
如果偏置向量的 TileView 要求更大的矩阵 tile，自动规划允许超过默认的 256 元素预算。
例如在 ZZ 矩阵上，给 `bias[i]` 指定 32 元素的向量视图可能要求使用 `(32, 32)`。

### 3.6 核间通讯

核间通讯函数用于在 core 之间传递数据。源数据可以来自片上 buffer，也可以直接来自 DRAM 侧 `MeshTensor` 的 slice/region；后者常用于把本 core DRAM shard 中的某个分块直接作为 broadcast 或 all-gather 的输入。目标通常是接收端片上 buffer，因为后续计算一般会在片上 SRAM 中消费核间通讯结果。

**`T.comm.broadcast`**

```python
T.comm.broadcast(src, dst, src_core, direction="all", size=-1)
```

`broadcast` 表达一个源 core 向指定方向上的多个 core 广播数据。

- `src`：源 buffer 或 region，可以是片上 buffer，也可以是 DRAM 侧 `MeshTensor` slice/region。
- `dst`：接收 buffer 或 region，通常是片上 buffer。
- `src_core`：源 core，可以是线性 id，也可以是 `(row, col)`。
- `direction`：广播方向，支持 `"horizontal"` / `"h"`、`"vertical"` / `"v"`、`"all"` / `"a"`。
- `size`：广播元素数，`-1` 表示使用整个源 region。
- 返回值：表达 broadcast 的语句。

`horizontal` 沿同一 row 传播，`vertical` 沿同一 column 传播，`all` 覆盖整个 mesh。

**`T.comm.put`**

```python
T.comm.put(src, dst, src_core, dst_core, size=-1)
```

`put` 表达点对点发送。

- `src`：源 buffer 或 region，可以是片上 buffer，也可以是 DRAM 侧 `MeshTensor` slice/region。
- `dst`：目标 buffer 或 region，通常是目标 core 上的片上 buffer。
- `src_core`：源 core，可以是线性 id，也可以是 `(row, col)`。
- `dst_core`：目标 core，可以是线性 id，也可以是 `(row, col)`。
- `size`：发送元素数，`-1` 表示使用整个源 region。
- 返回值：表达 put 的语句。

`put` 适合一对一数据交付。若同一份数据要发给一行、一列或整个 mesh，通常使用 `broadcast`。

对于 Sunmmio 动态路由，`src_core` 必须是当前 `cid`；`dst_core(cid)` 必须能针对每个活动 core
在编译期求值，并构成一个双射置换。每次传输必须是同一 row 或同一 column 内的单跳，且同一个
调用产生的所有传输必须使用同一方向。编译器会将置换分解为若干 cycle，并为每个 cycle 使用一个
participant barrier。

动态 `put` 只有在显式 `if` 条件仅依赖 `cid` 和编译期常量、并且同一 cycle 的所有成员取值一致时
才能被条件执行。当前会拒绝位于 `for` 或 `while` 循环中的动态 `put`。Sunmmio 不支持 `T.where`
或其他非平凡 block predicate；请改用 cycle 内一致的显式 `if`。

**`T.comm.all_gather`**

```python
T.comm.all_gather(
    send_buffer,
    recv_buffer,
    direction="all",
    size=-1,
    axis=None,
    src_offset_byte=0,
)
```

`all_gather` 表达多个 core 各自贡献局部片段，并在接收 buffer 中拼接。

- `send_buffer`：当前 core 贡献的源 buffer 或 region，可以是片上 buffer，也可以是 DRAM 侧 `MeshTensor` slice/region。
- `recv_buffer`：接收拼接结果的 buffer 或 region，通常是片上 buffer。
- `direction`：参与 gather 的方向，支持 `"horizontal"` / `"h"`、`"vertical"` / `"v"`、`"all"` / `"a"`。
- `size`：每个 core 发送的元素数，`-1` 表示使用整个 `send_buffer`。
- `axis`：拼接维度。`None` 表示新增第 0 维；`0` 表示沿第 0 维拼接；`-1` 表示沿最后一维拼接。
- `src_offset_byte`：bf16 GEMM legalization 使用的编译器内部源地址字节偏移；用户代码必须保持为 `0`。
- 返回值：表达 all-gather 的语句。

接收 shape 需要和 `direction`、`axis` 匹配。若参与 core 数为 `K`：

- `axis=None`：`recv_buffer.shape == [K, *send_buffer.shape]`。
- `axis=0`：第 0 维扩大为 `K * send_buffer.shape[0]`。
- `axis=-1`：最后一维扩大为 `K * send_buffer.shape[-1]`。

**`T.comm.all_reduce`**

```python
T.comm.all_reduce(buffer, out, reduce_type, direction, clear=True)
```

`all_reduce` 只表达跨 core reduce：对 `direction` 选中的各个 core 上相同位置的元素做归约，不会沿本地 buffer 的某个维度做归约。

- `buffer`：参与 reduce 的输入 buffer 或 region。
- `out`：保存 reduce 结果的输出 buffer 或 region。
- `reduce_type`：reduce 类型，支持 `"sum"`、`"abssum"`、`"max"`、`"min"`、`"absmax"`、`"bitand"`、`"bitor"`、`"bitxor"`。
- `direction`：参与 reduce 的方向，支持 `"horizontal"` / `"h"`、`"vertical"` / `"v"`、`"all"` / `"a"`。
- `clear`：仅限关键字传入，用于控制是否以 reducer 的中性值初始化 `out`；为 `False` 时，跨 core 归约结果会与 `out` 的原值继续归约。默认值为 `True`。
- 返回值：表达 all-reduce 的语句。

输入和输出 region 必须具有相同的 rank 和各维 extent。若还需要归约本地 buffer 内的某个维度，应使用 `T.reduce`。

当前 A4E lowering 支持 rank 1 到 3 的 payload，并要求每个 multicast tile 都具有满足 link 约束的连续数据段。对于静态 shape：

- rank 1 要求 `extent * element_bytes` 是 1024 字节的正整数倍；
- rank 2 或 rank 3 要求最内层 extent 能被 32 整除，并且 `gcd(倒数第二维 extent, 32) * 32 * element_bytes` 是 1024 字节的正整数倍。

`"max"`、`"min"` 和 `"absmax"` 要求输入与输出为 BF16 或 FP32；`"bitand"`、`"bitor"` 和 `"bitxor"` 要求输入与输出均为 `int32` 或均为 `uint32`。

### 3.7 GEMM

**`T.gemm`**

```python
T.gemm(
    A,
    B,
    C,
    transpose_A=False,
    transpose_B=False,
    policy=T.GemmWarpPolicy.Square,
    clear_accum=False,
    k_pack=1,
    wg_wait=0,
    mbar=None,
    final_out=None,
    write_final_out=None,
)
```

`T.gemm` 表达 Tensor Core GEMM / MMA。

- `A`：左操作数 buffer 或 region，硬件路径对应 ASRAM。
- `B`：右操作数 buffer 或 region，硬件路径对应 WSRAM。
- `C` 是 RSRAM 中的累加区，也是默认写回目标。
- `transpose_A`：是否按转置方式解释左操作数，默认 `False`。
- `transpose_B`：是否按转置方式解释右操作数，默认 `False`。
- `policy`：GEMM warp 分配策略，SunMMIO 常用默认值。
- `clear_accum=True` 从零开始计算，默认值 `False` 会读取 `C` 中已有的部分和。
- `k_pack`：packed K 参数，SunMMIO 普通用户保持默认 `1`。
- `wg_wait`：等待批次参数，SunMMIO 普通用户保持默认 `0`。
- `mbar`：barrier 参数，SunMMIO 普通用户保持默认 `None`。
- `final_out` 和 `write_final_out` 是成对传入的可选关键字参数，支持 A4E GEMM v2 的 BF16 输入和二维 FP32 累加区。启用最终写回时，`final_out` 必须覆盖独立的完整 BF16 RSRAM buffer，tile 形状和布局与 `C` 一致。
- `write_final_out` 是标量布尔表达式。为 `True` 时只写 `final_out`，为 `False` 时写 `C`。
- 返回值：表达 GEMM 的语句。

scope 可以根据 `A/B/C` 参数角色推断；显式 scope 写法主要用于说明或需要稳定控制数据路径的场景。

### 3.8 归约

**`T.reduce`**

```python
T.reduce(buffer, out, reduce_type, dim, clear)
```

`T.reduce` 表达片上 buffer 的局部 reduce。

- `buffer`：输入 buffer 或 region。
- `out`：输出 buffer 或 region。
- `reduce_type`：reduce 类型，例如 `"sum"`、`"max"`、`"min"`、`"abssum"`、`"absmax"`。
- `dim`：reduce 维度。
- `clear`：是否在 reduce 前清空输出。
- 返回值：表达 reduce 的语句。

跨 core reduce 使用 `T.comm.all_reduce`。

**`T.reduce_sum`** **/** **`T.reduce_max`** **/** **`T.reduce_min`**

```python
T.reduce_sum(buffer, out, dim=-1, clear=True)
T.reduce_max(buffer, out, dim=-1, clear=True)
T.reduce_min(buffer, out, dim=-1, clear=True)
```

这些函数是常用局部 reduce 的快捷入口。

- `buffer`：输入 buffer 或 region。
- `out`：输出 buffer 或 region。
- `dim`：reduce 维度，默认最后一维。
- `clear`：是否在 reduce 前清空输出，默认 `True`。
- 返回值：表达 reduce 的语句。

**`T.reduce_abssum`** **/** **`T.reduce_absmax`**

```python
T.reduce_abssum(buffer, out, dim=-1, clear=True)
T.reduce_absmax(buffer, out, dim=-1, clear=True)
```

这些函数用于绝对值相关的局部 reduce。

- `buffer`：输入 buffer 或 region。
- `out`：输出 buffer 或 region。
- `dim`：reduce 维度，默认最后一维。
- `clear`：是否在 reduce 前清空输出，默认 `True`。
- 返回值：表达 reduce 的语句。

**`T.reduce_bitand`** **/** **`T.reduce_bitor`** **/** **`T.reduce_bitxor`**

```python
T.reduce_bitand(buffer, out, dim=-1, clear=True)
T.reduce_bitor(buffer, out, dim=-1, clear=True)
T.reduce_bitxor(buffer, out, dim=-1, clear=True)
```

这些函数用于整数或 bit mask 场景中的局部 bitwise reduce。

- `buffer`：输入 buffer 或 region。
- `out`：输出 buffer 或 region。
- `dim`：reduce 维度，默认最后一维。
- `clear`：是否在 reduce 前清空输出，默认 `True`。
- 返回值：表达 reduce 的语句。

#### 一维 FP32 前缀和：`T.cumsum`

Sunmmio 路径支持完整、连续的一维 `shared.rsram` FP32 buffer 的正向
inclusive scan。`dim=0`（或等价的 `-1`），静态长度须在 `[128, 4096]`
且是 128 的倍数。省略 `dst` 可原地计算；独立输出须具有相同 shape/dtype。
布局由编译器推导，不需要显式 layout annotation。

```python
# local 已从 DRAM 搬入；shape=[512]，FP32，连续 RSRAM。
# 每核独立计算自己持有的一行，不包含核间扫描。
T.cumsum(local, dim=0)  # local[i] = sum(input_local[0:i+1])
```

该路径通过现有 SUVM tile 切片、插入和加法生成 128 元素分段扫描；段间
carry 保留 FP32，中间扫描阶段不写回 SRAM。同步 pass 处理输入搬运和
输出写回的依赖。累加采用树形重结合，不保证与从左到右 FP32 累加逐位一致。
需按应用的数值容差校验，尤其是高动态范围和抵消输入。

暂不支持反向、BF16、多维 buffer、部分 region、显式 stride、非零
`elem_offset`、不同的别名视图及非整段尾部；这些情况会报错。4096 是当前
静态展开的实现限制，不是硬件容量限制。

### 3.9 Kernel 与循环

**`T.Kernel`**

```python
with T.Kernel() as cid:
    ...

# 显式等价写法
with T.Kernel(T.mesh_ncores()) as cid:
    ...
```

`T.Kernel` 建立 kernel/core 执行入口。

- `blocks`：省略，或只传 `T.mesh_ncores()`。SunMMIO 不支持显式整数 extent 或多维 grid。
- `threads`：保持未设置。SunMMIO 在 TileLang launch 层是 threadless kernel。
- `is_cpu`：是否生成 CPU 形式的 kernel，SunMMIO 用户保持默认 `False`。
- `prelude`：额外注入代码，SunMMIO 普通用户保持默认 `None`。
- 返回值：线性 core id 绑定 `cid`。

**`T.serial`**

```text
T.serial(start, stop=None, step=None, *, annotations=None)

for i in T.serial(stop):
    ...

for i in T.serial(start, stop, step):
    ...
```

`T.serial` 表达串行循环。

- `start`：起始值。若只传一个参数，该参数会作为 `stop`，`start` 默认为 0。
- `stop`：结束值，循环范围不包含 `stop`。
- `step`：步长，默认 1。
- `annotations`：循环标注 dict，普通用户通常不需要填写。
- 返回值：循环变量。

**`T.Pipelined`**

```python
T.Pipelined(
    start,
    stop=None,
    num_stages=0,
    order=None,
    stage=None,
    sync=None,
    group=None,
)

for k in T.Pipelined(loop_extent, num_stages=3):
    ...
```

`T.Pipelined` 表达可流水化循环，常用于 K loop 或连续 tile 处理。

- `start`：若 `stop` 为空，`start` 表示循环次数；若 `stop` 不为空，`start` 表示起始值。
- `stop`：结束值，默认 `None`。
- `num_stages`：pipeline stage 数。`0` 表示不启用 pipeline；GEMM K loop 常见值为 2 或 3。
- `order`：stage 顺序控制，高级用法通常保持默认。
- `stage`：手动 stage 标注，高级用法通常保持默认。
- `sync`：同步关系描述，高级用法通常保持默认。
- `group`：pipeline group 描述，高级用法通常保持默认。
- 返回值：循环变量。

循环体中通常包含 copy、核间通讯和 compute。用户需要保证数据依赖清晰，例如在使用某个 tile 计算前，相关输入已经搬运或核间通讯完成。

### 3.10 MX 字段视图

`data, scale = T.mx_view(mx)` 返回 MX payload 和 scale 的可读写 Buffer 视图。两个字段共享父 MX 的存储，创建视图不分配、不复制、不初始化，也不执行量化或反量化。写入字段会直接修改父 MX；通过合法搬运更新父 MX 后，已有视图读取更新后的内容。

以下片段直接初始化 MX 字段，无需再调用 `mx_pack`：

```python
mx = T.alloc_shared((64, 64), T.mxfp8, scope="shared.rsram")
data, scale = T.mx_view(mx)
for i, j in T.Tiles(data.shape):
    data[i, j] = T.Cast(T.float8_e4m3fn, T.bfloat16(1))
for block, row in T.Tiles(scale.shape):
    scale[block, row] = T.Cast(T.float8_e8m0fnu, T.bfloat16(1))
```

- 父 Buffer 必须是独立分配的完整静态二维 RSRAM MXFP4/MXFP8，采用合法的 MXZZ、MXZNZ 或 MX row-major 布局；允许合法的 padded layout。
- payload 类型分别为 FP4 E2M1FN 或 FP8 E4M3FN；scale 类型为 E8M0。scale 的 shape 和坐标取决于父布局的物理覆盖及块顺序，不能把不同布局的 scale 坐标互换。
- 父布局可由编译器推导。scale shape 在布局阶段解析，可用于 TIR 循环、Tiles、分配和切片，不能提前用于 Python `int()` 或 `range()`。
- 支持合法的 Tiles 读写和同 dtype 的 RSRAM region copy，包括跨 MX 字段 copy。量化字段参与普通算术前须显式转换到 BF16/F32；F32 与量化类型之间使用 BF16 中转。
- 不支持 Tiles 外的字段独立标量读写。copy 参数中仅用于描述 region 的索引仍可使用，实际访存须满足布局、对齐和有效范围约束。
- 每个父 allocation 只允许一处 view 声明，字段可反复使用。不支持字段再派生存储别名、独立改变布局/scope、裸指针导出、直接全局 DMA 或 collective。
- 本地静态二维 MXFP8 父 Buffer 采用 MXZZ 布局时，Greedy 和 ILP 均支持 `T.Pipelined(num_stages=2)`。父 Buffer 须在流水循环外分配。两个字段使用同一个父槽。循环不变量须在循环前初始化。每轮须写入后续命令会读取的所有元素。读取整个 MX 时会消费两个字段。若编译器无法证明写入覆盖了后续读取的区域（包括退出循环后读取的 tile），请改用 `T.serial`。
- 含 `T.mx_view` 的函数当前不支持 `T.annotate_safe_value`，包括对同一函数内普通 Buffer 的该项注解。

流水循环中请用 `T.mx_view` 原地读写字段，省去 `T.mx_pack` 和 `T.mx_unpack` 的额外拷贝。规划器目前不直接调度这两个复制算子。用户仍需保证读前初始化，并在消费完整 MX 前准备好对应 payload 和 scale。

### 3.11 设备库操作

NPU-IR 0.1.5 的设备库通过以下直接 `T.*` API 暴露：

| TileLang API | SUVM 操作 | 数据类型 |
| --- | --- | --- |
| `T.topk(input, values, indices, k)` | `suvm.device_lib.topk` | FP32/BF16 数值，int32 索引 |
| `T.exp_refined(input, output)` | `suvm.device_lib.exp_fast` | FP32 |
| `T.log_refined(input, output)` | `suvm.device_lib.ln_fast` | FP32 |
| `T.reciprocal_refined(input, output)` | `suvm.device_lib.recip_fast` | FP32 |
| `T.rsqrt_refined(input, output)` | `suvm.device_lib.rsqrt_fast` | FP32 |

所有操作数均为二维 RSRAM buffer 或 region。编译器推导局部布局并插入同步，
无需在内核中添加布局标注。

`topk` 对每个局部行选择最大的 `k` 个元素，按降序输出；相同数值优先选择较小列号。
索引相对于输入 region。选中的输入元素被改写为负无穷，因此保留原始分数时应使用独立工作副本。
输入、数值输出和索引输出不得共享存储。输入支持 row-major 和 ZZ；输出为稠密 row-major，
行数与输入相同，物理列宽至少容纳 `k` 个元素并满足对齐要求。
未使用的输出列填充负无穷 / -1。输入 padding 应初始化为负无穷，
每行必须至少有 `k` 个大于负无穷的候选。支持动态 `k`，其运行时范围由调用方保证。
该操作不会自动合并不同 core 上的候选。

例如 decode 的一行含 64,000 个有效分数、选择 2,048 个时，工作 buffer 需要容纳整行及布局 padding，
另外分别准备容纳 2,048 个结果的数值和 int32 索引 buffer。
分布式或流式选择还需要后续归并，并将局部索引转换为全局索引。

设备库视图保持显式请求的范围，不会自动扩展到布局 padding。
ZZ region 必须覆盖完整硬件块（A4E 为 32×32）：逻辑形状为 `(16, 512)` 的 GEMM
结果即使分配了 32 行存储，也会被拒绝。显式使用 `(32, 512)` region 时，
输出也必须容纳全部 32 行，且每个处理行都必须满足候选数量条件。
row-major topk 的显式列宽必须满足向量对齐要求，不能仅依赖分配时的 padding。

region 的起点必须是对应 extent 的整数倍，以便分区视图精确寻址。
例如两行区域 `x[2:4, :]` 可以表示，`x[1:3, :]` 则明确报错，不再静默读取第 0、1 行。
该限制适用于五个操作的输入和输出 region。

四个一元函数要求输入与输出 region 形状相同、布局同为 row-major 或同为 ZZ。
允许完全原地操作，不允许部分重叠。BF16 调用方需显式转换为 FP32。
`refined` 表示在硬件近似结果上增加精度修正，不承诺提速或正确舍入。
执行环境必须初始化默认 PWL 系数表。已有数学 API 的语义保持不变。

编译器契约截至生成合法 SUVM；后续集成负责 lowering、链接 NPU-IR 设备函数实现及运行时初始化。
编译覆盖位于 `testing/python/sunmmio/codegen/test_device_lib.py`，数值集成测试放在 samples 仓库。

## 4. 示例

本节给出 3 个完整 kernel 示例。为了突出主体结构，示例假设 problem size 能被 block size 和 mesh 切分整除；实际工程代码需要补充边界处理。

### 4.1 本地 Shard GEMM

这个 kernel 中，每个 core 只读取自己 DRAM 中的本地 shard，完成本地 GEMM 后写回自己的输出 shard。`A` 沿 mesh row 切分并在 column 间复制，`B` 在 row 间复制并沿 mesh column 切分，因此每个 core 都拥有计算本地输出 tile 所需的完整 K 维。

```python
import tilelang
import tilelang.language as T
from tilelang.layout import make_zz_layout


@tilelang.jit(target="sunmmio")
def local_shard_gemm(
    M=128,
    N=128,
    K=128,
    block_M=32,
    block_N=32,
    block_K=32,
    dtype="float16",
    accum_dtype="float32",
):
    A_placement = T.placement.row_shard(0)
    B_placement = T.placement.col_shard(1)
    C_placement = T.placement.full_shard(0, 1)
    A_layout = make_zz_layout((M, K), [0, 1], (32, 32))
    B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
    C_layout = make_zz_layout((M, N), [0, 1], (32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, K), A_placement, dtype, layout=A_layout),
        B: T.MeshTensor((K, N), B_placement, dtype, layout=B_layout),
        C: T.MeshTensor((M, N), C_placement, accum_dtype, layout=C_layout),
    ):
        with T.Kernel() as _cid:
            sharded_M, sharded_K = A.local_shape
            _, sharded_N = B.local_shape

            A_tile = T.alloc_shared((block_M, block_K), dtype)
            B_tile = T.alloc_shared((block_K, block_N), dtype)
            C_tile = T.alloc_shared((block_M, block_N), accum_dtype)

            for bm in T.serial(T.ceildiv(sharded_M, block_M)):
                for bn in T.serial(T.ceildiv(sharded_N, block_N)):
                    T.clear(C_tile)
                    for bk in T.Pipelined(T.ceildiv(sharded_K, block_K), num_stages=3):
                        T.copy(
                            A[
                                bm * block_M : (bm + 1) * block_M,
                                bk * block_K : (bk + 1) * block_K,
                            ],
                            A_tile,
                        )
                        T.copy(
                            B[
                                bk * block_K : (bk + 1) * block_K,
                                bn * block_N : (bn + 1) * block_N,
                            ],
                            B_tile,
                        )
                        T.gemm(A_tile, B_tile, C_tile)

                    T.copy(C_tile, C[bm * block_M, bn * block_N])

    return main
```

### 4.2 SUMMA GEMM with HLink / VLink

这个 kernel 展示 SUMMA 风格数据流：同一 row 通过 HLink 收集左操作数分块，同一 column 通过 VLink 收集右操作数分块，然后在本 core 上执行 GEMM。

```python
import tilelang
import tilelang.language as T
from tilelang.layout import make_zz_layout


@tilelang.jit(target="sunmmio")
def summa_gemm(
    M=128,
    N=128,
    K=128,
    block_M=32,
    block_N=32,
    block_K=32,
    dtype="float16",
    accum_dtype="float32",
):
    placement = T.placement.full_shard(0, 1)
    A_layout = make_zz_layout((M, K), [0, 1], (32, 32))
    B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
    C_layout = make_zz_layout((M, N), [0, 1], (32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, K), placement, dtype, layout=A_layout),
        B: T.MeshTensor((K, N), placement, dtype, layout=B_layout),
        C: T.MeshTensor((M, N), placement, accum_dtype, layout=C_layout),
    ):
        with T.Kernel() as _cid:
            sharded_M, sharded_K = A.local_shape
            _, sharded_N = B.local_shape

            A_panel = T.alloc_shared((block_M, block_K * T.mesh_ncols()), dtype)
            B_panel = T.alloc_shared((block_K * T.mesh_nrows(), block_N), dtype)
            C_tile = T.alloc_shared((block_M, block_N), accum_dtype)

            for bm in T.serial(T.ceildiv(sharded_M, block_M)):
                for bn in T.serial(T.ceildiv(sharded_N, block_N)):
                    T.clear(C_tile)
                    for bk in T.Pipelined(T.ceildiv(sharded_K, block_K), num_stages=3):
                        T.comm.all_gather(
                            A[
                                bm * block_M : (bm + 1) * block_M,
                                bk * block_K : (bk + 1) * block_K,
                            ],
                            A_panel,
                            direction="horizontal",
                            axis=-1,
                        )
                        T.comm.all_gather(
                            B[
                                bk * block_K : (bk + 1) * block_K,
                                bn * block_N : (bn + 1) * block_N,
                            ],
                            B_panel,
                            direction="vertical",
                            axis=0,
                        )
                        T.gemm(A_panel, B_panel, C_tile)

                    T.copy(C_tile, C[bm * block_M, bn * block_N])

    return main
```

### 4.3 GEMM + Tile 内后处理

这个 kernel 在 GEMM 之后加载一个同 shape 的 bias tile，并使用 `T.Tiles` 对结果 tile 做逐元素加法。

```python
import tilelang
import tilelang.language as T
from tilelang.layout import make_zz_layout


@tilelang.jit(target="sunmmio")
def gemm_with_bias(
    M=128,
    N=128,
    K=128,
    block_M=32,
    block_N=32,
    block_K=32,
    dtype="float16",
    accum_dtype="float32",
):
    A_placement = T.placement.row_shard(0)
    B_placement = T.placement.col_shard(1)
    C_placement = T.placement.full_shard(0, 1)
    A_layout = make_zz_layout((M, K), [0, 1], (32, 32))
    B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
    C_layout = make_zz_layout((M, N), [0, 1], (32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, K), A_placement, dtype, layout=A_layout),
        B: T.MeshTensor((K, N), B_placement, dtype, layout=B_layout),
        Bias: T.MeshTensor((M, N), C_placement, accum_dtype, layout=C_layout),
        C: T.MeshTensor((M, N), C_placement, accum_dtype, layout=C_layout),
    ):
        with T.Kernel() as _cid:
            sharded_M, sharded_K = A.local_shape
            _, sharded_N = B.local_shape

            A_tile = T.alloc_shared((block_M, block_K), dtype)
            B_tile = T.alloc_shared((block_K, block_N), dtype)
            Bias_tile = T.alloc_shared((block_M, block_N), accum_dtype)
            C_tile = T.alloc_shared((block_M, block_N), accum_dtype)

            for bm in T.serial(T.ceildiv(sharded_M, block_M)):
                for bn in T.serial(T.ceildiv(sharded_N, block_N)):
                    T.clear(C_tile)
                    for bk in T.Pipelined(T.ceildiv(sharded_K, block_K), num_stages=3):
                        T.copy(
                            A[
                                bm * block_M : (bm + 1) * block_M,
                                bk * block_K : (bk + 1) * block_K,
                            ],
                            A_tile,
                        )
                        T.copy(
                            B[
                                bk * block_K : (bk + 1) * block_K,
                                bn * block_N : (bn + 1) * block_N,
                            ],
                            B_tile,
                        )
                        T.gemm(A_tile, B_tile, C_tile)

                    T.copy(
                        Bias[
                            bm * block_M : (bm + 1) * block_M,
                            bn * block_N : (bn + 1) * block_N,
                        ],
                        Bias_tile,
                    )
                    for i, j in T.Tiles([block_M, block_N], parallel=True):
                        C_tile[i, j] = C_tile[i, j] + Bias_tile[i, j]

                    T.copy(C_tile, C[bm * block_M, bn * block_N])

    return main
```

## 5. 总结

- 显式使用规范的 `sunmmio` target 字符串；`auto` 不会探测该后端。
- kernel 代码优先使用符号化 mesh 表达式，并通过 `T.Kernel()` 启动。
- 新代码使用 `T.placement`，根据算法数据流分别选择各操作数的 placement，不要机械复用同一个 placement。
- 通讯 region、接收 shape、SRAM scope、layout 和 dtype 都应与下一步消费它们的操作保持一致。

## 相关文档

- [SunMMIO TileLang 快速入门](sunmmio_tilelang_getting_started_zh_cn.md)
- [安装文档](../get_started/Installation.md)
- [TileLang 编程说明](../programming_guides/overview.md)
- [SunMMIO 示例](https://github.com/SUNMMIO/Tilelang/tree/tilelang_mesh_main/examples)
