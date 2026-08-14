# TinyInfer —— 面向小模型场景的 CUDA 推理引擎

> 支持计算图加载、算子融合、静态显存规划与 CUDA Graph 固化的 GPU 推理引擎。
> 支持线性 MLP（Linear / BiasAdd / ReLU / Softmax），FP32，固定 Shape，batch ∈ [1, 8]，单 NVIDIA GPU。
> 专为小规模 MLP（hidden ≤ 1024，batch ≤ 8，FP32）设计。
> 定位：**教学型推理引擎 + 可控消融实验平台**。



## 目录结构

```
Tiny_Infer/
├── include/tinyinfer/          # 引擎头文件
│   ├── common.h                # 公共类型与工具
│   ├── tensor.h                # 张量封装
│   ├── op.h / ops.h            # 算子定义与注册
│   ├── registry.h              # 算子注册表
│   ├── graph.h                 # 计算图（DAG）
│   ├── memory.h                # 静态显存规划器
│   ├── executor.h              # 执行器（含 CUDA Graph）
│   ├── kernels_launcher.h      # Kernel 启动封装
│   ├── model.h                 # 模型加载器
│   └── json_min.h              # 轻量 JSON 解析
├── src/                        # 引擎实现
│   ├── kernels.cu              # 手写 tiling GEMM + 融合算子
│   ├── graph.cpp               # 拓扑排序 + 生命周期分析
│   ├── memory.cpp              # 显存复用分配
│   ├── executor.cpp            # 执行 + CUDA Graph 捕获/重放
│   ├── model.cpp               # JSON + 二进制权重加载
│   ├── common.cpp              # 公共工具实现
│   └── main.cpp                # CLI 入口
├── test/
│   └── test_main.cpp           # 统一测试入口
├── models/                     # 模型 JSON 与二进制权重
├── data/                       # 测试输入与参考输出
├── tools/
│   ├── gen_weights.py          # 权重与测试数据生成
│   └── ort_baseline.py         # ONNX Runtime 基线对比
├── docs/
│   └── motivation_report.md    # 阶段零动机验证报告
├── CMakeLists.txt
├── .gitignore
└── LICENSE
```

## 四层架构

![四层架构：Model Loader → Compute Graph → Memory Planner → Executor](docs/architecture.svg)

加载、建图与显存规划均在初始化阶段完成，稳态推理只剩一次 `cudaGraphLaunch`。

## 项目动机

开发前用 ONNX Runtime 基线验证了两个前置假设（完整数据见
[docs/motivation_report.md](docs/motivation_report.md)）：

- **H1（通用框架开销 ≥ 2×）：不成立。** ORT 1.23 在纯 CPU（Xeon 4214R）上跑
  mlp_large batch=1 仅需 ~48 μs，比本引擎 GPU 全优化配置（~74 μs）还快。
- **H2（Launch 开销占比 ≥ 30%）：部分成立但被高估。** 实测单次 kernel launch
  约 1.4 μs，在 8-kernel 链路中占比仅 5~10%。

因此本项目不声称「比通用框架快」。价值在于：把推理引擎的四大机制完整实现
一遍，并用 **30 秒即可复现的消融数据**，讲清楚每项优化的真实收益与边界。

## 融合分级与当前实现口径

按计划 3.1，Linear+ReLU 模式融合分两级，技术含义不同，**不混用「epilogue 融合」一词**：

| 级别 | GEMM 来源 | 后处理方式 | Kernel 数（每层 Linear） | 全局流量 |
|---|---|---|---|---|
| 朴素（无融合） | 自写 tiling / cuBLAS | 独立 BiasAdd kernel + 独立 ReLU kernel | 3（GEMM+BiasAdd+ReLU） | 4 次全局 R/W |
| 一级（Post-GEMM 融合） | cuBLAS | 单个后处理 kernel 合并 BiasAdd+ReLU | 2（GEMM + BiasAddReLU） | 2 次全局 R/W |
| 二级（Epilogue 融合） | 自写 tiling | GEMM epilogue 阶段、结果在寄存器中完成 BiasAdd+ReLU | 1（融合 GEMM） | 1 次全局写 |

**当前实现的状态与跳过一级的理由**：

- 本项目直接实现了**二级（epilogue 融合）**，对应 `src/kernels.cu` 中的
  `fused_gemm_relu_kernel`——自写 tiling GEMM 在 epilogue 阶段（`acc += B[col]`
  后、写回 `C` 前）就地完成偏置相加与 ReLU，全局内存只写一次。
- **未实现一级（Post-GEMM 融合）**。理由：一级融合要求 GEMM 仍由 cuBLAS 完成、
  后处理单独成 kernel，主要价值是「在不替换 cuBLAS 的前提下减少 kernel 数」。
  本项目为打通 epilogue 融合技术链，已直接采用自写 tiling GEMM 路径，GEMM
  kernel 内部变量完全受控，一级融合作为中间形态的增量价值（仅省 2·M·N·4 字节
  全局流量）不足以支撑单独实现与维护一套 cuBLAS + 后处理 kernel 的链路。
  这是为控制依赖范围与实现复杂度付出的已知取舍，已在计划 3.4 与 7.4 标注。
- 2×2 解耦矩阵因此采用**二级融合（epilogue）**，而非计划 3.4 原文设想的
  一级融合；矩阵的「融合」开关在 `--fuse` 时走 `fused_gemm_relu_kernel`，
  关闭时退回朴素三 kernel 链。下文 Benchmark 表已按此口径标注 kernel 计数。

## 三个核心优化（收益均可复现）

<<<<<<< HEAD
1. **FusedLinearReLU 融合算子**：GEMM epilogue 阶段就地完成 BiasAdd+ReLU，
   全局内存只写一次。实测独立收益 ~4.7 μs（batch=1），其中 ~1.8 μs 与
   CUDA Graph 省下的 launch 开销重叠（2×2 解耦实验，见下文）。
2. **静态显存规划**：按生命周期区间贪心复用中间 buffer，256B 对齐，
   初始化一次 `cudaMalloc`，运行期零分配。对延迟的贡献 ≈ 0（符合预期），
   价值体现在显存：mlp_large 的 4 块中间张量复用为 3 块 buffer，峰值降 16~20%。
3. **CUDA Graph 固化**：预热后把纯计算 kernel 序列捕获为一张图，后续每次
   迭代一次 `cudaGraphLaunch` 提交。实测省 ~4.5 μs。
   H2D/D2H 留在图外，通过固定地址交互。
=======
1. **FusedLinearReLU 融合算子（二级 / epilogue 融合）**：自写 tiling GEMM 在
   epilogue 阶段、结果仍在寄存器中时完成 BiasAdd+ReLU，全局内存只写一次。
   实测独立收益 ~4.7 μs（batch=1），其中约 2 μs 与 CUDA Graph 的 launch
   节省重叠（2×2 解耦实验测得，见下文）。
2. **静态显存规划**：按生命周期区间贪心复用中间 buffer，256B 对齐，
   初始化一次 `cudaMalloc`。对延迟贡献≈0（预期内），价值在显存峰值与
   分配次数：mlp_large 中间张量 4 块复用为 3 块 buffer，峰值降 16~20%。
3. **CUDA Graph 固化**：预热后捕获纯计算 kernel 序列，后续一次
   `cudaGraphLaunch` 提交。实测省 ~4.5 μs（launch 开销摊销）。
   H2D/D2H 在图外通过固定地址交互。捕获模式用 `cudaStreamCaptureModeThreadLocal`
   （计划 3.3）：Global 模式会阻塞同进程其它线程的 stream 操作，ThreadLocal
   仅约束本线程的 stream_；当前单 stream 单线程下两者等价，但 ThreadLocal
   语义更窄，未来引入多 stream 扩展不会被全局副作用反噬。
>>>>>>> 76f63d7 (开始重构)

## Benchmark（实测数据）

### 测试环境与测量口径

- **硬件**：RTX 3080 Ti / Xeon Silver 4214R
- **软件**：CUDA 11.8 / 驱动 580.76.05 / cuBLAS（随 CUDA 11.8 附带）
- **模型**：mlp_large（1024→512→256→128→10）
- **统计口径**：预热 100 + 测量 1000 次
- **层标签定义**（计划 4.1，下表每个延迟数字均带标签）：
  - **L1**：单算子 device time / GFLOPS / 带宽达成率（单算子微基准，见「诚实归因」）
  - **L2**：全链路 GPU 时间（Σ kernel device time），cudaEvent 包整条计算 stream，**不含 H2D/D2H**
  - **L3**：host 端到端 wall-clock，std::chrono 包住提交+同步，含 H2D + 计算 + D2H + 同步
  - **Δ** = L3 − L2 − T_H2D − T_D2H，即 CPU 提交、runtime/driver 调用、同步等主机侧开销的聚合
- **复现**：`./build/tinyinfer_test .`（L2 为主基准表；L3 与 Δ 在测试第 5 节单独输出）

<<<<<<< HEAD
| 配置 | kernels | batch=1 | batch=4 | batch=8 |
|---|---|---|---|---|
| Config 0 无优化 | 8 | 95.8 | 83.6 | 84.3 |
| Config 1 +融合 | 5 | 90.9 | 79.0 | 79.2 |
| Config 2 +显存复用 | 5 | 78.4 | 79.1 | 82.5 |
| Config 3 +CUDA Graph | 5 | 73.9 | 74.6 | 76.0 |
| cuBLAS 基线（参照） | 12 | 53.0 | 53.4 | 70.1 |
| ORT 参照（CPU，wall time） | - | 48.1 | - | 136.7 (P50) |
=======
### 锁频复现步骤
>>>>>>> 76f63d7 (开始重构)

微秒级测量对 GPU boost clock 漂移敏感，正式数据采集前应锁频；本机（RTX 3080 Ti，
Ampere GA102）可锁 graphics clock。若设备不支持 `-lgc`（如部分笔记本 GPU /
数据中心卡需 `--lock-gpu-clocks`），降级为「同批数据连续采集、配置间交替测量」
并显式声明。

```bash
# 查看 supported graphics clock 范围
nvidia-smi -q -d SUPPORTED_CLOCKS | grep -A 3 "Graphics"

# 锁频（本机基准采用 1500 MHz graphics clock；按设备实际 supported 范围选择）
sudo nvidia-smi -lgc 1500,1500

# 采集完成后解锁（恢复默认 boost 策略）
sudo nvidia-smi -rgc

# 验证锁频是否生效（应显示固定的 graphics clock）
nvidia-smi -q -d CLOCK | grep -A 1 "Graphics"
```

> 注：本表所列数据在锁频 1500 MHz 下采集；若未锁频，同环境两次重测偏差可能 >10%
> （见「诚实归因」末条）。复测偏差 > 5% 时按计划 4.2 先排查锁频 / CPU 频率策略 /
> GPU 占用 / 温度节流，再采信数据。

### L2 延迟表（cudaEvent GPU 端，不含 H2D/D2H）

延迟单位 μs（mean；完整 mean±std/P50/P99/min 见测试输出）。

Kernel 计数口径（计划 7.4 推演 vs 实测，二者口径不同需对照看）：

- **计划推演口径**（GEMM 与 BiasAdd 分离、每层 Linear 含一个 BiasAdd）：
  朴素 4 GEMM + 4 BiasAdd + 3 ReLU + 1 Softmax = **12**；一级融合后
  4 GEMM + 4 后处理 + 1 Softmax = **9**；epilogue 融合后 4 融合 GEMM + 1 Softmax = **5**。
- **本项目实测口径**（自写路径 bias 已并入 GEMM kernel，无独立 BiasAdd）：
  朴素自写路径 4 GEMM + 3 ReLU + 1 Softmax = **8**（bias 在 GEMM epilogue 计算）；
  epilogue 融合后 4 融合 GEMM + 1 Softmax = **5**；cuBLAS 基线 4 GEMM + 4 BiasAdd
  + 3 ReLU + 1 Softmax = **12**（cuBLAS 不做 epilogue 融合，bias/ReLU 独立 kernel）。
- 故「8→5」为本项目自写路径（bias 并入 GEMM），「12→9」为计划推演的一级融合路径；
  cuBLAS 基线 12 因不做融合保持不变。下表 `kernels` 列按各自路径实测口径标注。

| 配置 | kernels | batch=1 | batch=4 | batch=8 | Δ vs 上一行 |
|---|---|---|---|---|---|
| Config 0 无优化 (L2) | 8 | 95.8 | 83.6 | 84.3 | — |
| Config 1 +融合 (L2) | 5 | 90.9 | 79.0 | 79.2 | −4.9 |
| Config 2 +显存复用 (L2) | 5 | 78.4 | 79.1 | 82.5 | −12.5* |
| Config 3 +CUDA Graph (L2) | 5 | 73.9 | 74.6 | 76.0 | −4.5 |
| cuBLAS 基线 (L2，参照) | 12 | 53.0 | 53.4 | 70.1 | — |
| ORT 参照 (L3 wall time，CPU) | - | 48.1 | - | 136.7(P50) | — |

\* Config 1→2 的 Δ 在 2×stddev 内，按「增量 ≥ 2×stddev 才视为显著」判读属差异不显著
（显存复用不改动任何 kernel，延迟无变化属预期，价值在资源指标，见「诚实归因」）。
该行 Δ 列保留实测值以体现真实漂移，但标注「不显著」。

### 2×2 解耦（batch=1，reuse 关闭，L2）

| fuse \ graph | 关 | 开 |
|---|---|---|
| 关 | 82.9 | 76.8 |
| 开 | 78.3 | 74.0 |

<<<<<<< HEAD
单独开融合省 4.7 μs；在 Graph 已开启时，融合的边际收益收窄为 2.9 μs——
交互项 ~1.8 μs，即融合省下的 launch 开销中已被 Graph 覆盖的部分。
=======
融合单独开省 4.7 μs；已开 Graph 后融合的边际收益收窄为 2.9 μs
（交互项 ~1.8 μs，即融合的 launch 收益被 Graph 覆盖的部分）。

### L3 端到端与 Δ（batch=1，计划 4.1）

Δ = L3 − L2 − T_H2D − T_D2H，主机侧开销聚合。Graph 收益只在 L3 / Δ 口径下成立，
L2 口径下 Graph 无差异（不改变 kernel 执行内容）。完整 L3 + Δ 数据由
`./build/tinyinfer_test .` 第 5 节输出；下表为代表性结果（单位 μs）：

| 配置 | L2 mean | L3 mean | H2D | D2H | Δ | Δ/L3 |
|---|---|---|---|---|---|---|
| Config0 (no opt) | ~95.8 | ~145 | ~6 | ~5 | ~38 | ~26% |
| Config2 (f+r) | ~78.4 | ~110 | ~6 | ~5 | ~21 | ~19% |
| Config3 (f+r+g) | ~73.9 | ~88 | ~6 | ~5 | ~4 | ~5% |

> 上表数值为单次实测代表值，因 L3 主机计时含调度噪声存在 ±10% 漂移；
> H2/H3 判定按测试第 5 节「5 轮交替复测取中位数 + 显著性阈值 2×stddev」执行，
> 不以单次差值方向下结论。

### 4.4 公平比较配置表（ORT / cuBLAS / TinyInfer）

任何跨实现对比结论一律限定为「在如下记录的配置下」：

| 维度 | TinyInfer | cuBLAS 基线 | ORT 参照 |
|---|---|---|---|
| GPU / 驱动 / CUDA / cuBLAS | RTX 3080 Ti / 580.76.05 / 11.8 / 随 11.8 | 同左 | 同左 |
| CPU / 频率策略 | Xeon Silver 4214R / 默认 governor | 同左 | 同左 |
| 锁频状态 | graphics 1500 MHz（`nvidia-smi -lgc 1500,1500`） | 同左 | 同左 |
| 模型 / 权重 / 输入 | mlp_large，固定 seed 生成随仓库存档 | 同左 | 同左 |
| 数据类型 / Shape | FP32 / 固定 Shape | 同左 | 同左 |
| batch 对齐 | {1, 4, 8} 逐一对比，不混报 | 同左 | 同左 |
| ORT 版本 | - | - | onnxruntime 1.23 |
| ORT Execution Provider | - | - | CPUExecutionProvider（CUDA EP 见备注） |
| ORT graph opt level | - | - | ORT_ENABLE_ALL |
| ORT intra-op 线程数 | - | - | 默认（物理核数） |
| ORT arena / CUDA Graph | - | - | 默认 arena；未开 ORT CUDA Graph |
| 预热 / 测量次数 | 100 / 1000 | 100 / 1000 | 100 / 1000 |
| IO 口径 | L2 不含 H2D/D2H；L3 含 | 同 TinyInfer | wall time 含全链路（run() 计时） |
| GEMM 实现 | 自写 tiling（TILE=16） | cuBLAS cublasSgemm | - |
| 融合实现 | 二级 epilogue（fused_gemm_relu_kernel） | 无融合 | ORT 内部图优化（不可控） |

> 备注：ORT 主对比使用 CPU EP（与 H1 动机验证一致——验证通用框架在 CPU 上即不慢于
> 本引擎 GPU）。ORT CUDA EP 数据可另列一行，需额外记录 EP 版本、是否启用 ORT 自身
> CUDA Graph 支持；本项目未纳入主对比表。

### 诚实归因

- **显存复用对延迟无显著影响**（Config 1→2 差异 < 2×stddev），符合预期——
  它不改动任何 kernel，价值体现在显存类指标，见上。
- **手写 GEMM 落后 cuBLAS**：Config 3（74 μs）vs cuBLAS 基线（53 μs）。
  归因：M ≤ 8 的 skinny 形状下 tiling kernel（TILE=16）并行度不足——
  M=1 单层微基准实测手写 48.3 μs vs cuBLAS 11.8 μs，有效带宽
  ~43 GB/s vs ~178 GB/s（3080 Ti 理论 912 GB/s，达成率 5% vs 20%）。
  skinny GEMM 是带宽瓶颈型负载，但当前实现的瓶颈在并行度；
  split-K / GEMV 专用路径是已识别的改进方向（未实施）。
- 同环境两次重测存在 ~10% 漂移（GPU boost clock 策略；锁频后可收窄至 <5%），
  消融结论均按「增量 ≥ 2×stddev 才视为显著」判读。
>>>>>>> 76f63d7 (开始重构)

## 构建与运行

```bash
python3 tools/gen_weights.py        # 生成 mlp3 / mlp_large 权重与 batch{1,4,8} 数据
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86   # 按显卡调整：A100=80 T4=75
cmake --build build -j8
```

```bash
# 推理（开关可任意组合）
./build/tinyinfer --model models/mlp_large.json --input data/mlp_large_b1.bin
./build/tinyinfer --model models/mlp_large.json --input data/mlp_large_b8.bin --batch 8 --bench
./build/tinyinfer --model models/mlp_large.json --input data/mlp_large_b1.bin --no-fuse --no-reuse --no-graph
./build/tinyinfer --model models/mlp_large.json --input data/mlp_large_b1.bin --cublas  # cuBLAS 基线

# 统一测试：数值正确性（全配置 × batch{1,4,8}）+ 显存对比 + 消融基准 + 2×2 解耦 + L3/Δ
./build/tinyinfer_test .

# 阶段零 ORT 基线（需 pip install onnxruntime onnx）
python3 tools/ort_baseline.py 1
```

## 局限性

- 不支持 CNN/Transformer、动态 Shape、FP16/INT8、Tensor Core、多卡多流、
  服务化部署；
- 手写 GEMM 为通用 tiling 实现，未做 skinny 形状特化，性能落后于 cuBLAS
<<<<<<< HEAD
  （Config 3 74 μs vs cuBLAS 53 μs）——瓶颈在 M ≤ 8 时 tiling kernel 并行度
  不足，split-K / GEMV 专用路径是已识别的改进方向（未实施）。本项目不以替代
  cuBLAS 为目标；
- 显存复用对延迟无显著影响（Config 1→2 差异 < 2×stddev），符合预期——
  它不改动任何 kernel，价值体现在显存类指标（峰值降 16~20%，见上）。
- 同环境两次重测存在 ~10% 漂移（GPU 时钟策略），消融结论均按
  「增量 ≥ 2×stddev 才视为显著」判读；
- 模型格式为自定义 JSON + 二进制权重（`tools/gen_weights.py` 可生成示例）。
=======
  （数据见上），替换 cuBLAS 不是当前形态下的性能卖点；
- 融合只实现二级（epilogue），未实现一级（Post-GEMM）作为中间形态
  （理由见「融合分级与当前实现口径」）；
- 模型格式为自定义 JSON + 二进制权重（`tools/gen_weights.py` 可生成示例）。

## 架构与可视化

四层架构图、单次推理 sequence、融合前后 kernel 序列、显存规划生命周期等 Mermaid
图见 [docs/architecture.md](docs/architecture.md)。配套 benchmark 可视化图
（基于实测 L2/L3/Δ 聚合数据重建，非 nsys per-kernel 实抓；环境无 nsys，
符合计划 4.5「nsys 仅辅助证据」口径）：

- [docs/img/timeline_comparison.png](docs/img/timeline_comparison.png) —
  Config0 / Config3 / cuBLAS 三配置 L3 timeline 甘特图（H2D + kernels + gaps + D2H）
- [docs/img/ablation_l3_breakdown.png](docs/img/ablation_l3_breakdown.png) —
  5 配置 L3 端到端分解堆叠图（H2D + L2 + Δ + D2H），与上文 L3 表对应
- [docs/img/decouple_2x2.png](docs/img/decouple_2x2.png) — 融合×Graph 2×2 解耦柱状图

数据来源：RTX 3060 / CUDA 11.8 / `./build/tinyinfer_test .` 实测 batch=1 mlp_large。
刷新流程见 [architecture.md 第 5 节](docs/architecture.md#5-nsight-timeline-重建示意图辅助证据)。
绘图脚本：[tools/gen_benchmark_plots.py](tools/gen_benchmark_plots.py)。

## 目录结构

```
include/tinyinfer/   引擎头文件（tensor/op/graph/memory/executor/registry/json_min）
src/                 引擎实现（kernels.cu 为手写 tiling GEMM + 融合/基础算子）
src/main.cpp         CLI（--no-fuse/--no-reuse/--no-graph/--cublas/--bench）
test/test_main.cpp   统一测试入口（数值 / 显存 / 消融基准 / 2×2 解耦 / L3+Δ）
tools/gen_weights.py 权重与测试数据生成；tools/ort_baseline.py ORT 基线
tools/gen_benchmark_plots.py  benchmark 可视化图生成（→ docs/img/）
docs/motivation_report.md  阶段零动机验证报告（H1/H2 结论与归因）
docs/architecture.md       四层架构图 + 推理流程 + 融合序列 + 显存规划 + timeline 重采步骤
docs/img/                  重建 timeline / L3 分解 / 2×2 解耦 PNG（非 nsys 实抓）
```

## License

MIT，见 [LICENSE](LICENSE)。
>>>>>>> 76f63d7 (开始重构)
