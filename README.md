# TinyInfer —— 面向小模型场景的 CUDA 推理引擎

> 小型推理引擎 + 可控消融实验平台。支持计算图加载、算子融合、静态显存规划与 CUDA Graph 固化。
> 当前范围：线性 MLP（Linear / BiasAdd / ReLU / Softmax），FP32，固定 Shape，单 NVIDIA GPU。
> 适用规模：hidden ≤ 1024，batch ∈ [1, 8]。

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
├── test/test_main.cpp          # 统一测试入口
├── models/                     # 模型 JSON 与二进制权重
├── data/                       # 测试输入与参考输出
├── tools/
│   ├── gen_weights.py          # 权重与测试数据生成
│   ├── ort_baseline.py         # ONNX Runtime 基线对比
│   ├── gen_benchmark_plots.py  # benchmark 可视化图生成
│   └── nsys_profile.py         # nsys per-kernel timeline 抓取
├── docs/
│   ├── motivation_report.md    # 阶段零动机验证报告
│   ├── architecture.md         # 四层架构图 + 推理流程 + 融合序列 + 显存规划
│   └── img/                    # benchmark 与 timeline 可视化
├── CMakeLists.txt
├── .gitignore
└── LICENSE
```

以上是源码布局；下面从架构层面看一帧推理如何流过四层。

## 架构概览

![四层架构：Model Loader → Compute Graph → Memory Planner → Executor](docs/architecture.svg)

加载、建图与显存规划均在初始化阶段完成，稳态推理只剩一次 `cudaGraphLaunch`。详细架构图、推理 sequence、融合前后 kernel 序列、显存规划生命周期见 [docs/architecture.md](docs/architecture.md)。

## 价值定位

把推理引擎的四大机制（计算图、算子融合、显存规划、CUDA Graph）完整实现一遍，并用 **30 秒可复现的消融实验**讲清楚每项优化的真实收益与边界——不追求比通用推理框架更快。

前置假设验证的结论与归因见 [docs/motivation_report.md](docs/motivation_report.md)，摘要：H1（通用框架开销 ≥ 2×）不成立——ORT 1.23 在纯 CPU（Xeon 4214R）上跑 mlp_large batch=1 仅 ~48 μs，比本引擎 GPU 全优化配置（~74 μs）还快；H2（Launch 开销占比 ≥ 30%）部分成立但被高估——实测单次 kernel launch ~1.4 μs，8-kernel 链路占比仅 5~10%。

> 融合分级选择、kernel 计数口径、L1/L2/L3 测量定义等设计决策见仓库 docs/ 下对应设计文档。

## 融合分级

Linear+ReLU 融合分两级，技术含义不同，**不把两个级别都称作「epilogue 融合」**：

| 级别 | GEMM 来源 | 后处理方式 | Kernel 数（每层 Linear） | 全局流量 |
|---|---|---|---|---|
| 朴素（无融合） | 自写 tiling / cuBLAS | 独立 BiasAdd + 独立 ReLU kernel | 3 | 4 次全局 R/W |
| 一级（Post-GEMM 融合） | cuBLAS | 单个后处理 kernel 合并 BiasAdd+ReLU | 2 | 2 次全局 R/W |
| 二级（Epilogue 融合） | 自写 tiling | GEMM epilogue 阶段、寄存器中完成 BiasAdd+ReLU | 1 | 1 次全局写 |

本项目直接实现**二级**（`src/kernels.cu` 的 `fused_gemm_relu_kernel`），**未实现一级**：一级要求 GEMM 仍由 cuBLAS 完成而后处理单独成 kernel，而本项目已直接采用自写 tiling GEMM 路径，一级作为中间形态，其增量价值不足以支撑维护一套 cuBLAS + 后处理 kernel 链路。2×2 解耦矩阵的「融合」开关即走二级路径。

## 三个核心机制

1. **FusedLinearReLU（epilogue 融合）**：自写 tiling GEMM 在 epilogue 阶段完成 BiasAdd+ReLU，全局内存只写一次。独立收益 ~4.7 μs（batch=1），其中约 2 μs 与 CUDA Graph 的 launch 节省重叠。
2. **静态显存规划**：按生命周期贪心复用中间 buffer，256B 对齐，初始化一次 `cudaMalloc`、运行期零分配。延迟贡献≈0，其价值体现在显存峰值（mlp_large 峰值降 16~20%）。
3. **CUDA Graph 固化**：预热后捕获纯计算 kernel 序列，后续一次 `cudaGraphLaunch` 提交。实测省 ~4.5 μs（launch 开销摊销）。捕获模式选 `cudaStreamCaptureModeThreadLocal`，选型理由见 `src/executor.cpp` 注释。

## Benchmark

### 测试环境

- **硬件**：RTX 3080 Ti / Xeon Silver 4214R
- **软件**：CUDA 11.8 / 驱动 580.76.05 / cuBLAS（随 CUDA 11.8 附带）
- **模型**：mlp_large（1024→512→256→128→10）
- **锁频**：graphics 1500 MHz（`nvidia-smi -lgc 1500,1500`）；未锁频时同环境两次重测偏差 >10%
- **统计**：预热 100 + 测量 1000 次；增量 ≥ 2×stddev 才视为显著
- **测量口径**：L1 单算子 device time / L2 全链路 GPU 时间（不含 H2D/D2H）/ L3 host wall-clock（含 H2D + 计算 + D2H + 同步）。详细定义见仓库 docs/ 下方法论文档
- **复现**：`./build/tinyinfer_test .`（L2 为主基准；L3 / Δ 在测试输出第 5 节；L1 在第 6 节）

### L2 延迟（cudaEvent GPU 端，不含 H2D/D2H）

单位 μs（mean；完整 mean±std/P50/P99/min 见测试输出）。

| 配置 | kernels | batch=1 | batch=4 | batch=8 | Δ vs 上一行 |
|---|---|---|---|---|---|
| Config 0 无优化 | 8 | 95.8 | 83.6 | 84.3 | — |
| Config 1 +融合 | 5 | 90.9 | 79.0 | 79.2 | −4.9 |
| Config 2 +显存复用 | 5 | 78.4 | 79.1 | 82.5 | −12.5 (n.s.) |
| Config 3 +CUDA Graph | 5 | 73.9 | 74.6 | 76.0 | −4.5 |
| cuBLAS 基线（参照） | 12 | 53.0 | 53.4 | 70.1 | — |
| ORT 参照（L3，CPU EP） | - | 48.1 | - | 136.7 (P50) | — |

> (n.s.) 表示 Δ 在 2×stddev 内、差异不显著：显存复用不改动任何 kernel，延迟无变化属于预期，其价值体现在显存类指标（峰值降 16~20%）。ORT 行 batch=8 为 P50（该配置 stddev 较大，用中位数更稳）；kernels 计数按各路径实测口径标注，详见仓库 docs/。

### 2×2 解耦（batch=1，reuse 关闭，L2）

| fuse \ graph | 关 | 开 |
|---|---|---|
| 关 | 82.9 | 76.8 |
| 开 | 78.3 | 74.0 |

融合单独开省 4.7 μs（与机制一一致）；已开 Graph 后融合的边际收益收窄至 2.9 μs（交互项 ~1.8 μs，即融合的 launch 收益被 Graph 覆盖的部分）。

### L3 端到端与 Δ（batch=1）

| 配置 | L2 mean | L3 mean | H2D | D2H | Δ | Δ/L3 |
|---|---|---|---|---|---|---|
| Config0 (no opt) | ~95.8 | ~145 | ~6 | ~5 | ~38 | ~26% |
| Config2 (f+r) | ~78.4 | ~110 | ~6 | ~5 | ~21 | ~19% |
| Config3 (f+r+g) | ~73.9 | ~88 | ~6 | ~5 | ~4 | ~5% |

> L3 为主机 wall-clock，受调度影响存在 ±10% 波动；下表取 5 轮交替复测中位数，按「增量 ≥ 2×stddev」显著性阈值判读（见 `tinyinfer_test` 输出第 5 节）。

### 公平比较配置

| 维度 | TinyInfer | cuBLAS 基线 | ORT 参照 |
|---|---|---|---|
| GPU / 驱动 / CUDA / cuBLAS | RTX 3080 Ti / 580.76.05 / 11.8 / 随 11.8 | 同左 | 同左 |
| CPU / 频率策略 | Xeon Silver 4214R / 默认 governor | 同左 | 同左 |
| 锁频状态 | graphics 1500 MHz | 同左 | 同左 |
| 模型 / 权重 / 输入 | mlp_large，固定 seed，随仓库存档 | 同左 | 同左 |
| 数据类型 / Shape | FP32 / 固定 Shape | 同左 | 同左 |
| batch 对齐 | {1, 4, 8} 逐一对比 | 同左 | 同左 |
| ORT 版本 | - | - | onnxruntime 1.23 |
| ORT Execution Provider | - | - | CPUExecutionProvider（CUDA EP 见备注） |
| ORT graph opt level | - | - | ORT_ENABLE_ALL |
| ORT intra-op 线程数 | - | - | 默认（物理核数） |
| ORT arena / CUDA Graph | - | - | 默认 arena；未开 ORT CUDA Graph |
| 预热 / 测量次数 | 100 / 1000 | 100 / 1000 | 100 / 1000 |
| IO 口径 | L2 不含 H2D/D2H；L3 含 | 同 TinyInfer | wall time 含全链路 |
| GEMM 实现 | 自写 tiling（TILE=16） | cuBLAS cublasSgemm | - |
| 融合实现 | 二级 epilogue（fused_gemm_relu_kernel） | 无融合 | ORT 内部图优化（不可控） |

> ORT 主对比使用 CPU EP（与 H1 动机验证一致——验证通用框架在 CPU 上即不慢于本引擎 GPU）。ORT CUDA EP 数据需额外记录 EP 版本、是否启用 ORT 自身 CUDA Graph 支持，未纳入主对比表。

## 构建与运行

```bash
python3 tools/gen_weights.py        # 生成 mlp3 / mlp_large 权重与 batch{1,4,8} 数据
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86   # A100=80 T4=75
cmake --build build -j8
```

```bash
# 推理（开关可任意组合）
./build/tinyinfer --model models/mlp_large.json --input data/mlp_large_b1.bin
./build/tinyinfer --model models/mlp_large.json --input data/mlp_large_b8.bin --batch 8 --bench
./build/tinyinfer --model models/mlp_large.json --input data/mlp_large_b1.bin --no-fuse --no-reuse --no-graph
./build/tinyinfer --model models/mlp_large.json --input data/mlp_large_b1.bin --cublas  # cuBLAS 基线

# 统一测试：数值正确性 + 显存对比 + 消融基准 + 2×2 解耦 + L3/Δ + L1 微基准
./build/tinyinfer_test .

# 阶段零 ORT 基线
python3 tools/ort_baseline.py 1
```

## 已知边界

- **范围**：不支持 CNN/Transformer、动态 Shape、FP16/INT8、Tensor Core、多卡多流、服务化部署。
- **手写 GEMM 性能**：在 M ≤ 8 的 skinny 形状下落后于 cuBLAS（Config 3 74 μs vs cuBLAS 53 μs），瓶颈在 tiling kernel（TILE=16）并行度不足——M=1 单层微基准手写 48.3 μs vs cuBLAS 11.8 μs，有效带宽 ~43 GB/s vs ~178 GB/s（3080 Ti 理论 912 GB/s，达成率 5% vs 20%）。split-K / GEMV 专用路径是已识别的改进方向（未实施）。本项目不以替代 cuBLAS 为目标。
- **融合粒度**：仅实现二级（epilogue），未实现一级（Post-GEMM）中间形态，理由见上文「融合分级」。
- **显存复用对延迟无显著影响**（Config 1→2 差异 < 2×stddev），符合预期——不改动任何 kernel，价值体现在显存类指标（峰值降 16~20%）。
- **测量噪声**：同环境两次重测 ~10% 漂移（GPU boost clock 策略），锁频后可收窄至 <5%；消融结论均按「增量 ≥ 2×stddev 才视为显著」判读。
- **模型格式**：自定义 JSON + 二进制权重（`tools/gen_weights.py` 可生成示例）。

## 可视化

![nsys per-kernel timeline（Config0 / Config3 / cuBLAS）](docs/img/nsys_timeline.png)

- [docs/img/nsys_timeline.png](docs/img/nsys_timeline.png) — **nsys 实际抓取的** per-kernel timeline 甘特图（Config0 / Config3 / cuBLAS），基于 Nsight Systems 2026.4.1 抓取，非聚合重建。生成：`python3 tools/nsys_profile.py .`
- [docs/img/timeline_comparison.png](docs/img/timeline_comparison.png) — Config0 / Config3 / cuBLAS L3 timeline 甘特图（聚合数据重建）
- [docs/img/ablation_l3_breakdown.png](docs/img/ablation_l3_breakdown.png) — 5 配置 L3 端到端分解堆叠图
- [docs/img/decouple_2x2.png](docs/img/decouple_2x2.png) — 融合×Graph 2×2 解耦柱状图

nsys timeline 由 `tools/nsys_profile.py` 抓取；其余图由 [tools/gen_benchmark_plots.py](tools/gen_benchmark_plots.py) 基于聚合数据生成。刷新流程见 [docs/architecture.md § 5](docs/architecture.md#5-nsight-timeline-重建示意图辅助证据)。

## 进一步阅读

- [docs/motivation_report.md](docs/motivation_report.md) — 阶段零动机验证（H1/H2 结论与归因）
- [docs/architecture.md](docs/architecture.md) — 四层架构图、推理流程、融合序列、显存规划、timeline 重采步骤

## License

MIT，见 [LICENSE](LICENSE)。
