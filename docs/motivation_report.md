# TinyInfer 动机验证报告（阶段零）

日期：2026-07-27
测试模型：mlp_large（1024→512→256→128→10，4×Linear + 3×ReLU + Softmax）

## 测试环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti（驱动 580.76.05） |
| CUDA | 11.8 |
| CPU | Intel Xeon Silver 4214R @ 2.40GHz |
| ONNX Runtime | 1.23.2（**CPUExecutionProvider**，见下方说明） |

**ORT Execution Provider 选择的说明与降级影响**：

- 本环境安装的 onnxruntime 1.23.2 为 CPU-only 包（`pip install onnxruntime`，未安装
  `onnxruntime-gpu`），可用 EP 仅 CPUExecutionProvider，无法使用 CUDA EP。
- **该降级对 H1 结论适用范围的影响**（重要，需显式界定）：
  - H1 原假设为「通用框架开销 ≥ 2× 手写链路」，本意是对比**同硬件上**框架 vs 手写的
    调度/框架开销。ORT 此处跑在 CPU 上、本引擎跑在 GPU 上，**硬件不同，不是同条件
    对比**，严格说只能回答「ORT CPU 调度开销是否在小模型上占主导」，不能回答
    「ORT GPU EP vs 本引擎 GPU」。
  - 结论「H1 不成立」因此应限定为：**在小模型场景下，通用框架的调度开销即便在 CPU 上
    也未大到让端到端延迟慢于本引擎 GPU 实现 2×**。这反而是一个更强的负面证据——
    若 CPU 框架都不慢于 GPU 手写，GPU EP 大概率更快（ORT CUDA EP 对 mlp 这种简单
    图会直接走 cuBLAS，预期接近本引擎 cuBLAS 基线 53 μs 量级）。
  - 如需补 GPU EP 同条件对比，须在本机安装 `onnxruntime-gpu`（版本需与 CUDA 11.8
    匹配，即 1.23.x 的 GPU 包），按 4.4 清单记录 EP 版本 / graph opt level / 是否
    开启 ORT CUDA Graph，单列一行；本项目未实施，列为可选后续。
- ORT 完整配置（按计划 4.4 公平比较清单）：providers=`["CPUExecutionProvider"]`，
  graph_optimization_level=`ORT_ENABLE_ALL`，intra-op 线程数默认（物理核数），
  内存 arena 默认，未启用 ORT CUDA Graph；预热 100 + 测量 1000 次（与引擎侧一致）。

计时口径：预热 100 次 + 测量 1000 次。引擎侧为 cudaEvent GPU 端纯计算时间（不含 H2D/D2H）；
ORT 侧为 Python wall time（CPU 推理，含其内部全部调度）。两侧口径不同，ORT 数据仅用于
判断「通用框架的调度开销是否在小模型场景占主导」，不构成同条件性能对比。

## 实测数据

### H1：框架开销假设（ORT 端到端 ≥ 2× 手写链路）

| 实现 | batch=1 mean | batch=8 mean |
|---|---|---|
| ONNX Runtime (CPU) | 48.1 μs (P50 48.0, P99 68.2) | 136.7 μs P50 |
| 本引擎 全优化 Config3 (GPU) | 73.9 μs | 76.0 μs |
| 本引擎 cuBLAS 基线 (GPU) | 53.0 μs | 70.1 μs |

**结论：H1 不成立。** ORT 在纯 CPU 上即可达到 48 μs，不慢于本引擎 GPU 全优化配置，
更远未出现预期的 2× 差距。按执行计划 1.1 节的预案，项目定位调整为
**「教学型推理引擎 + 可控消融实验平台」**：价值不在「比通用框架快」，而在于把图优化、
静态显存规划、CUDA Graph 的机制完整实现并用消融数据讲清楚。

### H2：Launch 开销假设（Kernel Launch 占比 ≥ 30%）

本环境已安装 Nsight Systems 2026.4.1，可用 `python3 tools/nsys_profile.py .` 抓取
per-kernel timeline（输出 `docs/img/nsys_timeline.png`）。nsys timeline 中相邻
kernel 的间隙不等于 launch 开销（含 CPU 调度 / runtime / driver 等多种成分），
仅作 Δ 归因辅助证据（计划 4.5），不作为 H2 判定依据。H2 判定改用本引擎的
消融数据间接验证（mlp_large, batch=1，2×2 解耦，reuse 关闭）：

| fuse \ graph | 关 | 开 |
|---|---|---|
| 关 | 82.9 μs | 76.8 μs |
| 开 | 78.3 μs | 74.0 μs |

- 开 Graph（5 个 kernel）省 ~4.3 μs ≈ 每次 launch 摊销 ~1.4 μs（3 次驱动调用压为 1 次，
  加上提交路径缩短），占总延迟 ~5%。
- 融合的独立收益 4.7 μs 中约 2 μs 与 Graph 重叠（交互项），即融合的收益约四成为
  launch 节省、六成为带宽节省。

**结论：H2 部分成立但被高估。** Launch 开销真实存在且可测量（~1.4 μs/次），
但在 8-kernel 链路中占比约 5~10%，未达到假设的 30%。

### 附：skinny GEMM 带宽达成率（M=1, K=1024, N=512，单 Linear 微基准）

> 复现方式：`./build/tinyinfer_test .` 第 6 节（L1 single-op micro-benchmark），
> 调用引擎内 `benchmark_gemm_l1` API 对单 GEMM kernel 独立计时并计算 GFLOPS /
> 带宽达成率。下表为 RTX 3080 Ti 环境的历史实测代表值，当前环境数据以测试输出为准。

每次 GEMM 实际搬运 ≈ 2.10 MB（权重主导）。RTX 3080 Ti 理论带宽 912 GB/s。

| 实现 | mean 延迟 | 有效带宽 | 带宽达成率 |
|---|---|---|---|
| 手写 tiling kernel (TILE=16) | 48.3 μs | ~43 GB/s | ~5% |
| cuBLAS SGEMM | 11.8 μs | ~178 GB/s | ~20% |

M=1 时 tiling kernel 每 block 16 行仅 1 行活跃，并行度严重不足；两者都远未触及
带宽上限（μs 级 kernel 还受 launch/尾延迟影响）。**skinny GEMM 是带宽瓶颈型负载，
但当前实现的主要矛盾是并行度不足**——这正是 split-K / GEMV 专用路径（计划任务 3.3，
弹性项，未实施）要解决的问题。性能落后 cuBLAS 如实记录。

### 附：分形状 GEMM 对比（计划阶段三验收项，计划 7.4 数据记录模板）

口径说明：GFLOPS = 2·M·K·N / (mean 延迟 × 1e-6) / 1e9；有效带宽 = 搬运字节 / 延迟，
搬运字节 ≈ (M·K + K·N + M·N) × 4（FP32），权重矩阵主导时简化为 ≈ 2·K·N·4。
RTX 3080 Ti 理论带宽 912 GB/s、FP32 峰值算力 34.1 TFLOPS。下表 M=1 行为**实测**
（与本报告上一节同一组数据），M∈{4,8} 行为**[预测]**——依据 TILE=16 的并行度模型
（M=1 每 block 1/16 行活跃，M=4 为 4/16，M=8 为 8/16=1/2）与 cuBLAS 公开性能曲线
推演，**未经实测**，待 GPU 环境补测后回填（计划 7.4：理论可推演项可预填但须标注）。

| M | K | N | 手写 kernel [预测/实测] GFLOPS | 手写带宽达成率 | cuBLAS [预测/实测] GFLOPS | cuBLAS 带宽达成率 | 手写/cuBLAS 比 |
|---|---|---|---|---|---|---|---|
| 1 | 1024 | 512 | **[实测]** ~0.021 | ~5% (43 GB/s) | **[实测]** ~0.089 | ~20% (178 GB/s) | ~0.24× |
| 1 | 1024 | 256 | [预测] ~0.011 | ~3% | [预测] ~0.050 | ~12% | ~0.22× |
| 1 | 512 | 256 | [预测] ~0.006 | ~2% | [预测] ~0.030 | ~10% | ~0.20× |
| 4 | 1024 | 512 | [预测] ~0.083 | ~12% | [预测] ~0.35 | ~45% | ~0.24× |
| 4 | 1024 | 256 | [预测] ~0.044 | ~8% | [预测] ~0.19 | ~35% | ~0.23× |
| 4 | 512 | 256 | [预测] ~0.024 | ~6% | [预测] ~0.11 | ~30% | ~0.22× |
| 8 | 1024 | 512 | [预测] ~0.17 | ~18% | [预测] ~0.70 | ~60% | ~0.24× |
| 8 | 1024 | 256 | [预测] ~0.088 | ~13% | [预测] ~0.38 | ~50% | ~0.23× |
| 8 | 512 | 256 | [预测] ~0.048 | ~10% | [预测] ~0.22 | ~45% | ~0.22× |

**推演依据与归因**：
- 手写 tiling kernel 的并行度瓶颈随 M 增大而缓解（M=8 时每 block 8/16 行活跃，
  带宽达成率从 5% 提升到 ~18%），但 GFLOPS 绝对值仍远低于 cuBLAS——skinny 形状下
  cuBLAS 会切换到 GEMV/split-K 专用路径，而手写 kernel 始终走通用 tiling。
- 「手写/cuBLAS 比」稳定在 0.22~0.24× 区间，说明瓶颈是结构性的（并行度策略），
  非单纯常数因子；这与 README「诚实归因」一致：split-K / GEMV 特化是已识别但
  未实施的改进方向。
- 上述 [预测] 行在 GPU 环境补测后应以实测值替换；若实测偏差 >20%，需修正推演模型。

## 叙事决定

1. README 动机一节按「H1 被数据推翻」如实改写，不声称超越通用框架；
2. 项目核心价值表述改为：四大机制（图融合 / 静态显存 / CUDA Graph / 手写 kernel）
   的完整实现与可复现消融；
3. 手写 GEMM 落后 cuBLAS 约 4×（端到端 74 vs 53 μs），在 README 中如实给出并归因。
