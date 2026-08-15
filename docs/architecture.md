# TinyInfer 架构与执行流程图（计划任务 4.3 展示项）

本文档用 Mermaid 图示引擎的四层架构、单次推理流程、融合前后的 kernel 序列对比、
静态显存规划生命周期。所有 Mermaid 图在支持 Mermaid 渲染的 Markdown 预览器
（GitHub / VS Code + Mermaid 插件 / Typora 等）中可直接渲染。

Nsight timeline 截图：本环境已安装 Nsight Systems，nsys 实抓的 per-kernel
timeline 已归档为 [img/nsys_timeline.png](img/nsys_timeline.png)
（`python3 tools/nsys_profile.py .` 生成）。按计划 4.5「nsys 仅作辅助证据」的
口径，下面同时保留「基于实测 L2/L3/Δ 聚合数据按 kernel 数等比例重建」的示意
timeline 图，明确标注非 nsys 实抓；nsys timeline 中相邻 kernel 的间隙不等于
launch 开销，H2 判定不依赖 timeline 图。

---

## 1. 四层架构图

```mermaid
flowchart TB
    subgraph L1["Model Loader"]
        J[JSON + bin weights] --> P[parse_file + LayerCfg]
        P --> B["build_graph (DAG + fusion pass)"]
    end
    subgraph L2["Compute Graph (DAG)"]
        T[tensors: shape/offset/lifetime]
        N[nodes: Op instance + I/O tids]
        K[topo_order: Kahn with tensor->consumers adjacency]
        A[analyze_lifetimes: first_use / last_use]
    end
    subgraph L3["Memory Planner"]
        MP["plan(graph, order, reuse)"]
        AL["allocate(graph): single cudaMalloc, 256B aligned"]
    end
    subgraph L4["Executor (single Stream)"]
        RU["run_once_on_stream: topo-order dispatch"]
        CG["capture_cuda_graph: ThreadLocal mode (plan 3.3)"]
        GL["cudaGraphLaunch (Graph mode)"]
        SY["cudaStreamSynchronize"]
    end
    B --> L2
    L2 --> MP
    MP --> AL
    AL --> RU
    RU --> CG
    CG --> GL
    GL --> SY
```

关键设计：
- L1→L2：构建期完成融合 pass（`can_fuse = next layer is plain ReLU`），输出含
  `FusedLinearReLU` 节点的 DAG。
- L2→L3：`analyze_lifetimes` 输出每个 tensor 的 `[first_use, last_use]` 区间，
  供 `MemoryPlanner` 贪心复用。
- L3→L4：一次 `cudaMalloc` 拿到统一 buffer，后续 `topo_order` 调度按 offset 写。
- L4 内部：`prepare()` 中预热一次→`cudaStreamBeginCapture(ThreadLocal)`→
  `cudaStreamEndCapture`→`cudaGraphInstantiate`，Graph 模式下 `run()` 只调
  `cudaGraphLaunch`。

---

## 2. 单次推理执行流程（Graph 模式，Config3）

```mermaid
sequenceDiagram
    participant Host
    participant Memcpy as cudaMemcpy (H2D)
    participant Graph as cudaGraphLaunch
    participant Stream as CUDA Stream
    participant Devcpy as cudaMemcpy (D2H)
    Host->>Memcpy: set_input(h_input, batch)
    Note over Memcpy: legacy default stream,<br/>与 Graph stream 有序
    Host->>Graph: run()
    Graph->>Stream: submit captured nodes (1x cudaGraphLaunch)
    loop N=5 fused nodes
        Stream->>Stream: kernel launch (fused_gemm_relu / softmax)
    end
    Stream-->>Host: cudaStreamSynchronize (implicit)
    Host->>Devcpy: get_output(h_output)
    Devcpy-->>Host: result
```

非 Graph 模式（Config0/1/2）将 `Graph->>Stream` 替换为 `Host` 逐节点 dispatch：
N 次 kernel launch，每次 `cudaLaunchKernel` 走完整 driver 调用路径——这正是
Graph 压缩的 Δ 来源（计划 3.3）。

---

## 3. 融合前后 kernel 序列对比（mlp_large，4×Linear+3×ReLU+Softmax）

```mermaid
flowchart LR
    subgraph Naive["Naive (Config0, 8 kernels)"]
        N1[Linear GEMM]:::kern --> N2[BiasAdd]:::kern
        N2 --> N3[ReLU]:::kern
        N3 --> N4[GEMM]:::kern --> N5[BiasAdd]:::kern --> N6[ReLU]:::kern
        N6 --> N7[GEMM]:::kern --> N8[BiasAdd]:::kern --> N9[ReLU]:::kern
        N9 --> N10[GEMM]:::kern --> N11[BiasAdd]:::kern --> N12[Softmax]:::kern
    end
    subgraph Fused["Epilogue Fused (Config1/2/3, 5 kernels)"]
        F1[FusedLinearReLU<br/>GEMM+Bias+ReLU]:::fused
        F2[FusedLinearReLU]:::fused
        F3[FusedLinearReLU]:::fused
        F4[FusedLinearReLU]:::fused
        F5[Softmax]:::kern
        F1 --> F2 --> F3 --> F4 --> F5
    end
    classDef kern fill:#55A868,color:#fff
    classDef fused fill:#C44E52,color:#fff
```

融合分级的口径见 README「融合分级与当前实现口径」节。本项目直接实现二级
（epilogue 融合），跳过一级（Post-GEMM 融合，理由见 README）。Naive 路径中
bias 与 ReLU 各占一次独立 kernel（全局内存各读写一次），Fused 路径中 4 个
FusedLinearReLU kernel 在 GEMM epilogue 阶段、结果仍在寄存器中时完成 BiasAdd+ReLU，
全局内存只写一次。

---

## 4. 静态显存规划生命周期示意图

mlp_large batch=1 的中间张量生命周期（按拓扑序执行 `[0..7]`）：

```mermaid
gantt
    title mlp_large batch=1: tensor lifetimes (topo order 0..7)
    dateFormat X
    axisFormat %s
    section h1 = L1 out (M,512)
    h1 :a1, 0, 4
    section h2 = L2 out (M,256)
    h2 :a2, 2, 6
    section h3 = L3 out (M,128)
    h3 :a3, 4, 7
    section logits = L4 out (M,10)
    logits :a4, 6, 8
```

- 朴素分配：4 块中间 buffer 各自 `cudaMalloc`，峰值 = 4 个张量尺寸之和。
- 复用规划（`reuse=true`）：按生命周期贪心配对不重叠区间，mlp_large 4 个
  中间张量复用为 3 块 buffer，峰值降 ~20%；mlp_residual 分支 DAG 7 张量复用
  为 4 块 buffer，峰值降 ~41%。实测数据见 `tinyinfer_test .` 第 2 节输出。

---

## 5. Nsight timeline 重建示意图（辅助证据）

nsys 实抓的 per-kernel timeline 由 `tools/nsys_profile.py` 生成（Config0 /
Config3 / cuBLAS 三配置对比）。下表后三图为以实测 L2/L3/Δ 聚合数据按 kernel
数等比例重建的 timeline（kernel 段 = L2/N，gap 段 = Δ/(N−1)），明确**非**
nsys per-kernel 实抓。这些图作为 README 与动机报告「Δ 归因」的辅助证据存档；
H2/H3 判定**只使用 Δ 指标**，不依赖这些图（计划 4.5）。

| 图 | 内容 |
|---|---|
| [nsys_timeline.png](img/nsys_timeline.png) | **nsys 实抓** per-kernel timeline：Config0 / Config3 / cuBLAS |
| [timeline_comparison.png](img/timeline_comparison.png) | Config0 / Config3 / cuBLAS 三配置 L3 甘特图：H2D + [kernels + gaps] + D2H |
| [ablation_l3_breakdown.png](img/ablation_l3_breakdown.png) | 5 配置 L3 端到端分解堆叠图：H2D + L2 + Δ + D2H |
| [decouple_2x2.png](img/decouple_2x2.png) | 融合×Graph 2×2 解耦柱状图，含交互项注解 |

数据来源：RTX 3080 Ti / CUDA 11.8 / 驱动 580.76.05，`./build/tinyinfer_test .`
实测 batch=1 mlp_large。重新采集数据后运行 `python3 tools/gen_benchmark_plots.py`
即可刷新图（脚本内嵌最新一次实测值）。

### 重新采集数据并刷新图的步骤

```bash
# 1. 锁频（可选但推荐；本机若支持 nvidia-smi -lgc）
sudo nvidia-smi -lgc <graphics_clock>,<graphics_clock>

# 2. 跑测试拿最新聚合数据
./build/tinyinfer_test . > /tmp/bench.txt
# 从 /tmp/bench.txt 提取 batch=1 L2 表与 L3/Δ 表，更新
# tools/gen_benchmark_plots.py 顶部的 L2 / L3_BREAKDOWN / DECOUPLE 三个字典

# 3. 重新出图
python3 tools/gen_benchmark_plots.py

# 4. 补抓 nsys 实抓 per-kernel timeline（输出 docs/img/nsys_timeline.png）
python3 tools/nsys_profile.py .
```

---

## 6. 关键文件索引

| 组件 | 文件 |
|---|---|
| 模型加载 / DAG 构建 / 权重 RAII | `src/model.cpp`, `include/tinyinfer/model.h` |
| 拓扑排序 + 生命周期分析（邻接表优化后） | `src/graph.cpp` |
| 静态显存规划 | `src/memory.cpp`, `include/tinyinfer/memory.h` |
| 执行引擎 + L1/L2/L3 计时 + CUDA Graph | `src/executor.cpp`, `include/tinyinfer/executor.h` |
| 手写 tiling GEMM + 融合 kernel | `src/kernels.cu` |
| DeviceBuffer RAII | `include/tinyinfer/common.h` |
| 统一测试入口（数值 / 显存 / 消融 / 2×2 / L3+Δ / L1 微基准） | `test/test_main.cpp` |
| 绘图脚本 | `tools/gen_benchmark_plots.py` |
| nsys profiling + timeline 图 | `tools/nsys_profile.py` |