// 执行引擎：拓扑调度 + 单 Stream 顺序执行 + CUDA Graph 固化
#include "tinyinfer/executor.h"
#include "tinyinfer/common.h"
#include "tinyinfer/kernels_launcher.h"
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace tinyinfer {

// 由采样序列计算统计量（mean / stddev / P50 / P99 / min，微秒）
static BenchStats stats_from_samples(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    BenchStats s;
    s.iters = (int)samples.size();
    s.min_us = samples.front();
    s.p50_us = samples[(size_t)(s.iters * 0.50)];
    s.p99_us = samples[std::min((size_t)(s.iters * 0.99), (size_t)(s.iters - 1))];
    double sum = 0.0;
    for (float v : samples) sum += v;
    s.mean_us = sum / s.iters;
    double sq = 0.0;
    for (float v : samples) sq += ((double)v - s.mean_us) * ((double)v - s.mean_us);
    s.stddev_us = std::sqrt(sq / s.iters);
    return s;
}

Executor::Executor(ComputeGraph& graph, const ExecOptions& opt)
    : graph_(graph), opt_(opt) {}

Executor::~Executor() {
    if (cuda_graph_exec_) cudaGraphExecDestroy(cuda_graph_exec_);
    if (cuda_graph_) cudaGraphDestroy(cuda_graph_);
    if (stream_) cudaStreamDestroy(stream_);
    if (dev_buffer_) cudaFree(dev_buffer_);
    if (dev_input_) cudaFree(dev_input_);
    if (dev_output_) cudaFree(dev_output_);
}

void Executor::prepare() {
    // 1. 拓扑排序
    order_ = graph_.topo_order();
    // 2. 生命周期分析
    graph_.analyze_lifetimes(order_);
    // 3. 静态显存规划（reuse_memory 开关控制是否复用中间 tensor）
    planner_.plan(graph_, order_, /*reuse=*/opt_.reuse_memory);
    dev_buffer_ = planner_.allocate(graph_);

    // 4. 输入/输出 buffer（fixed，单独分配）
    int in_n = graph_.tensor(input_tid_).num_elements();
    int out_n = graph_.tensor(output_tid_).num_elements();
    TINYINFER_CUDA_CHECK(cudaMalloc(&dev_input_, in_n * sizeof(dtype)));
    TINYINFER_CUDA_CHECK(cudaMalloc(&dev_output_, out_n * sizeof(dtype)));
    graph_.tensor(input_tid_).data = dev_input_;
    graph_.tensor(output_tid_).data = dev_output_;

    // 5. 单 Stream：小模型场景下传输时间远小于计算时间，
    //    多 Stream 流水重叠收益趋近于零，反而增加复杂度。
    TINYINFER_CUDA_CHECK(cudaStreamCreate(&stream_));

    // 6. 若启用 CUDA Graph：先做一次完整预热推理再捕获。
    //    预热让 cuBLAS 等库完成内部 lazy 初始化（含 workspace 分配），
    //    避免捕获期间触发内部 cudaMalloc 导致捕获失败。
    if (opt_.use_cuda_graph) {
        run_once_on_stream();
        TINYINFER_CUDA_CHECK(cudaStreamSynchronize(stream_));
        capture_cuda_graph();
    }
}

void Executor::set_input(const dtype* h_input, int batch) {
    batch_ = batch;
    int in_n = graph_.tensor(input_tid_).num_elements();
    // 固定 Shape：batch 在模型加载期确定，运行期不变
    TINYINFER_CUDA_CHECK(cudaMemcpy(dev_input_, h_input, in_n * sizeof(dtype),
                                    cudaMemcpyHostToDevice));
}

void Executor::get_output(std::vector<dtype>& h_output) {
    int out_n = graph_.tensor(output_tid_).num_elements();
    h_output.resize(out_n);
    TINYINFER_CUDA_CHECK(cudaMemcpy(h_output.data(), dev_output_,
                                    out_n * sizeof(dtype),
                                    cudaMemcpyDeviceToHost));
}

void Executor::run_once_on_stream() {
    ExecContext ctx;
    ctx.stream = stream_;
    for (int nid : order_) {
        GraphNode& n = graph_.node(nid);
        std::vector<Tensor*> ins, outs;
        for (int t : n.input_tids) ins.push_back(&graph_.tensor(t));
        for (int t : n.output_tids) outs.push_back(&graph_.tensor(t));
        n.op->compute(ins, outs, ctx);
    }
}

void Executor::capture_cuda_graph() {
    // 仅捕获纯计算部分的 Kernel Launch；H2D/D2H 拷贝在 Graph 外部，
    // 通过固定显存地址（dev_input_ / dev_output_）与 Graph 交互。
    // 捕获模式选 ThreadLocal（计划 3.3）：
    //   Global 模式会阻塞同进程其它线程的任何 stream 操作（含 cuBLAS 内部
    //   workspace 操作），ThreadLocal 仅约束本线程的 stream_，不影响其它线程；
    //   本引擎为单 stream 单线程执行，两者行为等价，但 ThreadLocal 语义更窄、
    //   未来若引入多 stream / 多线程扩展不会被全局副作用反噬。
    TINYINFER_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    run_once_on_stream();
    TINYINFER_CUDA_CHECK(cudaStreamEndCapture(stream_, &cuda_graph_));
    TINYINFER_CUDA_CHECK(cudaGraphInstantiate(&cuda_graph_exec_, cuda_graph_, NULL, NULL, 0));
    graph_captured_ = true;
}

void Executor::run() {
    if (opt_.use_cuda_graph) {
        TINYINFER_CUDA_CHECK(cudaGraphLaunch(cuda_graph_exec_, stream_));
    } else {
        run_once_on_stream();
    }
    TINYINFER_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

BenchStats Executor::benchmark(int warmup, int iters) {
    // 预热（不在计时范围内）
    for (int i = 0; i < warmup; ++i) run();

    cudaEvent_t start, stop;
    TINYINFER_CUDA_CHECK(cudaEventCreate(&start));
    TINYINFER_CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<float> samples(iters);
    for (int i = 0; i < iters; ++i) {
        // cudaEvent 记录 GPU 端时间；H2D/D2H 在 set_input/get_output 中，不计入
        TINYINFER_CUDA_CHECK(cudaEventRecord(start, stream_));
        if (opt_.use_cuda_graph) {
            TINYINFER_CUDA_CHECK(cudaGraphLaunch(cuda_graph_exec_, stream_));
        } else {
            run_once_on_stream();
        }
        TINYINFER_CUDA_CHECK(cudaEventRecord(stop, stream_));
        TINYINFER_CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        TINYINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples[i] = ms * 1000.0f;  // -> 微秒
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return stats_from_samples(samples);
}

BenchStats Executor::benchmark_e2e(const std::vector<dtype>& h_input,
                                   int warmup, int iters, CopyStats* copy) {
    std::vector<dtype> h_output;
    // 预热（完整 H2D + 计算 + D2H 链路，不在计时范围内）
    for (int i = 0; i < warmup; ++i) {
        set_input(h_input.data(), batch_);
        run();
        get_output(h_output);
    }

    cudaEvent_t ev_start, ev_stop;
    TINYINFER_CUDA_CHECK(cudaEventCreate(&ev_start));
    TINYINFER_CUDA_CHECK(cudaEventCreate(&ev_stop));

    std::vector<float> samples(iters);
    double h2d_total = 0.0, d2h_total = 0.0;
    for (int i = 0; i < iters; ++i) {
        // L3：std::chrono 包住 H2D + 计算 + D2H + 同步（run 内含同步）
        auto t0 = std::chrono::high_resolution_clock::now();

        // H2D 单独计时（cudaMemcpy 走 legacy default stream，与 stream_ 有序，
        // 故 stop 事件必然排在拷贝完成之后）
        TINYINFER_CUDA_CHECK(cudaEventRecord(ev_start, stream_));
        set_input(h_input.data(), batch_);
        TINYINFER_CUDA_CHECK(cudaEventRecord(ev_stop, stream_));
        TINYINFER_CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        TINYINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        h2d_total += ms * 1000.0;

        run();

        TINYINFER_CUDA_CHECK(cudaEventRecord(ev_start, stream_));
        get_output(h_output);
        TINYINFER_CUDA_CHECK(cudaEventRecord(ev_stop, stream_));
        TINYINFER_CUDA_CHECK(cudaEventSynchronize(ev_stop));
        TINYINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        d2h_total += ms * 1000.0;

        auto t1 = std::chrono::high_resolution_clock::now();
        samples[i] = (float)std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);

    if (copy) {
        copy->h2d_us = h2d_total / iters;
        copy->d2h_us = d2h_total / iters;
    }
    return stats_from_samples(samples);
}

// L1 单算子 GEMM 微基准（计划 4.1：单算子 device time / GFLOPS / 带宽达成率）
// 对单个 GEMM kernel 独立计时，计算 GFLOPS 与有效带宽。
// 搬运字节 ≈ (M·K + K·N + M·N) × sizeof(dtype)（A 读 + W 读 + C 写）。
L1Stats benchmark_gemm_l1(int M, int K, int N, bool use_cublas,
                          double theoretical_bw_gbs,
                          int warmup, int iters) {
    // 分配 device 内存：A[M,K], W[N,K]（行主序，与引擎权重布局一致）, C[M,N]
    dtype *dA = nullptr, *dW = nullptr, *dC = nullptr;
    TINYINFER_CUDA_CHECK(cudaMalloc(&dA, (size_t)M * K * sizeof(dtype)));
    TINYINFER_CUDA_CHECK(cudaMalloc(&dW, (size_t)K * N * sizeof(dtype)));
    TINYINFER_CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * sizeof(dtype)));
    // 用任意值填充（性能微基准，数值无关；cudaMemset 设非零避免稀疏优化）
    TINYINFER_CUDA_CHECK(cudaMemset(dA, 0x01, (size_t)M * K * sizeof(dtype)));
    TINYINFER_CUDA_CHECK(cudaMemset(dW, 0x01, (size_t)K * N * sizeof(dtype)));

    cudaStream_t stream;
    TINYINFER_CUDA_CHECK(cudaStreamCreate(&stream));

    // cuBLAS 句柄（L1 微基准独立管理，不依赖 ops.cpp 的单例）
    cublasHandle_t h = nullptr;
    if (use_cublas) {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("L1: cublasCreate failed");
        cublasSetStream(h, stream);
    }

    // 预热
    const float alpha = 1.0f, beta = 0.0f;
    auto launch = [&]() {
        if (use_cublas) {
            // 与 CublasLinearOp::compute 相同的调用形式：
            // C^T = W @ X^T，按 (m=N, n=M, k=K) 调用
            cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                        dW, K, dA, K, &beta, dC, N);
        } else {
            kernels::launch_gemm(dA, dW, nullptr, dC, M, K, N,
                                 /*apply_relu=*/false, stream);
        }
    };
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    TINYINFER_CUDA_CHECK(cudaStreamSynchronize(stream));

    // 计时：cudaEvent 包单个 kernel
    cudaEvent_t start, stop;
    TINYINFER_CUDA_CHECK(cudaEventCreate(&start));
    TINYINFER_CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<float> samples(iters);
    for (int i = 0; i < iters; ++i) {
        TINYINFER_CUDA_CHECK(cudaEventRecord(start, stream));
        launch();
        TINYINFER_CUDA_CHECK(cudaEventRecord(stop, stream));
        TINYINFER_CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        TINYINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples[i] = ms * 1000.0f;  // -> 微秒
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    BenchStats s = stats_from_samples(samples);

    // 释放资源
    if (h) cublasDestroy(h);
    cudaStreamDestroy(stream);
    cudaFree(dA);
    cudaFree(dW);
    cudaFree(dC);

    // 计算 L1 指标
    L1Stats l1;
    l1.mean_us = s.mean_us;
    l1.stddev_us = s.stddev_us;
    l1.iters = iters;
    double flops = 2.0 * M * K * N;
    double bytes = (double)(M * K + K * N + M * N) * sizeof(dtype);
    double sec = s.mean_us * 1e-6;
    l1.gflops = flops / sec / 1e9;
    l1.eff_bandwidth_gbs = bytes / sec / 1e9;
    l1.bw_achieved_pct = (theoretical_bw_gbs > 0.0)
                             ? 100.0 * l1.eff_bandwidth_gbs / theoretical_bw_gbs
                             : 0.0;
    return l1;
}

}  // namespace tinyinfer
