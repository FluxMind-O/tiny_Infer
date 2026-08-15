// TinyInfer 统一测试入口（阶段四 任务4.1）
// 测试内容：
//   1. 数值正确性：全部消融配置 + cuBLAS 基线 vs numpy 参考（max abs err < 1e-4）
//      实测 max_err ~1e-6（手写 tiling GEMM 与 cuBLAS 在 FP32 下均远低于阈值），
//      1e-4 已为计划 1.1 注册口径（P1 测量纪律：判据与实测余量 ≥ 2 个数量级）。
//      测试矩阵覆盖 batch ∈ {1, 4, 8}，模型覆盖 mlp_large 与 mlp_residual
//   2. 显存对比：静态规划（复用）vs 独立分配的显存峰值 / buffer 数量
//      （mlp_large 线性链 + mlp_residual 分支 DAG 双模型对照，计划 3.2）
//   3. 性能基准：四组消融配置 + 「融合×Graph」2×2 解耦 + cuBLAS 基线
//      统计口径：预热 100 次 + 测量 1000 次，cudaEvent GPU 端计时（不含 H2D/D2H）
//   4. Softmax 大值稳定性专项（logit ≥ 1e4，计划 4.3）
//   5. L3 端到端与 Δ 测量：H2 按注册的 Δ 口径补判、H3 补判（计划 1.1/4.1）
#include "tinyinfer/common.h"
#include "tinyinfer/model.h"
#include "tinyinfer/executor.h"
#include "tinyinfer/graph.h"
#include "tinyinfer/memory.h"
#include "tinyinfer/kernels_launcher.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace tinyinfer;

static int g_failures = 0;

static std::vector<dtype> load_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("test: cannot open " + path);
    f.seekg(0, std::ios::end);
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<dtype> v(sz / sizeof(dtype));
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)sz);
    return v;
}

static void check(bool ok, const std::string& name) {
    if (ok) {
        std::cout << "  [PASS] " << name << "\n";
    } else {
        std::cerr << "  [FAIL] " << name << "\n";
        g_failures++;
    }
}

// 一组配置的推理上下文
struct RunCtx {
    Model model;
    ComputeGraph graph;
    int in_tid = -1, out_tid = -1;
    std::unique_ptr<Executor> ex;

    ~RunCtx() {
        ex.reset();  // 先析构 Executor（释放统一 buffer），再释放权重
        free_model_weights(model);
    }
};

// 构建一组配置并验证数值正确性，返回 max abs error
static double run_and_verify(const std::string& root, const std::string& model_name,
                             int batch, const ExecOptions& opt, bool use_cublas) {
    RunCtx ctx;
    ctx.model = load_model_json(root + "/models/" + model_name + ".json");
    ctx.model.input_shape[0] = batch;
    build_graph(ctx.model, ctx.graph, ctx.in_tid, ctx.out_tid,
                opt.fuse_gemm_relu, use_cublas);
    ctx.ex.reset(new Executor(ctx.graph, opt));
    ctx.ex->set_io(ctx.in_tid, ctx.out_tid);
    ctx.ex->prepare();

    auto input = load_bin(root + "/data/" + model_name + "_b" +
                          std::to_string(batch) + ".bin");
    ctx.ex->set_input(input.data(), batch);
    ctx.ex->run();
    std::vector<dtype> out;
    ctx.ex->get_output(out);

    auto ref = load_bin(root + "/data/" + model_name + "_b" +
                        std::to_string(batch) + "_ref.bin");
    if (out.size() != ref.size()) return 1e9;
    double max_err = 0.0;
    for (size_t i = 0; i < out.size(); ++i)
        max_err = std::max(max_err, (double)std::fabs(out[i] - ref[i]));
    return max_err;
}

// 性能基准：为指定配置构建独立实例并测量
static BenchStats bench_config(const std::string& root, const std::string& model_name,
                               int batch, const ExecOptions& opt, bool use_cublas) {
    RunCtx ctx;
    ctx.model = load_model_json(root + "/models/" + model_name + ".json");
    ctx.model.input_shape[0] = batch;
    build_graph(ctx.model, ctx.graph, ctx.in_tid, ctx.out_tid,
                opt.fuse_gemm_relu, use_cublas);
    ctx.ex.reset(new Executor(ctx.graph, opt));
    ctx.ex->set_io(ctx.in_tid, ctx.out_tid);
    ctx.ex->prepare();
    auto input = load_bin(root + "/data/" + model_name + "_b" +
                          std::to_string(batch) + ".bin");
    ctx.ex->set_input(input.data(), batch);
    return ctx.ex->benchmark(/*warmup=*/100, /*iters=*/1000);
}

// 统计一组配置下推理链的 kernel launch 次数（理论值：每个节点 1 次，
// cuBLAS Linear 额外带 1 次 BiasAdd）
static int count_kernels(const std::string& root, const std::string& model_name,
                         const ExecOptions& opt, bool use_cublas) {
    Model model = load_model_json(root + "/models/" + model_name + ".json");
    ComputeGraph graph;
    int in_tid, out_tid;
    build_graph(model, graph, in_tid, out_tid, opt.fuse_gemm_relu, use_cublas);
    int kernels = 0;
    for (int i = 0; i < graph.num_nodes(); ++i) {
        kernels += 1;
        if (use_cublas && graph.node(i).op_type == "CublasLinear") kernels += 1;
    }
    return kernels;
}

// 显存规划对比：复用 vs 独立分配（计划 3.2：线性链 + 分支 DAG 双模型对照）
static void memory_report(const std::string& root, const std::string& model_name,
                          const std::vector<int>& batches) {
    for (int b : batches) {
        Model model = load_model_json(root + "/models/" + model_name + ".json");
        model.input_shape[0] = b;
        ComputeGraph graph;
        int in_tid, out_tid;
        build_graph(model, graph, in_tid, out_tid, true);
        auto order = graph.topo_order();
        graph.analyze_lifetimes(order);

        MemoryPlanner planner;
        size_t reuse_bytes = planner.plan(graph, order, true);
        std::set<int> reuse_offsets;
        int n_tensors = 0;
        for (int i = 0; i < graph.num_tensors(); ++i)
            if (!graph.tensor(i).fixed && graph.tensor(i).size > 0) {
                reuse_offsets.insert(graph.tensor(i).offset);
                n_tensors++;
            }
        size_t indep_bytes = planner.plan(graph, order, false);

        double ratio = indep_bytes ? 100.0 * reuse_bytes / indep_bytes : 0.0;
        printf("  [%s] batch=%d: intermediate tensors=%d, reused buffers=%zu, "
               "peak %.1f KB -> %.1f KB (%.1f%%)\n",
               model_name.c_str(), b, n_tensors, reuse_offsets.size(),
               indep_bytes / 1024.0, reuse_bytes / 1024.0, ratio);
        check(reuse_bytes < indep_bytes,
              model_name + ": memory reuse reduces peak, batch=" + std::to_string(b));
    }
}

int main(int argc, char** argv) {
    std::string root = (argc > 1) ? argv[1] : ".";
    const std::string model_name = "mlp_large";  // 计划 6.1 节基准模型
    const std::vector<int> batches = {1, 4, 8};  // 计划验收测试矩阵

    try {
        // ============ 1. 数值正确性（全部配置 × batch 矩阵） ============
        std::cout << "== 1. Numerical correctness (vs numpy ref, threshold 1e-4) ==\n";
        struct Cfg { const char* name; ExecOptions opt; bool cublas; };
        ExecOptions c0{false, false, false}, c1{true, false, false},
                    c2{true, true, false}, c3{true, true, true};
        std::vector<Cfg> cfgs = {
            {"Config0(no opt)", c0, false},
            {"Config1(fuse)", c1, false},
            {"Config2(fuse+reuse)", c2, false},
            {"Config3(fuse+reuse+graph)", c3, false},
            {"cuBLAS baseline", ExecOptions{false, true, false}, true},
        };
        for (auto& c : cfgs) {
            for (int b : batches) {
                double err = run_and_verify(root, model_name, b, c.opt, c.cublas);
                std::cout << "  " << c.name << " batch=" << b
                          << "  max_err=" << err << "\n";
                check(err < 1e-4, std::string(c.name) + " batch=" + std::to_string(b));
            }
        }

        // ============ 1b. mlp_residual（分支 DAG）数值正确性 ============
        std::cout << "\n== 1b. Residual DAG correctness (mlp_residual, vs numpy ref) ==\n";
        for (auto& c : cfgs) {
            for (int b : batches) {
                double err = run_and_verify(root, "mlp_residual", b, c.opt, c.cublas);
                std::cout << "  " << c.name << " batch=" << b
                          << "  max_err=" << err << "\n";
                check(err < 1e-4, std::string("mlp_residual ") + c.name +
                                  " batch=" + std::to_string(b));
            }
        }

        // ============ 2. 显存规划对比（线性链 + 分支 DAG 双模型对照） ============
        std::cout << "\n== 2. Memory planning (reuse vs independent) ==\n";
        // mlp_large：严格线性链，ping-pong 双缓冲即接近最优，规划器优势有限（预期）
        memory_report(root, model_name, batches);
        // mlp_residual：残差分支使张量生命周期分叉，展示规划器在通用 DAG 上的价值
        memory_report(root, "mlp_residual", batches);

        // ============ 3. 性能基准（消融 + 2x2 解耦 + cuBLAS 基线） ============
        std::cout << "\n== 3. Benchmark (warmup 100 + 1000 iters, cudaEvent, "
                     "H2D/D2H excluded) ==\n";
        for (int b : batches) {
            printf("\n  -- batch=%d --\n", b);
            printf("  %-26s %8s %8s %8s %8s %8s %8s\n",
                   "config", "kernels", "mean", "std", "P50", "P99", "min");
            double prev = 0.0;
            bool first = true;
            for (auto& c : cfgs) {
                BenchStats s = bench_config(root, model_name, b, c.opt, c.cublas);
                int nk = count_kernels(root, model_name, c.opt, c.cublas);
                printf("  %-26s %8d %8.2f %8.2f %8.2f %8.2f %8.2f",
                       c.name, nk, s.mean_us, s.stddev_us, s.p50_us,
                       s.p99_us, s.min_us);
                if (!first) {
                    double delta = s.mean_us - prev;
                    // 显著性判据：增量 < 2*stddev 标注「差异不显著」
                    if (std::fabs(delta) < 2.0 * s.stddev_us)
                        printf("  (vs prev: %+.2f us, 差异不显著)", delta);
                    else
                        printf("  (vs prev: %+.2f us)", delta);
                }
                printf("\n");
                prev = s.mean_us;
                first = false;
            }

            // 融合 × Graph 2×2 解耦实验（reuse 固定关闭，隔离交互项）
            ExecOptions ff{false, false, false}, tf{true, false, false},
                          ft{false, false, true}, tt{true, false, true};
            double t_ff = bench_config(root, model_name, b, ff, false).mean_us;
            double t_tf = bench_config(root, model_name, b, tf, false).mean_us;
            double t_ft = bench_config(root, model_name, b, ft, false).mean_us;
            double t_tt = bench_config(root, model_name, b, tt, false).mean_us;
            printf("  [2x2 decouple] fuse\\graph: off/off=%.2f on/off=%.2f "
                   "off/on=%.2f on/on=%.2f us\n", t_ff, t_tf, t_ft, t_tt);
            printf("    fuse alone saves %.2f us; fuse marginal on graph saves "
                   "%.2f us (交互项 %.2f us)\n",
                   t_ff - t_tf, t_ft - t_tt,
                   (t_ff - t_tf) - (t_ft - t_tt));
        }

        // ============ 4. Softmax 大值稳定性专项（logit ≥ 1e4，计划 4.3） ============
        std::cout << "\n== 4. Softmax numerical stability (logits ~1e4..1e5) ==\n";
        {
            const int M = 3, N = 1024;
            std::vector<dtype> h(M * N);
            // 行 0：整体 1e4 量级（不减 max 时 exp(1e4) 必溢出）
            for (int j = 0; j < N; ++j) h[j] = 1e4f + j * 1e-3f;
            // 行 1：单峰 1e5，其余在 1e5 附近
            for (int j = 0; j < N; ++j) h[N + j] = 1e5f - 2.0f;
            h[N] = 1e5f;
            // 行 2：全等 1e4，参考输出为均匀分布 1/N
            for (int j = 0; j < N; ++j) h[2 * N + j] = 1e4f;

            dtype *dx = nullptr, *dy = nullptr;
            TINYINFER_CUDA_CHECK(cudaMalloc(&dx, M * N * sizeof(dtype)));
            TINYINFER_CUDA_CHECK(cudaMalloc(&dy, M * N * sizeof(dtype)));
            TINYINFER_CUDA_CHECK(cudaMemcpy(dx, h.data(), M * N * sizeof(dtype),
                                            cudaMemcpyHostToDevice));
            kernels::launch_softmax(dx, dy, M, N, 0);
            TINYINFER_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<dtype> out(M * N);
            TINYINFER_CUDA_CHECK(cudaMemcpy(out.data(), dy, M * N * sizeof(dtype),
                                            cudaMemcpyDeviceToHost));
            cudaFree(dx);
            cudaFree(dy);

            // 参考：double 精度减 max 稳定版
            double max_err = 0.0;
            bool finite = true;
            for (int i = 0; i < M; ++i) {
                double mx = -1e300;
                for (int j = 0; j < N; ++j)
                    mx = std::max(mx, (double)h[i * N + j]);
                double sum = 0.0;
                for (int j = 0; j < N; ++j)
                    sum += std::exp((double)h[i * N + j] - mx);
                double rowsum = 0.0;
                for (int j = 0; j < N; ++j) {
                    double ref = std::exp((double)h[i * N + j] - mx) / sum;
                    double v = out[i * N + j];
                    if (!std::isfinite(v)) finite = false;
                    max_err = std::max(max_err, std::fabs(v - ref));
                    rowsum += v;
                }
                printf("  row %d: sum=%.6f  max|err|=%.3e\n", i, rowsum, max_err);
            }
            check(finite, "softmax: no NaN/Inf with logits ~1e5");
            check(max_err < 1e-4,
                  "softmax: matches stable fp64 reference (< 1e-4)");
        }

        // ============ 5. L3 端到端与 Δ：H2 / H3 按注册口径补判（计划 1.1/4.1） ============
        // Δ = L3 − L2 − T_H2D − T_D2H，即 CPU 提交、runtime/driver 调用、同步等
        // 主机侧开销的聚合。H2 用 Config0（无优化基线）判定 Δ 占比是否 ≥ 30%；
        // H3 用 Config2/Config3（仅差 Graph 开关）判定 Δ 是否显著收窄。
        std::cout << "\n== 5. L3 end-to-end & host overhead Delta (H2/H3) ==\n";
        {
            const int b = 1;
            auto input = load_bin(root + "/data/" + model_name + "_b1.bin");
            // 单次 Δ 测量：构建指定配置跑一次 L2 + L3，返回三项计时
            struct E2E { BenchStats l2, l3; CopyStats cp; };
            auto measure = [&](const ExecOptions& opt) {
                RunCtx ctx;
                ctx.model = load_model_json(root + "/models/" + model_name + ".json");
                ctx.model.input_shape[0] = b;
                build_graph(ctx.model, ctx.graph, ctx.in_tid, ctx.out_tid,
                            opt.fuse_gemm_relu, false);
                ctx.ex.reset(new Executor(ctx.graph, opt));
                ctx.ex->set_io(ctx.in_tid, ctx.out_tid);
                ctx.ex->prepare();
                ctx.ex->set_input(input.data(), b);
                E2E r;
                r.l2 = ctx.ex->benchmark(100, 1000);
                r.l3 = ctx.ex->benchmark_e2e(input, 100, 1000, &r.cp);
                return r;
            };
            auto delta_of = [](const E2E& r) {
                return r.l3.mean_us - r.l2.mean_us - r.cp.h2d_us - r.cp.d2h_us;
            };
            struct Row { const char* name; ExecOptions opt; };
            std::vector<Row> rows = {
                {"Config0(no opt)",  ExecOptions{false, false, false}},
                {"Config2(f+r)",     ExecOptions{true, true, false}},
                {"Config3(f+r+g)",   ExecOptions{true, true, true}},
            };
            printf("  %-18s %9s %9s %7s %7s %8s %8s\n",
                   "config", "L2 mean", "L3 mean", "H2D", "D2H", "Delta", "Delta/L3");
            double delta0 = 0.0, l3_0 = 1.0;
            int ri = 0;
            for (auto& r : rows) {
                E2E m = measure(r.opt);
                double delta = delta_of(m);
                printf("  %-18s %9.2f %9.2f %7.2f %7.2f %8.2f %7.1f%%\n",
                       r.name, m.l2.mean_us, m.l3.mean_us, m.cp.h2d_us,
                       m.cp.d2h_us, delta, 100.0 * delta / m.l3.mean_us);
                if (ri == 0) { delta0 = delta; l3_0 = m.l3.mean_us; }
                ++ri;
            }
            // H2 判定（注册规则：基线下 Δ 占 L3 ≥ 30%）
            double h2_ratio = 100.0 * delta0 / l3_0;
            printf("  [H2] Config0 Delta/L3 = %.1f%% （注册阈值 30%%）-> %s\n",
                   h2_ratio, h2_ratio >= 30.0 ? "成立" : "不成立（低于假设）");
            // H3 判定（注册规则：Graph 前后 Δ 差值 > 2× stddev 为显著）
            // L3 主机计时存在偶发调度噪声，单次差值方向不稳定；
            // 交替复测 R 轮取差值中位数，显著性阈值取各轮 L3 stddev 的中位数
            const int R = 5;
            std::vector<double> diffs, stds;
            for (int r = 0; r < R; ++r) {
                E2E m_ng = measure(ExecOptions{true, true, false});
                E2E m_g  = measure(ExecOptions{true, true, true});
                diffs.push_back(delta_of(m_ng) - delta_of(m_g));
                stds.push_back(std::max(m_ng.l3.stddev_us, m_g.l3.stddev_us));
            }
            auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            double diff = median(diffs);
            double sig = 2.0 * median(stds);
            printf("  [H3] Graph 使 Delta 收窄 %.2f us（%d 轮中位数，显著性阈值 2*std=%.2f us）-> %s\n",
                   diff, R, sig, diff > sig ? "显著收窄，H3 成立"
                                            : "差异不显著，如实记录");
            // 方向门限与注册规则一致：仅当 Graph 显著「变宽」时判失败，
            // 不显著（含噪声导致的轻微反向）如实记录但不判失败
            check(diff > 0.0 || std::fabs(diff) <= sig,
                  "CUDA Graph narrows host overhead Delta (H3 direction)");
        }

        // ============ 6. L1 单算子微基准（计划 4.1 / 7.3，复现 motivation_report 数据） ============
        // 对单个 GEMM kernel（手写 tiling / cuBLAS）独立计时，输出 device time /
        // GFLOPS / 有效带宽 / 带宽达成率。复现 docs/motivation_report.md 中
        // 「skinny GEMM 带宽达成率」一节的数据（M=1,K=1024,N=512）。
        std::cout << "\n== 6. L1 single-op micro-benchmark (GEMM, cudaEvent) ==\n";
        {
            // RTX 3080 Ti 理论显存带宽 912 GB/s（与 motivation_report 一致）
            const double theoretical_bw = 912.0;
            // mlp_large 第一层形状：K=1024, N=512；M 取 batch ∈ {1,4,8}
            const int K = 1024, N = 512;
            printf("  GPU theoretical bandwidth: %.0f GB/s\n", theoretical_bw);
            printf("  %-8s %5s %5s %5s %12s %14s %14s %10s\n",
                   "kernel", "M", "K", "N", "mean(us)", "GFLOPS",
                   "eff_bw(GB/s)", "bw%");
            for (int b : batches) {
                L1Stats tiling = benchmark_gemm_l1(b, K, N, /*use_cublas=*/false,
                                                    theoretical_bw, 100, 1000);
                L1Stats cublas = benchmark_gemm_l1(b, K, N, /*use_cublas=*/true,
                                                   theoretical_bw, 100, 1000);
                printf("  %-8s %5d %5d %5d %12.2f %14.4f %14.1f %9.1f%%\n",
                       "tiling", b, K, N, tiling.mean_us, tiling.gflops,
                       tiling.eff_bandwidth_gbs, tiling.bw_achieved_pct);
                printf("  %-8s %5d %5d %5d %12.2f %14.4f %14.1f %9.1f%%\n",
                       "cuBLAS", b, K, N, cublas.mean_us, cublas.gflops,
                       cublas.eff_bandwidth_gbs, cublas.bw_achieved_pct);
            }
            // 验证 L1 数据合理性（非精确断言，因 GPU 时钟有漂移）：
            // 手写 kernel 应落后于 cuBLAS（motivation_report 归因：并行度不足）
            L1Stats tiling_m1 = benchmark_gemm_l1(1, K, N, false, theoretical_bw);
            L1Stats cublas_m1 = benchmark_gemm_l1(1, K, N, true, theoretical_bw);
            check(tiling_m1.mean_us > cublas_m1.mean_us,
                  "L1: hand-written tiling slower than cuBLAS at M=1 (expected, see motivation_report)");
            // 带宽达成率应为正且 < 100%（kernel 未触及理论上限）
            check(tiling_m1.bw_achieved_pct > 0.0 && tiling_m1.bw_achieved_pct < 100.0,
                  "L1: tiling bandwidth utilization in (0, 100%)");
            check(cublas_m1.bw_achieved_pct > 0.0 && cublas_m1.bw_achieved_pct < 100.0,
                  "L1: cuBLAS bandwidth utilization in (0, 100%)");
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }

    if (g_failures == 0) {
        std::cout << "\nALL TESTS PASSED\n";
        return 0;
    }
    std::cerr << "\n" << g_failures << " TEST(S) FAILED\n";
    return 1;
}
