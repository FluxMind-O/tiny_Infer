#pragma once
// TinyInfer 公共类型与基础设施
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>
#include <cuda_runtime.h>

namespace tinyinfer {

// 统一浮点精度（FP32，与 PDF 中 Benchmark 一致）
using dtype = float;

// CUDA 调用错误检查
#define TINYINFER_CUDA_CHECK(call)                                              \
    do {                                                                       \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            throw std::runtime_error(                                         \
                std::string("[CUDA ERROR] ") + cudaGetErrorString(_e) +       \
                " at " + __FILE__ + ":" + std::to_string(__LINE__));          \
        }                                                                      \
    } while (0)

// 日志宏（阶段四：统一日志系统）
#define TINYINFER_LOG(fmt, ...) \
    fprintf(stdout, "[TinyInfer] " fmt "\n", ##__VA_ARGS__)
#define TINYINFER_WARN(fmt, ...) \
    fprintf(stderr, "[TinyInfer][WARN] " fmt "\n", ##__VA_ARGS__)

// 简单计时（微秒）
double get_wall_time_us();

// 在 host 上打印向量（调试用）
void print_tensor(const dtype* h_data, int n, const std::string& name,
                  int max_print = 8);

// RAII 包装：管理一块 device 显存的生命周期（cudaMalloc / cudaFree）。
// 计划 5.1 声称采用 RAII 习惯管理资源；权重与显存生命周期应收进此类，
// 替代 free_model_weights 等手动调用（架构债回收）。
// 语义：独占所有权，可移动不可拷贝；get() 对外暴露裸指针供算子使用。
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { allocate(count); }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), count_(o.count_) {
        o.ptr_ = nullptr; o.count_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = o.ptr_; count_ = o.count_;
            o.ptr_ = nullptr; o.count_ = 0;
        }
        return *this;
    }

    void allocate(size_t count) {
        release();
        if (count == 0) return;
        TINYINFER_CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(dtype)));
        count_ = count;
    }
    void release() noexcept {
        if (ptr_) { cudaFree(ptr_); ptr_ = nullptr; }
        count_ = 0;
    }
    dtype* get() { return ptr_; }
    const dtype* get() const { return ptr_; }
    size_t size() const { return count_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    dtype* ptr_ = nullptr;
    size_t count_ = 0;
};

}  // namespace tinyinfer
