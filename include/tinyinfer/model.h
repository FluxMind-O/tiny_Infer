#pragma once
// 模型加载：解析 JSON 模型描述 + 加载权重二进制文件
#include "common.h"
#include "graph.h"
#include <string>
#include <unordered_map>

namespace tinyinfer {

// 一层（layer）的 JSON 配置
struct LayerCfg {
    std::string type;                 // Linear / ReLU / Softmax ...
    std::unordered_map<std::string, std::string> params;
};

// 加载后的模型：计算图描述 + 权重（RAII 管理的 device 显存）
// 计划 5.1 RAII 习惯：权重生命周期由 Model 析构自动回收，无需手动 free_model_weights。
struct Model {
    std::string name;
    std::vector<int> input_shape;
    std::vector<LayerCfg> layers;
    // 权重名 -> RAII device buffer（在 build_graph 时 allocate + 拷贝）。
    // 对外通过 weights().at(key)->get() 取裸 const dtype* 供算子使用。
    std::unordered_map<std::string, std::unique_ptr<DeviceBuffer>> weights;
    std::unordered_map<std::string, std::string> weight_files;  // 权重名 -> 权重文件路径

    // 禁拷贝（持有 device 资源）、允许移动
    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) = default;
    Model& operator=(Model&&) = default;
    // 析构时自动释放所有权重 device 显存（RAII）
};

// 解析 JSON 文件，构建 Model 描述（不分配 device 显存）
Model load_model_json(const std::string& json_path);

// 将 Model 中的权重文件加载到 device 显存
void load_weights_to_device(Model& model);

// 根据 Model 构建计算图（含算子实例、边、融合优化）
// 返回 graph 与输入/输出 tensor id 信息
// fuse_gemm_relu：自动识别 Linear+ReLU 模式替换为融合算子
// use_cublas：Linear 使用 cuBLAS 基线实现（外部参照，此时融合自动关闭）
// 权重 device 显存由 Model 的 RAII 成员管理，Model 析构时自动释放；
// free_model_weights() 保留为兼容空操作（不再需要手动调用）。
void build_graph(Model& model, ComputeGraph& graph,
                 int& input_tid, int& output_tid,
                 bool fuse_gemm_relu = true,
                 bool use_cublas = false);

// 释放权重 device 显存（兼容接口，RAII 后已无必要；仅清空 Model 内部持有，
// 真正释放由 DeviceBuffer 析构完成）。保留以避免破坏既有调用方。
void free_model_weights(Model& model);

}  // namespace tinyinfer
