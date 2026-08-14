// 模型加载实现
#include "tinyinfer/model.h"
#include "tinyinfer/json_min.h"
#include "tinyinfer/registry.h"
#include "tinyinfer/ops.h"
#include "tinyinfer/common.h"
#include <fstream>
#include <sstream>
#include <cstring>

namespace tinyinfer {

namespace json {
ValuePtr parse_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Model: cannot open JSON '" + path + "'");
    std::stringstream ss;
    ss << f.rdbuf();
    std::string content = ss.str();
    Parser p(content);
    return p.parse();
}
}  // namespace json

static std::vector<int> parse_int_array(const json::ValuePtr& v) {
    std::vector<int> out;
    for (auto& e : v->arr) out.push_back(e->as_int());
    return out;
}

static bool is_absolute_path(const std::string& path) {
    if (path.empty()) return false;
    if (path[0] == '/' || path[0] == '\\') return true;
    return path.size() >= 3 &&
           path[1] == ':' &&
           (path[2] == '/' || path[2] == '\\');
}

static std::string dirname_of(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? "." : path.substr(0, pos);
}

static std::string join_path(const std::string& base, const std::string& child) {
    if (base.empty() || base == ".") return child;
    char last = base.back();
    if (last == '/' || last == '\\') return base + child;
    return base + "/" + child;
}

static std::unique_ptr<DeviceBuffer> load_weight_bin(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Model: cannot open weight file '" + path + "'");
    auto buf = std::make_unique<DeviceBuffer>(n);
    std::vector<dtype> h(n);
    f.read(reinterpret_cast<char*>(h.data()), (std::streamsize)(n * sizeof(dtype)));
    if ((size_t)f.gcount() != n * sizeof(dtype))
        throw std::runtime_error("Model: weight file size mismatch '" + path + "'");
    TINYINFER_CUDA_CHECK(cudaMemcpy(buf->get(), h.data(), n * sizeof(dtype),
                                    cudaMemcpyHostToDevice));
    return buf;
}

Model load_model_json(const std::string& json_path) {
    auto root = json::parse_file(json_path);
    std::string model_dir = dirname_of(json_path);
    Model m;
    m.name = root->at("name")->as_string();
    m.input_shape = parse_int_array(root->at("input_shape"));

    for (auto& l : root->at("layers")->arr) {
        LayerCfg cfg;
        cfg.type = l->at("type")->as_string();
        for (auto& kv : l->obj) {
            if (kv.first == "type") continue;
            if (kv.second->type == json::Value::String)
                cfg.params[kv.first] = kv.second->as_string();
            else if (kv.second->type == json::Value::Number)
                cfg.params[kv.first] = std::to_string(kv.second->as_int());
            else if (kv.second->type == json::Value::Bool)
                cfg.params[kv.first] = kv.second->as_bool() ? "true" : "false";
            else if (kv.second->type == json::Value::Array) {
                // 字符串数组（如 Add 的 inputs）以逗号拼接进 params
                std::string joined;
                for (auto& e : kv.second->arr) {
                    if (!joined.empty()) joined += ",";
                    joined += e->as_string();
                }
                cfg.params[kv.first] = joined;
            }
        }
        m.layers.push_back(std::move(cfg));
    }

    if (root->has("weights")) {
        for (auto& kv : root->at("weights")->obj) {
            std::string weight_path = kv.second->as_string();
            if (!is_absolute_path(weight_path))
                weight_path = join_path(model_dir, weight_path);
            m.weight_files[kv.first] = weight_path;
        }
    }
    return m;
}

void load_weights_to_device(Model& model) {
    // 在 build_graph 中按 layer 尺寸直接加载，这里为空（保留接口）。
    (void)model;
}

void build_graph(Model& model, ComputeGraph& graph,
                 int& input_tid, int& output_tid, bool fuse_gemm_relu,
                 bool use_cublas) {
    // cuBLAS 基线为库函数手动编排，不做图优化融合
    if (use_cublas) fuse_gemm_relu = false;
    input_tid = graph.add_tensor(model.input_shape);
    graph.tensor(input_tid).fixed = true;

    auto alloc_by_layer = [&](size_t n, const std::string& key) -> const dtype* {
        auto it = model.weights.find(key);
        if (it != model.weights.end())
            return it->second->get();
        std::string filepath;
        auto wf_it = model.weight_files.find(key);
        if (wf_it != model.weight_files.end())
            filepath = wf_it->second;
        else
            filepath = key;
        auto buf = load_weight_bin(filepath, n);
        const dtype* ptr = buf->get();
        model.weights[key] = std::move(buf);
        return ptr;
    };

    int prev_tid = input_tid;
    // 命名 tensor 表：层可通过 "name" 暴露输出，后续层用 "input"/"inputs" 引用，
    // 从而支持残差分支等非线性 DAG（mlp_residual）。
    std::unordered_map<std::string, int> named;

    auto register_name = [&](const LayerCfg& layer, int tid) {
        auto nm = layer.params.find("name");
        if (nm != layer.params.end()) named[nm->second] = tid;
    };
    // 解析本层输入：默认接上一层输出；可用 "input" 指定命名 tensor
    auto resolve_input = [&](const LayerCfg& layer, size_t idx) -> int {
        auto it = layer.params.find("input");
        if (it == layer.params.end()) return prev_tid;
        auto nt = named.find(it->second);
        if (nt == named.end())
            throw std::runtime_error("Model: layer " + std::to_string(idx) +
                                     " references unknown tensor '" + it->second + "'");
        return nt->second;
    };

    for (size_t layer_idx = 0; layer_idx < model.layers.size(); ++layer_idx) {
        const auto& layer = model.layers[layer_idx];
        const std::string& type = layer.type;
        if (type == "Linear") {
            int in_tid = resolve_input(layer, layer_idx);
            int in_f = std::stoi(layer.params.at("in_features"));
            int out_f = std::stoi(layer.params.at("out_features"));
            // 维度一致性校验（友好报错）
            const auto& in_shape = graph.tensor(in_tid).shape;
            if (in_shape.size() != 2 || in_shape[1] != in_f)
                throw std::runtime_error(
                    "Model: Linear layer " + std::to_string(layer_idx) +
                    " expects in_features=" + std::to_string(in_f) +
                    " but input tensor shape mismatches");
            std::string wkey = "layer" + std::to_string(layer_idx) + "_weight";
            std::string bkey = "layer" + std::to_string(layer_idx) + "_bias";
            if (!model.weight_files.count(wkey))
                throw std::runtime_error("Model: missing weight entry '" + wkey + "'");
            const dtype* W = alloc_by_layer((size_t)in_f * out_f, wkey);
            const dtype* B = model.weight_files.count(bkey)
                ? alloc_by_layer((size_t)out_f, bkey)
                : nullptr;

            int out_tid = graph.add_tensor({model.input_shape[0], out_f});
            // 融合条件：下一层是无输入重定向的 ReLU（即确实接在本层之后）
            bool next_is_plain_relu =
                (layer_idx + 1 < model.layers.size()) &&
                model.layers[layer_idx + 1].type == "ReLU" &&
                !model.layers[layer_idx + 1].params.count("input");
            bool can_fuse = fuse_gemm_relu && next_is_plain_relu;

            std::unordered_map<std::string, std::string> cfg = {
                {"in_features", std::to_string(in_f)},
                {"out_features", std::to_string(out_f)},
                {"weight", wkey},
            };
            if (B) cfg["bias"] = bkey;
            std::unordered_map<std::string, const dtype*> wmap;
            wmap[wkey] = W;
            if (B) wmap[bkey] = B;

            if (can_fuse) {
                auto op = OpRegistry::instance().create("FusedLinearReLU", cfg, wmap);
                graph.add_node(std::move(op), "FusedLinearReLU", {in_tid}, {out_tid});
                prev_tid = out_tid;
                register_name(layer, out_tid);
                register_name(model.layers[layer_idx + 1], out_tid);  // 被融合的 ReLU
                ++layer_idx;
                continue;
            }
            const char* linear_type = use_cublas ? "CublasLinear" : "Linear";
            auto op = OpRegistry::instance().create(linear_type, cfg, wmap);
            graph.add_node(std::move(op), linear_type, {in_tid}, {out_tid});
            prev_tid = out_tid;
        } else if (type == "ReLU") {
            int in_tid = resolve_input(layer, layer_idx);
            int out_tid = graph.add_tensor(graph.tensor(in_tid).shape);
            std::unordered_map<std::string, const dtype*> empty_wmap;
            auto op = OpRegistry::instance().create("ReLU", {}, empty_wmap);
            graph.add_node(std::move(op), "ReLU", {in_tid}, {out_tid});
            prev_tid = out_tid;
        } else if (type == "Add") {
            // 残差分支汇合：inputs 为两个命名 tensor（逗号分隔），形状须一致
            std::string inputs = layer.params.at("inputs");
            size_t comma = inputs.find(',');
            if (comma == std::string::npos)
                throw std::runtime_error("Model: Add layer needs two inputs");
            std::string n0 = inputs.substr(0, comma);
            std::string n1 = inputs.substr(comma + 1);
            if (!named.count(n0) || !named.count(n1))
                throw std::runtime_error("Model: Add layer references unknown tensor");
            int t0 = named[n0], t1 = named[n1];
            if (graph.tensor(t0).shape != graph.tensor(t1).shape)
                throw std::runtime_error("Model: Add layer input shape mismatch");
            int out_tid = graph.add_tensor(graph.tensor(t0).shape);
            std::unordered_map<std::string, const dtype*> empty_wmap;
            auto op = OpRegistry::instance().create("Add", {}, empty_wmap);
            graph.add_node(std::move(op), "Add", {t0, t1}, {out_tid});
            prev_tid = out_tid;
        } else if (type == "Softmax") {
            int in_tid = resolve_input(layer, layer_idx);
            int out_tid = graph.add_tensor(graph.tensor(in_tid).shape);
            std::unordered_map<std::string, std::string> cfg;
            if (layer.params.count("dim")) cfg["dim"] = layer.params.at("dim");
            std::unordered_map<std::string, const dtype*> empty_wmap;
            auto op = OpRegistry::instance().create("Softmax", cfg, empty_wmap);
            graph.add_node(std::move(op), "Softmax", {in_tid}, {out_tid});
            prev_tid = out_tid;
        } else {
            throw std::runtime_error("Model: unsupported layer type '" + type + "'");
        }
        register_name(layer, prev_tid);
    }
    output_tid = prev_tid;
    graph.tensor(output_tid).fixed = true;
}

void free_model_weights(Model& model) {
    // RAII 后权重显存由 DeviceBuffer 析构自动释放；此函数仅清空 map 触发析构，
    // 保留为兼容接口（既有调用方可继续调用，亦可省略——Model 析构会自动回收）。
    model.weights.clear();
}

} // namespace tinyinfer
