// 计算图实现：tensor/节点管理、拓扑排序、生命周期分析
#include "tinyinfer/graph.h"
#include "tinyinfer/common.h"
#include <queue>
#include <algorithm>

namespace tinyinfer {

int ComputeGraph::add_tensor(const std::vector<int>& shape) {
    Tensor t;
    t.shape = shape;
    t.size = t.num_elements();
    tensors_.push_back(t);
    return (int)tensors_.size() - 1;
}

int ComputeGraph::add_node(std::unique_ptr<Op> op, const std::string& op_type,
                           const std::vector<int>& input_tids,
                           const std::vector<int>& output_tids) {
    GraphNode n;
    n.id = (int)nodes_.size();
    n.op_type = op_type;
    n.op = std::move(op);
    n.input_tids = input_tids;
    n.output_tids = output_tids;
    nodes_.push_back(std::move(n));
    return (int)nodes_.size() - 1;
}

std::vector<int> ComputeGraph::topo_order() const {
    // Kahn 算法（计划任务 4.2 邻接表优化）：
    // 旧实现对每个输出 tensor 再 O(N) 扫描全部节点找消费方，整体 O(N²·T)；
    // 现构建 tensor→consumers 邻接表一次，入度统计与松弛都走邻接表，复杂度 O(V+E)。
    const int nt = num_tensors();
    const int nn = (int)nodes_.size();

    // 邻接表：tensor tid -> 消费该 tensor 的节点 id 列表
    std::vector<std::vector<int>> consumers(nt);
    // producer[tid] = 产生该 tensor 的节点 id（-1 表示外部输入/常量）
    std::vector<int> producer(nt, -1);
    for (const auto& n : nodes_) {
        for (int t : n.output_tids) producer[t] = n.id;
        for (int t : n.input_tids) consumers[t].push_back(n.id);
    }

    // 入度 = 节点输入中来自其它节点产出的 tensor 数（外部输入不计入）
    std::vector<int> indeg(nn, 0);
    for (const auto& n : nodes_)
        for (int t : n.input_tids)
            if (producer[t] >= 0) indeg[n.id]++;

    std::queue<int> q;
    for (int i = 0; i < nn; ++i)
        if (indeg[i] == 0) q.push(i);

    std::vector<int> order;
    order.reserve(nn);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        order.push_back(u);
        // 松弛 u 的所有下游消费者：u 产出的每个 tensor 的消费方入度 -1
        for (int t : nodes_[u].output_tids) {
            for (int v : consumers[t]) {
                if (--indeg[v] == 0) q.push(v);
            }
        }
    }
    if ((int)order.size() != nn)
        throw std::runtime_error("ComputeGraph: cycle detected in DAG");
    return order;
}

void ComputeGraph::analyze_lifetimes(const std::vector<int>& order) {
    for (int i = 0; i < num_tensors(); ++i) {
        tensor(i).first_use = -1;
        tensor(i).last_use = -1;
    }
    for (int pos = 0; pos < (int)order.size(); ++pos) {
        int nid = order[pos];
        const auto& n = node(nid);
        auto touch = [&](int t) {
            if (tensor(t).first_use == -1) tensor(t).first_use = pos;
            tensor(t).last_use = pos;
        };
        for (int t : n.input_tids) touch(t);
        for (int t : n.output_tids) touch(t);
    }
}

}  // namespace tinyinfer
