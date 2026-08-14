#!/usr/bin/env python3
"""生成 TinyInfer 测试模型的权重、输入与 numpy 参考输出。

用法:
    python3 tools/gen_weights.py            # 生成全部模型与数据
    python3 tools/gen_weights.py mlp3       # 只生成指定模型

产物（以 mlp3 为例）:
    models/mlp3.json                     模型结构描述
    models/weights/mlp3/layer*_*.bin     权重/偏置
    data/mlp3_b{B}.bin / *_ref.bin       batch ∈ {1,4,8} 的输入与参考输出
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 测试模型定义：与计划文档 6.1 节一致
# mlp_large：输入 [B, 1024]，4 层 Linear + 3 层 ReLU + 1 层 Softmax，8 个中间张量
MODELS = {
    "mlp3": [
        ("Linear", 128, 64),
        ("ReLU", None, None),
        ("Linear", 64, 32),
        ("ReLU", None, None),
        ("Linear", 32, 10),
        ("Softmax", None, None),
    ],
    "mlp_large": [
        ("Linear", 1024, 512),
        ("ReLU", None, None),
        ("Linear", 512, 256),
        ("ReLU", None, None),
        ("Linear", 256, 128),
        ("ReLU", None, None),
        ("Linear", 128, 10),
        ("Softmax", None, None),
    ],
}

BATCHES = [1, 4, 8]


def save_bin(path, arr):
    with open(path, "wb") as f:
        f.write(arr.astype(np.float32).tobytes())


def gen_model(name, layers):
    rng = np.random.default_rng(42)
    weight_dir = os.path.join(ROOT, "models", "weights", name)
    data_dir = os.path.join(ROOT, "data")
    os.makedirs(weight_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # 1. 生成权重 + 写 JSON 模型描述
    weights = {}
    weight_files = {}
    json_layers = []
    for layer_idx, (typ, inf, outf) in enumerate(layers):
        if typ == "Linear":
            W = rng.standard_normal((outf, inf)).astype(np.float32) * 0.1
            b = rng.standard_normal(outf).astype(np.float32) * 0.1
            wkey, bkey = f"layer{layer_idx}_weight", f"layer{layer_idx}_bias"
            save_bin(os.path.join(weight_dir, f"{wkey}.bin"), W)
            save_bin(os.path.join(weight_dir, f"{bkey}.bin"), b)
            weights[layer_idx] = (W, b)
            weight_files[wkey] = f"weights/{name}/{wkey}.bin"
            weight_files[bkey] = f"weights/{name}/{bkey}.bin"
            json_layers.append(
                {"type": "Linear", "in_features": inf, "out_features": outf})
        elif typ == "ReLU":
            json_layers.append({"type": "ReLU", "inplace": True})
        elif typ == "Softmax":
            json_layers.append({"type": "Softmax", "dim": 1})

    model_json = {
        "name": name,
        "input_shape": [1, layers[0][1]],
        "layers": json_layers,
        "weights": weight_files,
    }
    with open(os.path.join(ROOT, "models", f"{name}.json"), "w") as f:
        json.dump(model_json, f, indent=2, ensure_ascii=False)

    # 2. numpy 参考前向
    def forward(x):
        ref = x
        for layer_idx, (typ, inf, outf) in enumerate(layers):
            if typ == "Linear":
                W, b = weights[layer_idx]
                ref = ref @ W.T + b
            elif typ == "ReLU":
                ref = np.maximum(ref, 0.0)
            elif typ == "Softmax":
                ref = np.exp(ref - ref.max(axis=1, keepdims=True))
                ref = ref / ref.sum(axis=1, keepdims=True)
        return ref

    # 3. 生成各 batch 的输入与参考输出
    in_f = layers[0][1]
    for B in BATCHES:
        x = rng.standard_normal((B, in_f)).astype(np.float32)
        save_bin(os.path.join(data_dir, f"{name}_b{B}.bin"), x)
        save_bin(os.path.join(data_dir, f"{name}_b{B}_ref.bin"), forward(x))

    print(f"[gen] {name}: weights + batches {BATCHES} done")


def gen_residual():
    """生成 mlp_residual：带残差分支的玩具模型（计划 3.2/7.1）。

    结构（两条分支的中间结果需同时存活，使张量生命周期出现分叉）：
        a1   = relu(x @ W0 + b0)            # [B, 512]
        main = a1 @ W2 + b2                 # [B, 256]（主分支）
        res  = a1 @ W3 + b3                 # [B, 256]（残差分支）
        s    = relu(main + res)             # Add + ReLU
        a3   = relu(s @ W6 + b6)            # [B, 128]
        out  = softmax(a3 @ W8 + b8)        # [B, 10]
    """
    name = "mlp_residual"
    rng = np.random.default_rng(42)
    weight_dir = os.path.join(ROOT, "models", "weights", name)
    data_dir = os.path.join(ROOT, "data")
    os.makedirs(weight_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    dims = {0: (1024, 512), 2: (512, 256), 3: (512, 256),
            6: (256, 128), 8: (128, 10)}
    weights = {}
    weight_files = {}
    for idx, (inf, outf) in dims.items():
        W = rng.standard_normal((outf, inf)).astype(np.float32) * 0.1
        b = rng.standard_normal(outf).astype(np.float32) * 0.1
        wkey, bkey = f"layer{idx}_weight", f"layer{idx}_bias"
        save_bin(os.path.join(weight_dir, f"{wkey}.bin"), W)
        save_bin(os.path.join(weight_dir, f"{bkey}.bin"), b)
        weights[idx] = (W, b)
        weight_files[wkey] = f"weights/{name}/{wkey}.bin"
        weight_files[bkey] = f"weights/{name}/{bkey}.bin"

    model_json = {
        "name": name,
        "input_shape": [1, 1024],
        "layers": [
            {"type": "Linear", "in_features": 1024, "out_features": 512},
            # 命名挂在 ReLU 上：a1 按定义为 relu 之后的激活，
            # 残差分支 "input": "a1" 必须消费 post-ReLU 张量
            {"type": "ReLU", "name": "a1"},
            {"type": "Linear", "in_features": 512, "out_features": 256,
             "name": "main"},
            {"type": "Linear", "in_features": 512, "out_features": 256,
             "name": "res", "input": "a1"},
            {"type": "Add", "inputs": ["main", "res"], "name": "s"},
            {"type": "ReLU"},
            {"type": "Linear", "in_features": 256, "out_features": 128},
            {"type": "ReLU"},
            {"type": "Linear", "in_features": 128, "out_features": 10},
            {"type": "Softmax", "dim": 1},
        ],
        "weights": weight_files,
    }
    with open(os.path.join(ROOT, "models", f"{name}.json"), "w") as f:
        json.dump(model_json, f, indent=2, ensure_ascii=False)

    def forward(x):
        a1 = np.maximum(x @ weights[0][0].T + weights[0][1], 0.0)
        main = a1 @ weights[2][0].T + weights[2][1]
        res = a1 @ weights[3][0].T + weights[3][1]
        s = np.maximum(main + res, 0.0)
        a3 = np.maximum(s @ weights[6][0].T + weights[6][1], 0.0)
        logits = a3 @ weights[8][0].T + weights[8][1]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    for B in BATCHES:
        x = rng.standard_normal((B, 1024)).astype(np.float32)
        save_bin(os.path.join(data_dir, f"{name}_b{B}.bin"), x)
        save_bin(os.path.join(data_dir, f"{name}_b{B}_ref.bin"), forward(x))
    print(f"[gen] {name}: weights + batches {BATCHES} done")


def main():
    targets = sys.argv[1:] or list(MODELS.keys()) + ["mlp_residual"]
    for name in targets:
        if name == "mlp_residual":
            gen_residual()
        elif name in MODELS:
            gen_model(name, MODELS[name])
        else:
            print(f"unknown model: {name}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
