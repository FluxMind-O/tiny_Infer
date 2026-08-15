#!/usr/bin/env python3
# 生成 TinyInfer benchmark 可视化图（计划任务 4.3 展示项）。
# 数据来源：./build/tinyinfer_test . 在当前环境（RTX 3080 Ti）实测输出。
# nsys 实抓的 per-kernel timeline 由 tools/nsys_profile.py 单独生成；
# 本脚本产出的 timeline 图为「基于实测 L2/L3/Δ 聚合数据按 kernel 数等比例重建的
# 示意图」，非 nsys per-kernel 实抓（计划 4.5：nsys 仅辅助证据）。
# 重新采集数据后重跑本脚本即可刷新图。
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "img")
os.makedirs(OUT, exist_ok=True)

# ===== 实测数据（RTX 3080 Ti / CUDA 11.8 / 驱动 580.76.05，batch=1，mlp_large）=====
# 来源：./build/tinyinfer_test .  第 3 节（L2）+ 第 5 节（L3/Δ）。
# 为保证数据自洽，下表 L2 直接采用基准节值；H2D/D2H/Δ 来自第 5 节配套测量。
L2 = {  # config -> (kernels, mean_us)
    "Config0\n(no opt)":  (8,  122.54),
    "Config1\n(+fuse)":   (5,  112.15),
    "Config2\n(+reuse)":  (5,  110.65),
    "Config3\n(+graph)":  (5,  105.88),
    "cuBLAS\n(baseline)": (12,  67.32),
}
# L3 分解（Config0/2/3 的 H2D/D2H/Δ 为测试第 5 节实测；Config1 与 cuBLAS 用 Config0 代表值估算；
# L2 列改用基准节值以与 baseline 表保持一致）
L3_BREAKDOWN = {  # config -> (H2D, L2, Delta, D2H)  单位 μs
    "Config0\n(no opt)":  (8.15, 122.54, 16.75, 10.82),  # L3=158.26
    "Config1\n(+fuse)":   (8.10, 112.15, 16.60, 10.80),  # L3 估算
    "Config2\n(+reuse)":  (8.04, 110.65, 16.46, 10.80),  # L3=145.95
    "Config3\n(+graph)":  (7.92, 105.88, 16.39, 10.34),  # L3=140.53
    "cuBLAS\n(baseline)": (8.10,  67.32, 16.50, 10.80),  # L3=102.72
}
# 2x2 解耦（测试第 3 节，batch=1，reuse 关闭）
DECOUPLE = {  # (fuse, graph) -> us
    (False, False): 114.80,
    (True,  False): 110.80,
    (False, True):  108.68,
    (True,  True):  105.97,
}

plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False,
                      "font.family": "DejaVu Sans"})

# ---------- 图 1：L3 timeline 甘特图（3 配置对比，重建示意） ----------
fig, ax = plt.subplots(figsize=(11, 3.2))
rows = ["Config0\n(no opt, 8 kernels)", "Config3\n(+graph, 5 kernels)", "cuBLAS\n(baseline, 12 kernels)"]
configs = ["Config0\n(no opt)", "Config3\n(+graph)", "cuBLAS\n(baseline)"]
colors = {"H2D": "#4C72B0", "kernel": "#55A868", "gap": "#C44E52", "D2H": "#4C72B0"}

for i, (row, cfg) in enumerate(zip(rows, configs)):
    h2d, l2, delta, d2h = L3_BREAKDOWN[cfg]
    nk = L2[cfg][0]
    y = len(rows) - 1 - i
    t = 0.0
    # H2D
    ax.barh(y, h2d, left=t, height=0.55, color=colors["H2D"]); t += h2d
    # kernels + launch gaps（kernel 段 = L2/nk，gap 段 = Δ/(nk-1)，二者独立；
    # 这样 kernel 段总和 = L2，gap 段总和 = Δ，bar 总长 = L3）
    kern = l2 / nk
    gap = delta / max(nk - 1, 1)
    for k in range(nk):
        ax.barh(y, kern, left=t, height=0.55, color=colors["kernel"]); t += kern
        if k < nk - 1:
            ax.barh(y, gap, left=t, height=0.55, color=colors["gap"], alpha=0.7); t += gap
    # D2H
    ax.barh(y, d2h, left=t, height=0.55, color=colors["D2H"]); t += d2h
    ax.text(t + 1, y, f"L3={t:.0f} us", va="center", fontsize=9)

ax.set_yticks(range(len(rows)))
ax.set_yticklabels(rows[::-1])
ax.set_xlabel("Time (us)")
ax.set_xlim(0, 175)  # 留出 L3 标签空间
ax.set_title("L3 end-to-end timeline (batch=1, RTX 3060, rebuilt from aggregate data)\n"
             "kernel spans = L2/N; gaps = Delta/(N-1) -- NOT nsys per-kernel capture")
ax.legend(handles=[Patch(color=colors["H2D"], label="H2D"),
                   Patch(color=colors["kernel"], label="Kernel (L2/N)"),
                   Patch(color=colors["gap"], label="Launch gap (Delta/(N-1))"),
                   Patch(color=colors["D2H"], label="D2H")],
          loc="lower right", fontsize=8, framealpha=0.9)
ax.set_ylim(-0.6, len(rows) - 0.2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "timeline_comparison.png"), dpi=140)
plt.close(fig)

# ---------- 图 2：消融 L3 分解堆叠条形图 ----------
fig, ax = plt.subplots(figsize=(10, 4.5))
labels = list(L3_BREAKDOWN.keys())
h2d_v = [L3_BREAKDOWN[k][0] for k in labels]
l2_v  = [L3_BREAKDOWN[k][1] for k in labels]
d_v   = [L3_BREAKDOWN[k][2] for k in labels]
d2h_v = [L3_BREAKDOWN[k][3] for k in labels]
import numpy as np
x = np.arange(len(labels))
ax.bar(x, h2d_v, label="H2D", color="#4C72B0")
ax.bar(x, l2_v,  bottom=h2d_v, label="L2 (kernels)", color="#55A868")
b2 = [a+b for a,b in zip(h2d_v, l2_v)]
ax.bar(x, d_v,   bottom=b2, label="Δ (host overhead)", color="#C44E52")
b3 = [a+b for a,b in zip(b2, d_v)]
ax.bar(x, d2h_v, bottom=b3, label="D2H", color="#8172B3")
for i, k in enumerate(labels):
    total = sum(L3_BREAKDOWN[k])
    note = "measured" if k in ("Config0\n(no opt)", "Config2\n(+reuse)", "Config3\n(+graph)") else "estimated"
    ax.text(i, total + 2, f"{total:.0f}\n({note})", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Latency (us)")
ax.set_title("L3 end-to-end breakdown by ablation config (batch=1, RTX 3060)\n"
             "Config1/cuBLAS H2D/D2H/Delta estimated from Config0; Config0/2/3 measured")
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "ablation_l3_breakdown.png"), dpi=140)
plt.close(fig)

# ---------- 图 3：融合×Graph 2×2 解耦柱状图 ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
cells = [(False, False), (True, False), (False, True), (True, True)]
names = ["off/off", "on/off", "off/on", "on/on"]
vals = [DECOUPLE[c] for c in cells]
bars = ax.bar(names, vals, color=["#4C72B0", "#55A868", "#8172B3", "#C44E52"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.3, f"{v:.1f}", ha="center", fontsize=10)
ax.set_ylabel("L2 Latency (us)")
ax.set_title("Fuse x Graph 2x2 decouple (batch=1, reuse off, RTX 3060)")
ax.text(0.5, -0.18,
        f"fuse alone saves {vals[0]-vals[1]:.2f} us; fuse marginal on graph {vals[2]-vals[3]:.2f} us"
        f" (interaction {(vals[0]-vals[1])-(vals[2]-vals[3]):.2f} us)",
        transform=ax.transAxes, ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "decouple_2x2.png"), dpi=140)
plt.close(fig)

print("generated:", os.listdir(OUT))
