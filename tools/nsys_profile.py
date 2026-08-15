#!/usr/bin/env python3
"""nsys profiling + timeline 可视化（计划 4.5 辅助证据 / 阶段四 Nsight timeline 归档）

用 NVIDIA Nsight Systems 抓取 TinyInfer 推理的 per-kernel timeline，
导出 SQLite，提取 kernel / memcpy 数据，生成三配置对比的 timeline 甘特图。

补上计划 5.2「nsys 自动化 profiling 脚本」、4.2「nsys timeline 截图归档」、
4.5「nsys 作为 Δ 归因辅助证据」与阶段四任务 4.3「Nsight timeline 截图」。

注意（计划 4.5 纪律）：nsys timeline 中相邻 kernel 的间隙不等于 launch 开销，
间隙可能来自 CPU 调度、runtime/driver 调用、stream 同步等多种成分。
本图仅作为 Δ 归因的辅助证据与存档材料，不作为 H2 的判定依据。

用法：python3 tools/nsys_profile.py [project_root]
依赖：nsys（已安装）、python3 + matplotlib + sqlite3
输出：docs/img/nsys_timeline.png
"""
import os
import sys
import sqlite3
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

NSYS = "nsys"
MODEL = "models/mlp_large.json"
INPUT = "data/mlp_large_b1.bin"

CONFIGS = [
    {
        "name": "Config0 (no opt)",
        "flags": ["--no-fuse", "--no-reuse", "--no-graph"],
        "color": "#e74c3c",
    },
    {
        "name": "Config3 (fuse+reuse+graph)",
        "flags": [],
        "color": "#2ecc71",
    },
    {
        "name": "cuBLAS baseline",
        "flags": ["--cublas", "--no-fuse", "--no-reuse", "--no-graph"],
        "color": "#3498db",
    },
]


def run_nsys(root, cfg, out_prefix):
    """用 nsys profile 抓取单次推理的 timeline，返回 .nsys-rep 路径。"""
    exe = os.path.join(root, "build", "tinyinfer")
    cmd = [
        NSYS, "profile",
        "-o", out_prefix,
        "--force-overwrite=true",
        "--stats=false",
        exe,
        "--model", os.path.join(root, MODEL),
        "--input", os.path.join(root, INPUT),
        "--batch", "1",
    ] + cfg["flags"]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_prefix + ".nsys-rep"


def export_sqlite(nsys_rep, sqlite_path):
    """将 .nsys-rep 导出为 SQLite。"""
    subprocess.run(
        [NSYS, "export", "-t", "sqlite", "-o", sqlite_path, nsys_rep],
        check=True, capture_output=True,
    )


def extract_events(sqlite_path):
    """从 SQLite 提取 kernel 与 memcpy 事件，返回按时间排序的列表。

    每个事件: (kind, name, start_ns, end_ns, extra)
      kind: 'kernel' | 'h2d' | 'd2h'
      name: kernel 名称（简化）或 memcpy 描述
      extra: kernel 的 grid/block 信息或 memcpy 的字节数
    """
    conn = sqlite3.connect(sqlite_path)
    c = conn.cursor()

    events = []

    # kernel 事件
    rows = c.execute(
        "SELECT k.start, k.end, k.demangledName, k.gridX, k.gridY, k.blockX, k.blockY "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k ORDER BY k.start"
    ).fetchall()
    for r in rows:
        start, end, name_id, gx, gy, bx, by = r
        name_row = c.execute(
            "SELECT value FROM StringIds WHERE id=?", (name_id,)
        ).fetchone()
        full_name = name_row[0] if name_row else f"kernel_{name_id}"
        short = _simplify_kernel_name(full_name)
        events.append(("kernel", short, start, end, f"grid({gx},{gy}) blk({bx},{by})"))

    # memcpy 事件（copyKind: 1=H2D, 2=D2H）
    rows = c.execute(
        "SELECT start, end, copyKind, bytes "
        "FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"
    ).fetchall()
    for r in rows:
        start, end, kind, nbytes = r
        if kind == 1:
            events.append(("h2d", "H2D", start, end, f"{nbytes} B"))
        elif kind == 2:
            events.append(("d2h", "D2H", start, end, f"{nbytes} B"))

    conn.close()
    events.sort(key=lambda e: e[2])
    return events


def _simplify_kernel_name(full):
    """将 C++ mangled 名称简化为可读短名。"""
    if "fused_gemm_relu" in full:
        return "fused_gemm_relu"
    if "gemm_kernel" in full:
        return "gemm"
    if "softmax_kernel" in full:
        return "softmax"
    if "bias_add" in full:
        return "bias_add"
    if "relu_kernel" in full:
        return "relu"
    if "add_kernel" in full:
        return "add"
    return full.split("(")[0].split("::")[-1][:20]


def plot_timelines(configs_events, out_path):
    """绘制三配置对比的 timeline 甘特图。

    每行一个配置，显示 H2D → kernels（带间隙标注）→ D2H。
    时间归零到第一个事件的 start，单位微秒。
    """
    fig, axes = plt.subplots(len(configs_events), 1, figsize=(14, 4 * len(configs_events)))
    if len(configs_events) == 1:
        axes = [axes]

    kind_colors = {
        "kernel": "#2ecc71",
        "h2d": "#f39c12",
        "d2h": "#9b59b6",
    }
    kind_hatches = {
        "kernel": None,
        "h2d": "//",
        "d2h": "\\\\",
    }

    for ax, (cfg, events) in zip(axes, configs_events):
        if not events:
            ax.set_title(f"{cfg['name']} (no events)")
            continue

        t0 = events[0][2]  # 归零基准
        y = 0
        labels_used = set()

        for i, (kind, name, start, end, extra) in enumerate(events):
            s_us = (start - t0) / 1000.0
            e_us = (end - t0) / 1000.0
            dur_us = e_us - s_us
            color = kind_colors.get(kind, "#95a5a6")
            hatch = kind_hatches.get(kind)

            bar = ax.barh(y, dur_us, left=s_us, height=0.6,
                          color=color, edgecolor="black", linewidth=0.5,
                          hatch=hatch, alpha=0.85)
            # 在 bar 上标注名称 + 持续时间
            label = f"{name} {dur_us:.1f}us"
            if dur_us > 5:
                ax.text(s_us + dur_us / 2, y, label, ha="center", va="center",
                        fontsize=7, fontweight="bold", color="black")
            else:
                ax.text(e_us + 1, y, label, ha="left", va="center",
                        fontsize=6, color="black")

        # 标注 kernel 间的间隙（Δ 归因辅助证据，非判定依据）
        kernel_events = [e for e in events if e[0] == "kernel"]
        for i in range(len(kernel_events) - 1):
            gap_us = (kernel_events[i + 1][2] - kernel_events[i][3]) / 1000.0
            if gap_us > 0.5:
                gap_start = (kernel_events[i][3] - t0) / 1000.0
                ax.annotate(f"gap {gap_us:.1f}us",
                            xy=(gap_start + gap_us / 2, y + 0.35),
                            fontsize=6, color="#e74c3c", ha="center",
                            fontstyle="italic")

        ax.set_yticks([])
        ax.set_title(f"{cfg['name']}  ({len(kernel_events)} kernels)", fontsize=11)
        ax.set_xlabel("Time (us, zeroed to first event)", fontsize=9)
        ax.set_ylim(-0.5, 0.5)
        ax.grid(axis="x", alpha=0.3)

    # 图例
    legend_patches = [
        mpatches.Patch(facecolor=kind_colors["h2d"], hatch="//", edgecolor="black", label="H2D (cudaMemcpy)"),
        mpatches.Patch(facecolor=kind_colors["kernel"], edgecolor="black", label="CUDA kernel"),
        mpatches.Patch(facecolor=kind_colors["d2h"], hatch="\\\\", edgecolor="black", label="D2H (cudaMemcpy)"),
    ]
    fig.legend(handles=legend_patches, loc="upper right", fontsize=9)

    fig.suptitle(
        "TinyInfer nsys timeline (mlp_large batch=1) — per-kernel device time + gaps\n"
        "Note: inter-kernel gaps include CPU scheduling / runtime / driver etc; "
        "auxiliary evidence only for Delta attribution (plan 4.5)",
        fontsize=11, y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    img_dir = os.path.join(root, "docs", "img")
    os.makedirs(img_dir, exist_ok=True)
    out_img = os.path.join(img_dir, "nsys_timeline.png")

    tmpdir = tempfile.mkdtemp(prefix="nsys_prof_")
    configs_events = []

    for i, cfg in enumerate(CONFIGS):
        print(f"\n=== Profiling {cfg['name']} ===")
        prefix = os.path.join(tmpdir, f"cfg{i}")
        nsys_rep = run_nsys(root, cfg, prefix)
        sqlite_path = os.path.join(tmpdir, f"cfg{i}.sqlite")
        export_sqlite(nsys_rep, sqlite_path)
        events = extract_events(sqlite_path)
        kernels = [e for e in events if e[0] == "kernel"]
        total_kernel = sum(e[3] - e[2] for e in kernels) / 1000.0
        total_span = (events[-1][3] - events[0][2]) / 1000.0 if events else 0
        print(f"  {len(kernels)} kernels, kernel time {total_kernel:.1f} us, "
              f"total span {total_span:.1f} us")
        configs_events.append((cfg, events))

    plot_timelines(configs_events, out_img)
    print(f"\nDone. Timeline saved to {out_img}")
    print("Note: based on nsys per-kernel device time capture, not aggregated rebuild.")


if __name__ == "__main__":
    main()