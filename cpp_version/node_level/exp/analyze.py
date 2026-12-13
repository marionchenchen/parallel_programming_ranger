#!/usr/bin/env python3
"""Figures and tables for the node-level experiments.

usage: analyze.py EXPERIMENTS_DIR
Inputs : EXPERIMENTS_DIR/raw/<rows>-100-<label>.{summary,levels,nodes}.csv (run_variants.sh)
         EXPERIMENTS_DIR/raw/cudatree.txt (bench_cudatree.py)
Outputs: one sub-folder per experiment.

Level pairing: the CPU batch run (batch-cpu-fused) and the GPU run grow identical forests, so (tree, depth) names the
same level in both. level_ms covers prepare + search + apply. "Level width" is the number of nodes searched together in
one level; it follows from the tree shape and is not a parameter.
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

warnings.filterwarnings("ignore")
OUT = Path(sys.argv[1]).resolve()
RAW = OUT / "raw"
ALL_SIZES = sorted(int(p.name.split("-")[0]) for p in RAW.glob("*-100-native.summary.csv"))
SIZES = [n for n in ALL_SIZES if n >= 50000] or ALL_SIZES  # sizes used by the stage and per-level analyses
FIG = TAB = OUT


def use(folder):
    """Send the following figures and tables to EXPERIMENTS_DIR/<folder>."""
    global FIG, TAB
    FIG = TAB = OUT / folder
    FIG.mkdir(parents=True, exist_ok=True)


from matplotlib import font_manager
_font = next(f for f in font_manager.findSystemFonts() if "NotoSansCJK-Regular" in f)
font_manager.fontManager.addfont(_font)
_cjk = next(f.name for f in font_manager.fontManager.ttflist if "NotoSansCJK-Regular" in f.fname)
plt.rcParams["font.family"] = [_cjk, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Validated categorical slots (reference palette, light mode). One colour per pipeline stage, in every figure.
STAGE = [  # key, label, colour
    ("prepare", "主機準備", "#257de0"),
    ("cpu_search", "CPU 搜尋", "#f47230"),
    ("transfer", "H2D/D2H 傳輸", "#00b894"),
    ("gpu_sort", "GPU 排序", "#f2a600"),
    ("kernel", "GPU 搜尋 kernel", "#ee7fac"),
    ("partition", "GPU 樣本分割", "#008a17"),
    ("apply", "主機 apply", "#6a4ce2"),
    ("other", "其他／未細分", "#b8b8b8"),
]
COLOR = {k: c for k, _, c in STAGE}
LABEL = {k: l for k, l, _ in STAGE}
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"

VARIANTS = [  # label, display name, group
    ("native", "Ranger native (CPU)", "cpu"),
    ("batch-cpu-fused", "batch-cpu:fused (CPU)", "cpu"),
    ("node-v2-resident", "node-v2:resident（主機分割）", "gpu"),
    ("gpusort-host", "gpusort（主機分割）", "gpu"),
    ("gpusort-device", "gpusort + GPU 分割（node-level）", "gpu"),
    ("cudatree", "CudaTree（移植版，同一張 GPU）", "ref"),
]
NAME = {v: n for v, n, _ in VARIANTS}
def path(rows, label, kind):
    return RAW / f"{rows}-100-{label}.{kind}.csv"


def load(rows, label, kind):
    p = path(rows, label, kind)
    return pd.read_csv(p) if p.exists() else None


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b0b0b0")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def cudatree_runs():
    """(rows -> list of (fit seconds, test accuracy)) from the repeats in raw/cudatree.txt."""
    out = {}
    f = RAW / "cudatree.txt"
    if f.exists():
        for line in f.read_text().splitlines():
            if "fit_s=" in line:
                kv = dict(p.split("=") for p in line.replace("cudatree ", "").split() if "=" in p)
                out.setdefault(int(kv["rows"]), []).append((float(kv["fit_s"]), float(kv["test_acc"])))
    return out


def grow_seconds(rows, label):
    if label == "cudatree":
        runs = cudatree_runs().get(rows)
        return float(np.median([t for t, _ in runs])) if runs else None
    s = load(rows, label, "summary")
    return None if s is None else float(s.grow_ms.iloc[0]) / 1000


# ---------------------------------------------------------------- stage breakdown
def stages(rows, label):
    """Seconds per pipeline stage for one run; 'other' is whatever grow time the stage timers do not cover."""
    grow = grow_seconds(rows, label)
    lv = load(rows, label, "levels")
    if grow is None:
        return None
    if label in ("native", "cudatree") or lv is None or lv.empty:
        return {"other": grow}
    s = lambda c: float(lv[c].sum()) / 1000 if c in lv else 0.0
    out = {"prepare": s("prepare_ms")}
    if label == "batch-cpu-fused":
        out["cpu_search"] = s("search_ms")
        out["apply"] = s("apply_ms")
    else:
        out["transfer"] = s("h2d_ms") + s("d2h_ms")
        out["gpu_sort"] = s("gpu_sort_ms")
        out["kernel"] = s("kernel_event_ms")
        out["partition"] = s("gpu_partition_ms")
        out["apply"] = s("apply_ms") - out["partition"]
    out["other"] = max(grow - sum(out.values()), 0.0)
    return out


def fig_breakdown():
    fig, axes = plt.subplots(1, len(SIZES), figsize=(5 * len(SIZES) + 1, 4.6), sharey=True, squeeze=False)
    rows_out, wide = [], []
    for ax, rows in zip(axes[0], SIZES):
        labels = [(v, n) for v, n, g in VARIANTS if g != "ref" and grow_seconds(rows, v) is not None]
        axis_max = max((sum(stages(rows, v).values()) for v, _ in labels), default=1.0)
        for i, (v, n) in enumerate(labels):
            st = stages(rows, v)
            total = grow_seconds(rows, v)
            timed = v != "native"  # native Ranger has no stage timers, only the total
            wide.append({"rows": rows, "variant": v,
                         **{f"{k}_s": (round(st.get(k, 0.0), 3) if timed else "") for k, _, _ in STAGE},
                         "total_s": round(total, 3)})
            left = 0.0
            for key, _, _ in STAGE:
                w = st.get(key, 0.0)
                if w <= 0:
                    continue
                ax.barh(i, w, left=left, color=COLOR[key], edgecolor="white", linewidth=1.2, height=0.62)
                if w / axis_max >= 0.065:
                    ax.text(left + w / 2, i, f"{w:.2f}" if axis_max < 2 else f"{w:.1f}", ha="center", va="center", fontsize=7.5, color="white" if key in ("prepare", "partition", "apply") else INK)
                left += w
            ax.text(left, i, f"  {left:.2f} s" if axis_max < 2 else f"  {left:.1f} s", va="center", fontsize=8.5, color=INK)
            for key, w in st.items():
                rows_out.append({"rows": rows, "variant": v, "stage": key, "seconds": round(w, 3)})
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([n for _, n in labels], fontsize=9, color=INK)
        ax.set_title(f"{rows // 1000}k 筆", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("100 棵樹的建樹時間（秒）")
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        style(ax, "x")
    axes[0][0].invert_yaxis()  # once: the panels share the y axis, so native stays on top
    handles = [Patch(color=c, label=l) for _, l, c in STAGE]
    fig.legend(handles=handles, ncol=8, loc="lower center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("各版本建樹時間的階段分解（單執行緒、100 棵、mtry=8、seed=42）", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(FIG / "exp5_stage_breakdown.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows_out).to_csv(TAB / "stage_breakdown.csv", index=False)
    pd.DataFrame(wide).rename(columns={"prepare_s": "host_prep_s"}).to_csv(TAB / "stage_breakdown_wide.csv", index=False)


def fig_speedup():
    rows_out = []
    fig, ax = plt.subplots(figsize=(11, 4.8))
    versions = ["gpusort-device", "cudatree"]
    # fixed colour per version so a filter never repaints survivors
    fixed = {"gpusort-device": "#257de0", "cudatree": "#ec4647"}
    palette = [fixed[v] for v in versions]
    width = 0.8 / len(versions)
    for j, v in enumerate(versions):
        xs, ys = [], []
        for i, rows in enumerate(ALL_SIZES):
            nat, g = grow_seconds(rows, "native"), grow_seconds(rows, v)
            if nat and g:
                xs.append(i + (j - (len(versions) - 1) / 2) * width)
                ys.append(nat / g)
                rows_out.append({"rows": rows, "variant": v, "grow_s": round(g, 2), "native_s": round(nat, 2), "speedup": round(nat / g, 2)})
        ax.bar(xs, ys, width=width * 0.88, color=palette[j], label=NAME[v], edgecolor="white", linewidth=1)
        for x, y in zip(xs, ys):
            ax.text(x, y * 1.06, f"{y:.2f}" if y < 1 else f"{y:.1f}", ha="center", fontsize=7, color=INK)
    ax.axhline(1, color=INK2, linewidth=1, linestyle="--")
    ax.set_xticks(range(len(ALL_SIZES)))
    ax.set_xticklabels([f"{r // 1000}k 筆" for r in ALL_SIZES])
    ax.set_yscale("log")
    ax.set_ylim(0.05, 40)
    ax.set_ylabel("相對 Ranger native 的加速倍數（對數軸，同時段實測）")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.set_title("總建樹時間換算的加速倍數：對 native（1× 虛線）；CudaTree 為移植版，同一張 GPU", loc="left", fontsize=11, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "exp0_speedup_vs_native.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows_out).to_csv(TAB / "speedup_vs_native.csv", index=False)
    totals = [{"rows": r, **{f"{v}_s": grow_seconds(r, v) for v in ["native"] + versions}} for r in ALL_SIZES]
    pd.DataFrame(totals).round(3).to_csv(TAB / "total_time.csv", index=False)


# ---------------------------------------------------------------- paired levels
def paired(rows, gpu, base="batch-cpu-fused"):
    """One row per (tree, depth): `base` and `gpu` level time plus the level's node-size and batch-width features.
    Columns keep the names cpu_level_ms / gpu_level_ms; `base` is whatever run is the slower-side reference."""
    cpu_lv, gpu_lv, nodes = load(rows, base, "levels"), load(rows, gpu, "levels"), load(rows, gpu, "nodes")
    if cpu_lv is None or gpu_lv is None or nodes is None:
        return None
    keys = ["tree", "depth"]
    agg = nodes.groupby(keys).samples.agg(width="size", median_samples="median", max_samples="max", total_samples="sum").reset_index()
    cpu = cpu_lv[keys + ["level_ms"]].rename(columns={"level_ms": "cpu_level_ms"})
    dev = gpu_lv[keys + ["level_ms"]].rename(columns={"level_ms": "gpu_level_ms"})
    df = agg.merge(cpu, on=keys).merge(dev, on=keys)
    df["rows"] = rows
    df["speedup"] = df.cpu_level_ms / df.gpu_level_ms
    return df


def all_paired(gpu):
    parts = [p for p in (paired(r, gpu) for r in SIZES) if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else None


SIZE_EDGES = [1, 64, 256, 1024, 4096, 16384, 65536, 1 << 30]
SIZE_LABELS = ["<64", "64–255", "256–1k", "1k–4k", "4k–16k", "16k–64k", "≥64k"]
WIDTH_EDGES = [1, 2, 8, 32, 128, 512, 1 << 30]
WIDTH_LABELS = ["1", "2–7", "8–31", "32–127", "128–511", "≥512"]
DIVERGING = LinearSegmentedColormap.from_list("gpu_cpu", ["#ec4647", "#f6c2c2", "#efefef", "#b9d5f6", "#257de0"])


def binned(df):
    df = df.copy()
    df["size_bin"] = pd.cut(df.median_samples, SIZE_EDGES, right=False, labels=SIZE_LABELS)
    df["width_bin"] = pd.cut(df.width, WIDTH_EDGES, right=False, labels=WIDTH_LABELS)
    return df


def cell_table(df):
    """Time-weighted speedup of each (node size, batch width) cell: total CPU time over total GPU time."""
    g = binned(df).groupby(["size_bin", "width_bin"], observed=True).agg(
        levels=("speedup", "size"), cpu_ms=("cpu_level_ms", "sum"), gpu_ms=("gpu_level_ms", "sum")).reset_index()
    g["speedup"] = g.cpu_ms / g.gpu_ms
    return g


def fig_heatmaps():
    fig, axes = plt.subplots(1, 1, figsize=(8.2, 4.9), squeeze=False)
    for ax, gpu in zip(axes[0], ["gpusort-device"]):
        title = "pure node-level（一個 block 一個節點）對 CPU batch"
        df = all_paired(gpu)
        if df is None:
            continue
        t = cell_table(df)
        t.to_csv(TAB / f"exp4b_speedup_{gpu}.csv", index=False)
        grid = np.full((len(WIDTH_LABELS), len(SIZE_LABELS)), np.nan)
        counts = np.zeros_like(grid)
        for _, r in t.iterrows():
            grid[WIDTH_LABELS.index(r.width_bin), SIZE_LABELS.index(r.size_bin)] = r.speedup
            counts[WIDTH_LABELS.index(r.width_bin), SIZE_LABELS.index(r.size_bin)] = r.levels
        norm = TwoSlopeNorm(vcenter=1.0, vmin=0.25, vmax=max(4.0, np.nanmax(grid)))
        im = ax.imshow(grid, cmap=DIVERGING, norm=norm, origin="lower", aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.1f}×\nn={int(counts[i, j])}", ha="center", va="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(SIZE_LABELS)))
        ax.set_xticklabels(SIZE_LABELS, fontsize=8.5)
        ax.set_yticks(range(len(WIDTH_LABELS)))
        ax.set_yticklabels(WIDTH_LABELS, fontsize=8.5)
        ax.set_xlabel("層內節點樣本數中位數")
        ax.set_ylabel("每層 node 數（層寬）")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("CPU 層時間 ÷ GPU 層時間（>1 藍色：GPU 較快）", fontsize=8.5)
    pooled_label = "／".join(f"{r // 1000}k" for r in SIZES)
    fig.suptitle(f"節點樣本數 × 層寬：各層的 GPU 相對 CPU 加速（{pooled_label} 合併，n 為層數）", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "exp4b_speedup_nodesize_x_width.png", dpi=200)
    plt.close(fig)


def fig_size_effect():
    """Speedup against node size alone: where does the GPU start to pay off, and how large does it get."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    series = [("gpusort-device", "pure node-level 對 CPU batch", "#257de0")]
    out = []
    for gpu, name, color in series:
        df = all_paired(gpu)
        if df is None:
            continue
        b = binned(df).groupby("size_bin", observed=True).agg(cpu=("cpu_level_ms", "sum"), gpu=("gpu_level_ms", "sum"), n=("speedup", "size")).reset_index()
        b["speedup"] = b.cpu / b.gpu
        b["variant"] = gpu
        out.append(b)
        x = [SIZE_LABELS.index(s) for s in b.size_bin]
        ax.plot(x, b.speedup, marker="o", markersize=7, linewidth=2, color=color, label=name, markeredgecolor="white", markeredgewidth=1.5)
        for xi, yi in zip(x, b.speedup):
            above = True
            ax.text(xi, yi * (1.12 if above else 0.86), f"{yi:.1f}×", ha="center", va="bottom" if above else "top", fontsize=8, color=INK)
    ax.axhline(1, color=INK2, linestyle="--", linewidth=1)
    ax.text(0.02, 1.07, "CPU = GPU", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4, 8, 16, 32]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(len(SIZE_LABELS)))
    ax.set_xticklabels(SIZE_LABELS)
    ax.set_xlabel("層內節點樣本數中位數")
    ax.set_ylabel("時間加權加速倍數（CPU ÷ GPU，對數軸）")
    ax.set_title("大節點與小節點的 GPU 加速效益", loc="left", fontsize=11, color=INK)
    values = np.concatenate([b.speedup.values for b in out])
    ax.set_ylim(min(0.8, values.min() * 0.6), max(4.0, values.max() * 2))
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "exp2_speedup_vs_node_size.png", dpi=200)
    plt.close(fig)
    if out:
        pd.concat(out).to_csv(TAB / "exp2_speedup_by_node_size.csv", index=False)


# ---------------------------------------------------------------- per-level breakdown
def fig_levels(rows=500000, label="gpusort-device"):
    lv = load(rows, label, "levels")
    if lv is None:
        return
    ntrees = lv.tree.nunique()
    agg = lv.groupby("depth").sum(numeric_only=True)
    cols = {
        "prepare": agg.prepare_ms,
        "transfer": agg.h2d_ms + agg.d2h_ms,
        "gpu_sort": agg.gpu_sort_ms,
        "kernel": agg.kernel_event_ms,
        "partition": agg.gpu_partition_ms,
        "apply": agg.apply_ms - agg.gpu_partition_ms,
    }
    other = agg.level_ms - sum(cols.values())
    cols["other"] = other.clip(lower=0)
    depths = agg.index.values
    fig, (ax, ax3, ax2) = plt.subplots(3, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [3, 1.3, 1.3]}, sharex=True)
    bottom = np.zeros(len(depths))
    table = {"depth": depths}
    for key, _, color in STAGE:
        if key not in cols:
            continue
        v = cols[key].values / ntrees
        ax.bar(depths, v, bottom=bottom, color=color, edgecolor="white", linewidth=0.8, width=0.85)
        bottom += v
        table[key + "_ms_per_tree"] = np.round(v, 3)
    share = 100 * bottom / bottom.sum()
    table["total_ms_per_tree"] = np.round(bottom, 3)
    table["share_of_time_pct"] = np.round(share, 2)
    ax3.bar(depths, share, color="#b9d5f6", edgecolor="white", width=0.85)
    ax3.set_ylabel("占總時間（%）")
    style(ax3)
    ax.set_ylabel("每棵樹在該深度的時間（毫秒）")
    ax.set_title(f"pure node-level 逐層時間分解（{rows // 1000}k 筆，{ntrees} 棵平均）", loc="left", fontsize=11, color=INK)
    handles = [Patch(color=c, label=l) for k, l, c in STAGE if k in cols]
    ax.legend(handles=handles, ncol=4, frameon=False, fontsize=8.5, loc="upper right")
    style(ax)
    nodes = load(rows, label, "nodes")
    per = nodes.groupby("depth").agg(width=("batch_size", "mean"), median=("samples", "median"))
    ax2.bar(depths, per.reindex(depths).width.values, color="#9dc8f7", edgecolor="white", width=0.85)
    ax2.set_yscale("log")
    ax2.set_ylabel("平均每層 node 數（層寬）", fontsize=8)
    ax2.set_xlabel("樹的深度")
    for d in depths[::4]:
        m = per["median"].get(d, np.nan)
        if not np.isnan(m):
            ax2.text(d, per.width.get(d, 1) * 1.15, f"{int(m):,}", ha="center", fontsize=7, color=INK2, rotation=0)
    ax2.text(0.99, 0.92, "柱上數字：該深度節點樣本數中位數", transform=ax2.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    style(ax2)
    fig.tight_layout()
    fig.savefig(FIG / f"exp3_level_breakdown_{rows}.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(table).to_csv(TAB / f"exp3_level_breakdown_{rows}.csv", index=False)


# ---------------------------------------------------------------- throughput by level width and node size
def fig_throughput():
    """Absolute efficiency of pure node-level: samples handled per millisecond, by batch width and node size."""
    parts = []
    keys = ["tree", "depth"]
    for r in SIZES:
        n, l = load(r, "gpusort-device", "nodes"), load(r, "gpusort-device", "levels")
        a = n.groupby(keys).samples.agg(width="size", median_samples="median", max_samples="max", total_samples="sum").reset_index()
        parts.append(a.merge(l[keys + ["level_ms"]], on=keys))
    records = pd.concat(parts)
    records.to_csv(TAB / "level_records.csv", index=False)
    d = binned(records)
    g = d.groupby(["width_bin", "size_bin"], observed=True).agg(levels=("level_ms", "size"), ms=("level_ms", "sum"), samples=("total_samples", "sum")).reset_index()
    g["samples_per_ms"] = g.samples / g.ms
    g["share_of_time_pct"] = 100 * g.ms / g.ms.sum()
    g.to_csv(TAB / "exp4a_throughput_and_share.csv", index=False)
    seq = LinearSegmentedColormap.from_list("seq", ["#eaf2fd", "#b9d5f6", "#257de0", "#0b3d80"])
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
    panels = [(g.samples_per_ms / 1000, "處理速度（千樣本／毫秒）", "{:.0f}k"), (g.share_of_time_pct, "占總時間（%）", "{:.1f}%")]
    for ax, (values, title, fmt) in zip(axes, panels):
        grid = np.full((len(WIDTH_LABELS), len(SIZE_LABELS)), np.nan)
        for (_, r), v in zip(g.iterrows(), values):
            grid[WIDTH_LABELS.index(r.width_bin), SIZE_LABELS.index(r.size_bin)] = v
        im = ax.imshow(grid, cmap=seq, origin="lower", aspect="auto", vmin=0, vmax=np.nanmax(grid))
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if not np.isnan(grid[i, j]):
                    dark = grid[i, j] > 0.55 * np.nanmax(grid)
                    ax.text(j, i, fmt.format(grid[i, j]), ha="center", va="center", fontsize=8, color="white" if dark else INK)
        ax.set_xticks(range(len(SIZE_LABELS)))
        ax.set_xticklabels(SIZE_LABELS, fontsize=8.5)
        ax.set_yticks(range(len(WIDTH_LABELS)))
        ax.set_yticklabels(WIDTH_LABELS, fontsize=8.5)
        ax.set_xlabel("層內節點樣本數中位數")
        ax.set_ylabel("每層 node 數（層寬）")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle("pure node-level：依層寬與節點大小分組", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "exp4a_throughput_and_share.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    steps = {
        "exp0_total_time": [fig_speedup],
        "exp5_stage_profiling": [fig_breakdown],
        "exp2_exp4_width_nodesize": [fig_throughput, fig_heatmaps, fig_size_effect],
        "exp3_level_breakdown": [lambda r=r: fig_levels(r, "gpusort-device") for r in SIZES],
    }
    for folder, functions in steps.items():
        use(folder)
        for function in functions:
            function()
        made = "\n".join(sorted(p.name for p in FIG.iterdir() if p.suffix in (".png", ".csv")))
        (FIG / "plot.log").write_text(f"sizes={ALL_SIZES} detail_sizes={SIZES}\n{made}\n")
        print(f"{folder}: {made.count('.png')} figures")
