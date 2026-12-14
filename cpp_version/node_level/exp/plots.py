#!/usr/bin/env python3
"""Figures for the node-level experiments, drawn from the CSV tables that tables.py writes.

usage: plots.py EXPERIMENTS_DIR      (each figure is saved next to its table)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(sys.argv[1]).resolve()
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
# stage -> (label, colour, columns added together); the same colours in every stage figure
STAGES = {
    "kernel": ("GPU split search", BLUE, ["kernel"]),
    "cpu": ("CPU preparation / search", ORANGE, ["host_prep", "cpu_search"]),
    "sort": ("GPU sort", "#00b894", ["gpu_sort"]),
    "partition": ("GPU partition", "#f2a600", ["partition"]),
    "apply": ("CPU partition / apply", "#ee7fac", ["apply"]),
    "other": ("transfer + other", "#b5b5b5", ["transfer", "other"]),
}
VARIANTS = {
    "native": "ranger",
    "batch-cpu-fused": "batched, CPU only",
    "node-v2-resident": "+ GPU search",
    "gpusort-host": "+ GPU sort",
    "gpusort-device": "+ GPU partition\n(final node-level)",
}
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False})


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path.relative_to(OUT))


def stage(table, name, suffix):
    return sum(table[c + suffix] for c in STAGES[name][2] if c + suffix in table)


def total_time(folder):
    d = pd.read_csv(folder / "total_time.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for column, label, color, above in (("native_s", "ranger", ORANGE, True), ("gpusort-device_s", "node-level", BLUE, False)):
        ax.plot(d.rows, d[column], color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label)
    for r in d.itertuples(index=False):
        ratio = r[1] / r[2]
        ax.annotate(f"{ratio:.1f}×", (r[0], max(r[1], r[2])), xytext=(0, 9), textcoords="offset points",
                    ha="center", color=INK, fontsize=9)
    ax.set(xscale="log", yscale="log", xlabel="training rows", ylabel="tree growing time (s)",
           title="ranger vs node-level (label: speedup over ranger)")
    ax.set_xticks(d.rows, [f"{n // 1000}k" for n in d.rows])
    ax.minorticks_off()
    ax.grid(axis="y")
    ax.margins(y=0.12)
    ax.legend(loc="upper left")
    save(fig, folder / "total_time.png")


def node_size(folder):
    d = pd.read_csv(folder / "exp2_by_node_size.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    bars = ax.bar(d.size_bin, d.speedup, 0.6, color=BLUE)
    ax.bar_label(bars, [f"{s:.1f}×" for s in d.speedup], padding=3, color=INK)
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.set_ylim(0, 1.12 * d.speedup.max())
    ax.set(xlabel="median node size of the tree level (samples)", ylabel="speedup over the batched CPU version",
           title="Node-level speeds up levels of small nodes most")
    ax.grid(axis="y")
    ax.tick_params(length=0)
    save(fig, folder / "exp2_by_node_size.png")


def width_and_size(folder):
    d = pd.read_csv(folder / "exp4_width_x_node_size.csv")
    sizes = list(dict.fromkeys(pd.read_csv(folder / "exp2_by_node_size.csv").size_bin))
    widths = ["1", "2-7", "8-31", "32-127", "128-511", ">=512"]
    grid = d.pivot(index="width_bin", columns="size_bin", values="speedup").reindex(index=widths, columns=sizes)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    cmap = LinearSegmentedColormap.from_list("blue", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
    top = grid.max().max()
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=top, aspect="auto", origin="lower")
    for i, w in enumerate(widths):
        for j, s in enumerate(sizes):
            v = grid.loc[w, s]
            if pd.notna(v):
                ax.text(j, i, f"{v:.1f}×" if v >= 1 else f"{v:.2f}×", ha="center", va="center",
                        color="white" if v > 0.45 * top else INK)
    ax.set_xticks(range(len(sizes)), sizes)
    ax.set_yticks(range(len(widths)), widths)
    ax.set_xticks([x - 0.5 for x in range(1, len(sizes))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(widths))], minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="median node size of the tree level (samples)", ylabel="nodes searched together in the level",
           title="Speedup over the batched CPU version (blank: no such level)")
    save(fig, folder / "exp4_width_x_node_size.png")


def level_breakdown(folder):
    rows = 500000 if (folder / "exp3_level_breakdown_500000.csv").exists() else max(
        int(p.stem.split("_")[-1]) for p in folder.glob("exp3_level_breakdown_*.csv"))
    d = pd.read_csv(folder / f"exp3_level_breakdown_{rows}.csv")
    share = d.share_of_time_pct.cumsum()
    shown = d[d.depth <= d.depth[share >= 99.5].min()]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    base = 0 * shown.depth
    for name, (label, color, _) in STAGES.items():
        v = stage(shown, name, "_ms_per_tree")
        ax.bar(shown.depth, v, 0.82, bottom=base, color=color, label=label)
        base = base + v
    half = int(d.depth[share >= 50].min())
    ax.axvline(half + 0.5, color=MUTED, lw=1, ls="--")
    ax.text(half + 0.8, base.max() * 0.93, f"levels 0–{half}: {share[half]:.0f}% of the time", color=INK)
    ax.set(xlabel="tree level (0 = root)", ylabel="time per tree (ms)",
           title=f"Node-level time by tree level, {rows:,} rows")
    ax.grid(axis="y")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="center right")
    save(fig, folder / f"exp3_level_breakdown_{rows}.png")


def stage_profiling(folder):
    d = pd.read_csv(folder / "stage_breakdown.csv")
    sizes = sorted(d.rows.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.4 * len(sizes), 4), sharey=True, squeeze=False)
    for ax, rows in zip(axes[0], sizes):
        t = d[d.rows == rows].set_index("variant").reindex(VARIANTS)
        y = range(len(t))
        native = t.total_s.where(t.index == "native", 0)
        ax.barh(y, native, 0.6, color="#7a7a7a", label="ranger (no stage timers)")
        left = native
        for name, (label, color, _) in STAGES.items():
            v = stage(t, name, "_s").fillna(0)
            ax.barh(y, v, 0.6, left=left, color=color, label=label)
            left = left + v
        for i, total in enumerate(t.total_s):
            ax.annotate(f"{total:.1f} s", (left.iloc[i], i), xytext=(4, 0), textcoords="offset points", va="center", color=INK)
        ax.set_yticks(y, list(VARIANTS.values()))
        ax.tick_params(axis="y", length=0)
        ax.set(title=f"{rows:,} rows", xlabel="tree growing time (s)")
        ax.set_xlim(0, 1.18 * t.total_s.max())
        ax.grid(axis="x")
    axes[0][0].invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save(fig, folder / "stage_breakdown.png")


total_time(OUT / "exp0_total_time")
node_size(OUT / "exp2_exp4_width_nodesize")
width_and_size(OUT / "exp2_exp4_width_nodesize")
level_breakdown(OUT / "exp3_level_breakdown")
stage_profiling(OUT / "exp5_stage_profiling")
