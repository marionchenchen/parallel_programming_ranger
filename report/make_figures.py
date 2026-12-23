#!/usr/bin/env python3
"""Draw the report's figures and tables from report/data/slides/. Usage: python report/make_figures.py"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
SLIDES, FIGURES, TABLES = HERE / "data" / "slides", HERE / "figures", HERE / "tables"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# One colour per method in every figure.
RANGER, CUDATREE, HYBRID, NODE, DATALEVEL = "#7a7a7a", "#f47230", "#257de0", "#00b894", "#6a4ce2"
STAGES = {
    "kernel": ("GPU split search", "#257de0"), "host_prep": ("CPU preparation and search", "#f47230"),
    "gpu_sort": ("GPU sort", "#00b894"), "partition": ("GPU partition", "#f2a600"),
    "apply": ("CPU partition", "#ee7fac"), "transfer": ("transfer and other", "#b5b5b5"),
}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7.5,
    "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.titlesize": 8, "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False,
    "legend.fontsize": 7, "lines.linewidth": 1.5, "lines.markersize": 4.5})
for font in Path("/mnt/c/Windows/Fonts").glob("arial*.ttf"):
    matplotlib.font_manager.fontManager.addfont(font)
MARK = dict(marker="o", mec="white", mew=0.8)


def thousands(n):
    return f"{n / 1000:g}k" if n >= 1000 else f"{n:g}"


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print(name)


def node_figure():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.15), width_ratios=[1.12, 1, 1.12], layout="constrained")
    names = {"native": "ranger", "batch-cpu-fused": "batched, CPU", "node-v2-resident": "+ GPU search",
             "gpusort-host": "+ GPU sort", "gpusort-device": "+ GPU partition"}
    table = pd.read_csv(SLIDES / "stages.csv").set_index("variant").reindex(names)
    a.barh(range(len(names)), table.native, 0.62, color=RANGER)
    left = 0 * table.native
    for column, (label, color) in STAGES.items():
        a.barh(range(len(names)), table[column], 0.62, left=left, color=color, label=label, edgecolor="white", linewidth=0.4)
        left = left + table[column]
    for i, total in enumerate(table.total):
        a.annotate(f"{total:.1f} s", (total, i), xytext=(3, 0), textcoords="offset points", va="center")
    a.set_yticks(range(len(names)), names.values())
    a.tick_params(axis="y", length=0, labelcolor=INK)
    a.invert_yaxis()
    a.set(xlabel="tree growing time (s)", title="(a) Steps, 500k rows")
    a.set_xlim(0, 1.25 * table.total.max())
    a.grid(axis="x")

    d = pd.read_csv(SLIDES / "levels.csv")
    base = 0 * d.depth
    for column, (_, color) in STAGES.items():
        b.bar(d.depth, d[column], 0.8, bottom=base, color=color)
        base = base + d[column]
    b.axvline(5.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    b.annotate("levels 0–5:\n55% of the time", (5.5, 0.97 * base.max()), xytext=(4, 0), textcoords="offset points", va="top")
    b.set(xlabel="tree level (0 = root)", ylabel="time per tree (ms)", title="(b) Final version by level")
    b.grid(axis="y")

    grid = pd.read_csv(SLIDES / "width_x_node_size.csv").set_index("width")
    top = grid.max().max()
    c.imshow(grid, cmap=LinearSegmentedColormap.from_list("blue", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"]),
             vmin=0, vmax=top, aspect="auto", origin="lower")
    for i in range(len(grid)):
        for j in range(len(grid.columns)):
            v = grid.iloc[i, j]
            if pd.notna(v):
                c.text(j, i, f"{v:.0f}" if v >= 9.95 else f"{v:.1f}" if v >= 0.3 else f"{v:.2f}", ha="center", va="center",
                       fontsize=6.8, color="white" if v > 0.45 * top else INK)
    c.set_xticks(range(len(grid.columns)), [s.replace(">=", "≥").replace("-", "–") for s in grid.columns], rotation=35,
                 ha="right", rotation_mode="anchor")
    c.set_yticks(range(len(grid)), [w.replace(">=", "≥").replace("-", "–") for w in grid.index])
    c.set_xticks([x - 0.5 for x in range(1, len(grid.columns))], minor=True)
    c.set_yticks([y - 0.5 for y in range(1, len(grid))], minor=True)
    c.grid(which="minor", color="white", lw=1.2)
    c.tick_params(which="both", length=0)
    c.spines[:].set_visible(False)
    c.set(xlabel="median node size of the level (samples)", ylabel="nodes in the level", title="(c) Speedup over batched CPU")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, columnspacing=1.2, handlelength=1.1)
    save(fig, "node_level")


def data_figure():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3), layout="constrained")
    ranger, plain, fast = ("ranger", RANGER, "-"), ("first version", DATALEVEL, ":"), ("four optimizations", DATALEVEL, "-")
    split = pd.read_csv(SLIDES / "split_latency.csv").set_index("node_samples")
    forest = pd.read_csv(SLIDES / "forest.csv").set_index("threshold")
    search = pd.read_csv(SLIDES / "split_only.csv").set_index("threshold")
    lines = {"ranger": ("ranger", RANGER, "-"), "ranger_original": ("ranger + data-level, first version", DATALEVEL, ":"),
             "ranger_optimized": ("ranger + data-level, four optimizations", DATALEVEL, "-"),
             "cudatree": ("CudaTree", CUDATREE, "-"),
             "cudatree_optimized": ("CudaTree + data-level, four optimizations", CUDATREE, "--")}
    for ax, table, columns in ((axes[0], split, dict(zip(["ranger", "original", "all", "cudatree"], lines.values()))),
                               (axes[1], forest, lines), (axes[2], search, lines)):
        for column, (label, color, style) in columns.items():
            v = table[column].dropna()
            ax.plot(v.index, v, color=color, ls=style, label=label, mec="white", mew=0.5, ms=3.2,
                    marker="" if column == "ranger" and table is forest else "o")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: thousands(n)))
        ax.set_xticks([5000, 20000, 100000, 500000])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid()
    for ax in (axes[0], axes[2]):
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set(xlabel="node size (samples)", ylabel="time (ms)", title="(a) Search of one node")
    axes[1].set(xlabel="threshold (samples)", ylabel="time (s)", title="(b) Whole forest", ylim=(0, None))
    axes[2].set(xlabel="threshold (samples)", ylabel="time (s)", title="(c) Search above the threshold")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=3, columnspacing=1.4, handlelength=2.2)
    save(fig, "data_level")


def hybrid_figure():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.1), width_ratios=[1, 2], layout="constrained")
    t = pd.read_csv(SLIDES / "threshold.csv")
    for name, label, color in (("cudatree", "CudaTree", CUDATREE), ("hybrid", "hybrid", HYBRID)):
        a.plot(t.threshold, t[name], color=color, **MARK)
        best = t.loc[t[name].idxmin()] if name == "cudatree" else t[t.threshold == 32768].iloc[0]
        a.annotate(f"{label}: {best[name]:.1f} s", (best.threshold, best[name]), xytext=(0, -6), textcoords="offset points",
                   ha="center", va="top")
    a.set_xscale("log", base=2)
    a.set_xticks([2 ** e for e in (9, 11, 13, 15, 17)])
    a.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"$2^{{{round(math.log2(n))}}}$"))
    a.xaxis.set_minor_locator(NullLocator())
    a.set(ylim=(0, None), xlabel="threshold T (samples)", ylabel="training time (s)", title="(a) Threshold, Covertype")
    a.grid(axis="y")

    d = pd.read_csv(SLIDES / "datasets.csv").set_index("dataset")
    names = {"covertype": "Covertype", "poker": "Poker Hand", "pamap2": "PAMAP2", "intrusion": "KDD Cup 99"}
    for i, (method, label, color) in enumerate((("node", "node-level only", NODE), ("data", "data-level only", DATALEVEL),
                                                ("cudatree", "CudaTree", CUDATREE), ("hybrid", "hybrid", HYBRID))):
        v = (d.ranger / d[method] if method != "hybrid" else d.hybrid_speedup).reindex(names)
        x = [j + (i - 1.5) * 0.21 for j in range(len(names))]
        b.bar(x, v, 0.19, color=color, label=label)
        for xx, y in zip(x, v):
            b.annotate(f"{y:.1f}×" if y > 0.095 else f"{y:.2f}×", (xx, y), xytext=(0, 1.5), textcoords="offset points",
                       ha="center", fontsize=6.6)
    b.set_xticks(range(len(names)), names.values())
    b.tick_params(axis="x", length=0, labelcolor=INK)
    b.set(ylabel="speedup over ranger", title="(b) Four data sets, 500k rows", ylim=(0, 33), xlim=(-0.5, 3.65))
    b.grid(axis="y")
    b.legend(loc="upper center", ncol=4, columnspacing=1, handlelength=1, borderaxespad=0.1)
    save(fig, "hybrid")


def ablation_table():
    d = pd.read_csv(SLIDES / "split_latency.csv").set_index("node_samples").loc[[5000, 50000, 100000, 200000, 500000]]
    rows = [("ranger", "ranger"), ("CudaTree", "cudatree"), ("First version", "original"), ("\\quad with workspace reuse", "workspace"),
            ("\\quad with block scan", "blockscan"), ("\\quad with integer ranks", "rank"),
            ("\\quad with block histogram", "histogram"),
            ("All four", "all")]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(d) + r"@{}}", r"\toprule",
             "Node size & " + " & ".join(thousands(n) for n in d.index) + r" \\", r"\midrule"]
    for label, name in rows:
        cells = [f"{x:.2f}" if x < 0.995 else f"{x:.1f}" for x in d[name]]
        if name == "all":
            cells = [rf"\textbf{{{x}}}" for x in cells]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        if name in ("cudatree", "histogram"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "ablation.tex").write_text("\n".join(lines) + "\n")
    print("ablation.tex")


if __name__ == "__main__":
    for folder in (FIGURES, TABLES):
        folder.mkdir(exist_ok=True)
    for draw in (node_figure, data_figure, hybrid_figure, ablation_table):
        draw()
