#!/usr/bin/env python3
"""Draw the report's figures and tables. Usage: python report/make_figures.py

All numbers come from the measurements in results/{hybrid/full,node_level,data_level/team-covertype}/.
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
FIGURES, TABLES = HERE / "figures", HERE / "tables"
RESULTS = HERE.parent / "results"
MEASURED, NODE_LEVEL, DATA_LEVEL = RESULTS / "hybrid/full", RESULTS / "node_level", RESULTS / "data_level/team-covertype"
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


def stages(table, unit):
    """Join the timers that share a colour in the figures. unit is the column suffix, such as "_s"."""
    t = table.fillna(0).rename(columns=lambda name: name.removesuffix(unit))
    t["host_prep"] += t.get("cpu_search", 0)
    t["transfer"] += t["other"]
    return t


def node_searches():
    """Mean time to search one node, in ms: one row per node size, one column per method."""
    t = pd.read_csv(DATA_LEVEL / "ablation-fixed-nodes/comparison.csv").set_index("samples")
    return t.rename(columns={"ranger_shared_ms": "ranger"}).rename(columns=lambda name: name.removesuffix("_cuda_ms"))


def node_figure():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.15), width_ratios=[1.12, 1, 1.12], layout="constrained")
    names = {"native": "ranger", "node-v2-resident": "+ GPU search",
             "gpusort-host": "+ GPU sort", "gpusort-device": "+ GPU partition"}
    table = pd.read_csv(NODE_LEVEL / "exp5_stage_profiling/stage_breakdown.csv")
    table = stages(table[table.rows == 500000], "_s").set_index("variant").reindex(names)
    a.barh(range(1), table.total.iloc[:1], 0.62, color=RANGER)  # no stage timers
    left = 0 * table.total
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

    d = stages(pd.read_csv(NODE_LEVEL / "exp3_level_breakdown/exp3_level_breakdown_500000.csv"), "_ms_per_tree")
    base = 0 * d.depth
    for column, (_, color) in STAGES.items():
        b.bar(d.depth, d[column], 0.8, bottom=base, color=color)
        base = base + d[column]
    b.axvline(5.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    b.annotate(f"levels 0–5:\n{d.share_of_time_pct[:6].sum():.0f}% of the time", (5.5, 0.97 * base.max()), xytext=(4, 0), textcoords="offset points", va="top")
    b.set(xlabel="tree level (0 = root)", ylabel="time per tree (ms)", title="(b) Final version by level")
    b.grid(axis="y")

    v = pd.read_csv(NODE_LEVEL / "exp2_exp4_width_nodesize/exp2_by_node_size.csv")
    c.bar(range(len(v)), v.speedup, 0.7, color="#44546a")  # not a stage colour
    for i, y in enumerate(v.speedup):
        c.annotate(f"{y:.1f}×", (i, y), xytext=(0, 1.5), textcoords="offset points", ha="center", fontsize=6.8)
    c.set_xticks(range(len(v)), [x.replace(">=", "≥").replace("-", "–") for x in v.size_bin], rotation=35, ha="right",
                 rotation_mode="anchor")
    c.tick_params(axis="x", length=0)
    c.set(xlabel="median node size of the level (samples)", ylabel="speedup", title="(c) Speedup over batched CPU", ylim=(0, 15))
    c.grid(axis="y")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, columnspacing=1.2, handlelength=1.1)
    save(fig, "node_level")


def data_figure():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3), layout="constrained")
    split = node_searches()
    runs = pd.read_csv(DATA_LEVEL / "threshold/comparison.csv")
    forest, search = (runs.pivot(index="threshold", columns="method", values=v) for v in ("fit_seconds", "split_seconds"))
    search = search[search > 0]  # CudaTree has no nodes above 400k samples
    lines = {"ranger": ("ranger", RANGER, "-"), "ranger_original": ("ranger + data-level, first version", DATALEVEL, ":"),
             "ranger_optimized": ("ranger + data-level, four optimizations", DATALEVEL, "-"),
             "cudatree": ("CudaTree", CUDATREE, "-"),
             "cudatree_optimized": ("CudaTree + data-level, four optimizations", CUDATREE, "--")}
    for ax, table, columns in ((axes[0], split, dict(zip(["ranger", "original", "all", "cudatree"], lines.values()))),
                               (axes[1], forest, lines), (axes[2], search, lines)):
        for column, (label, color, style) in columns.items():
            v = table[column].dropna()
            ax.plot(v.index, v, color=color, ls=style, label=label, mec="white", mew=0.4, ms=2.8,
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
    sweep = pd.read_csv(MEASURED / "1_threshold_covertype.csv")
    for method, label, color in (("cudatree", "CudaTree", CUDATREE), ("hybrid-api", "hybrid", HYBRID)):
        t = sweep[sweep.method == method]
        a.errorbar(t.threshold, t.total_mean_s, yerr=t.total_sd_s, color=color, capsize=1.5, elinewidth=0.8, **MARK)
        best = t[t.best == "best"].iloc[0]
        a.annotate(f"{label}: {best.total_mean_s:.1f} s", (best.threshold, best.total_mean_s), xytext=(0, -6),
                   textcoords="offset points", ha="center", va="top")
    a.set_xscale("log", base=2)
    a.set_xticks([2 ** e for e in (9, 11, 13, 15, 17)])
    a.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"$2^{{{round(math.log2(n))}}}$"))
    a.xaxis.set_minor_locator(NullLocator())
    a.set(ylim=(0, None), xlabel="threshold T (samples)", ylabel="training time (s)", title="(a) Threshold, Covertype")
    a.grid(axis="y")

    single, both = (pd.read_csv(MEASURED / f).pivot(index="dataset", columns="method", values="total_mean_s")
                    for f in ("3_engines_datasets.csv", "2_datasets.csv"))
    d = both.join(single.drop(columns="hybrid"))
    names = {"covertype": "Covertype", "poker": "Poker Hand", "pamap2": "PAMAP2", "intrusion": "KDD Cup 99"}
    for i, (method, label, color) in enumerate((("node-level only",) * 2 + (NODE,), ("data-level only",) * 2 + (DATALEVEL,),
                                                ("cudatree", "CudaTree", CUDATREE), ("hybrid-api", "hybrid", HYBRID))):
        v = (d.ranger / d[method]).reindex(names)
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
    d = node_searches().loc[[5000, 50000, 100000, 200000, 500000]]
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
