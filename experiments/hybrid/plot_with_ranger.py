"""Figure 2 with native ranger (one CPU thread) added. Reads results/hybrid/full/2_datasets.csv from run.py."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

results = Path(__file__).resolve().parents[2] / "results"
NAMES = {"covertype": "Covertype", "poker": "Poker Hand", "pamap2": "PAMAP2", "intrusion": "KDD Cup 99"}
BARS = {"ranger": ("ranger", "#8c8c8c"), "cudatree": ("CudaTree", "#e69f00"),
        "hybrid-api": ("hybrid", "#d55e00")}

time = {}
for r in csv.DictReader((results / "hybrid/full/2_datasets.csv").open()):
    time[r["dataset"], r["method"]] = float(r["total_mean_s"])

fig, ax = plt.subplots(figsize=(11, 5.5))
width = 0.28
for j, d in enumerate(NAMES):
    for i, (m, (label, color)) in enumerate(BARS.items()):
        t, x = time[d, m], j + (i - 1) * (width + 0.015)
        ax.bar(x, t, width, color=color, label=label if j == 0 else None)
        note = "" if m == "hybrid-api" else f"\n({t / time[d, 'hybrid-api']:.1f}×)"
        ax.annotate(f"{t:.1f} s{note}", (x, t), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
        print(d, m, round(t, 2), round(t / time[d, "hybrid-api"], 2))
ax.set_yscale("log")
ax.set_ylim(1, 2500)
ax.set_xticks(range(len(NAMES)), NAMES.values())
ax.set(ylabel="training time incl. setup (s, log scale)",
       title="500,000 rows per dataset, 100 trees   (N×) = time relative to hybrid")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=9, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
fig.tight_layout()
fig.savefig(results / "figures/hybrid_level/2_datasets_with_ranger.png", dpi=180)
