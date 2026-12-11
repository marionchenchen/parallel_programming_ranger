"""Aggregate repeated node benchmarks and export latency/speedup charts.

Uses Matplotlib from PPfinal. Output defaults to the project's plot/ directory.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import csv
import json
import statistics
from collections import defaultdict


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def aggregate(inputs):
    groups = defaultdict(list)
    manifests, raw = [], []
    for round_number, folder in enumerate(inputs, 1):
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest.get("cpu_backend") != "ranger":
            raise ValueError(f"native ranger CPU baseline required: {folder}")
        if manifest["status"] != "passed":
            raise ValueError(f"incomplete benchmark: {folder}")
        if manifests:
            for key in ("cpu_baseline", "data_sha256", "binary_sha256", "sizes", "seed", "mtry", "repeats", "warmup"):
                if manifest[key] != manifests[0][key]:
                    raise ValueError(f"cannot pool different {key}: {folder}")
        manifests.append(manifest)
        cpu_key = "ranger_ms"
        with (folder / "runs.csv").open() as file:
            records = list(csv.DictReader(file))
        if len(records) != len(manifest["sizes"]) * manifest["repeats"]:
            raise ValueError(f"incomplete raw timings: {folder}")
        seen = set()
        for record in records:
            n, repeat = int(record["samples"]), int(record["repeat"])
            if n not in manifest["sizes"] or not 0 <= repeat < manifest["repeats"] or (n, repeat) in seen:
                raise ValueError(f"invalid or duplicate raw timing: {folder}")
            seen.add((n, repeat))
            row = dict(round=round_number, samples=n, repeat=repeat,
                       cuda_ms=float(record["cuda_ms"]))
            row[cpu_key] = float(record[cpu_key])
            if not (0 < row[cpu_key] < float("inf") and 0 < row["cuda_ms"] < float("inf")):
                raise ValueError(f"invalid latency: {folder}")
            raw.append(row)
            groups[n].append(row)
    summary = []
    for n, records in sorted(groups.items()):
        cpu = [r[cpu_key] for r in records]
        cuda = [r["cuda_ms"] for r in records]
        per_round, per_round_mean = [], []
        for number in range(1, len(inputs) + 1):
            selected = [r for r in records if r["round"] == number]
            per_round.append(statistics.median(r[cpu_key] for r in selected) /
                             statistics.median(r["cuda_ms"] for r in selected))
            per_round_mean.append(statistics.mean(r[cpu_key] for r in selected) /
                                  statistics.mean(r["cuda_ms"] for r in selected))
        row = dict(samples=n, measurements=len(records), rounds=len(inputs),
                   cuda_median_ms=statistics.median(cuda),
                   speedup=statistics.median(cpu) / statistics.median(cuda),
                   median_speedup=statistics.median(cpu) / statistics.median(cuda),
                   ranger_mean_ms=statistics.mean(cpu), cuda_mean_ms=statistics.mean(cuda),
                   mean_speedup=statistics.mean(cpu) / statistics.mean(cuda),
                   cpu_p25_ms=percentile(cpu, 0.25), cpu_p75_ms=percentile(cpu, 0.75),
                   cuda_p25_ms=percentile(cuda, 0.25), cuda_p75_ms=percentile(cuda, 0.75),
                   round_speedup_min=min(per_round), round_speedup_max=max(per_round),
                   round_mean_speedup_min=min(per_round_mean), round_mean_speedup_max=max(per_round_mean))
        row[cpu_key.replace("_ms", "_median_ms")] = statistics.median(cpu)
        summary.append(row)
    return manifests, raw, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="benchmark directories to pool")
    parser.add_argument("--output", type=Path, default=ROOT / "results/data_level/figures",
                        help="directory for pooled data and charts (default: project-root/plot)")
    args = parser.parse_args()
    manifests, raw, rows = aggregate(args.inputs)
    cpu_label = "ranger native (1 CPU thread)"
    args.output.mkdir(parents=True, exist_ok=True)
    crossings = [[a["samples"], b["samples"]] for a, b in zip(rows, rows[1:])
                 if (a["speedup"] > 1) != (b["speedup"] > 1)]
    sustained = next((i for i in range(len(rows)) if all(r["speedup"] > 1 for r in rows[i:])), None)
    result = dict(scope=manifests[0]["scope"], cpu_baseline=manifests[0]["cpu_baseline"],
                  cpu_backend="ranger",
                  seed=manifests[0]["seed"], mtry=manifests[0]["mtry"], sizes=len(rows), rounds=len(manifests),
                  repeats_per_round=manifests[0]["repeats"], warmup=manifests[0]["warmup"],
                  data_sha256=manifests[0]["data_sha256"], binary_sha256=manifests[0]["binary_sha256"],
                  inputs=[str(p.resolve()) for p in args.inputs], crossing_intervals=crossings,
                  crossing_statistic="median; descriptive only, not a validated threshold",
                  first_measured_cuda_win=next((r["samples"] for r in rows if r["speedup"] > 1), None),
                  sustained_win_interval=([rows[sustained - 1]["samples"], rows[sustained]["samples"]]
                                           if sustained is not None and sustained > 0 else None),
                  statistics={
                      "median": "median of raw latencies; speedup = ranger median / CUDA median",
                      "mean": "arithmetic mean of raw latencies; speedup = ranger mean / CUDA mean; not mean of paired speedups"},
                  dispersion="both latency rows shade the raw timing 25th-75th percentile, not uncertainty of the mean; speedup shading: per-round ratios for each statistic; no confidence intervals")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(18, 10), layout="constrained")
    grid = fig.add_gridspec(4, 3, height_ratios=(0.06, 1, 0.06, 1))
    axes = [[fig.add_subplot(grid[2 * row + 1, col]) for col in range(3)] for row in range(2)]
    x = [r["samples"] for r in rows]
    colors = ("#2563eb", "#ea580c")
    detail = [r for r in rows if r["samples"] <= 40000]
    zoom_max = max(max(r["cpu_p75_ms"], r["cuda_p75_ms"], r["ranger_mean_ms"], r["cuda_mean_ms"],
                       r["ranger_median_ms"], r["cuda_median_ms"]) for r in (detail or rows)) * 1.18
    for index, (stat, title, speed_color) in enumerate((("median", "Median", "#059669"), ("mean", "Mean", "#7c3aed"))):
        row_heading = fig.add_subplot(grid[2 * index, :])
        row_heading.set_axis_off()
        row_heading.text(0.5, 0.5, title, ha="center", va="center", fontsize=18, fontweight="bold")
        line = axes[index]
        for axis in line[:2]:
            for key, label, color in (("ranger", cpu_label, colors[0]), ("cuda", "CUDA data-level", colors[1])):
                prefix = "cuda" if key == "cuda" else "cpu"
                axis.plot(x, [r[f"{key}_{stat}_ms"] for r in rows], color=color, marker=".", label=label)
                axis.fill_between(x, [r[f"{prefix}_p25_ms"] for r in rows],
                                  [r[f"{prefix}_p75_ms"] for r in rows], color=color, alpha=0.15)
            axis.set_ylabel(f"{title} split latency (ms)")
        line[0].set(xscale="log", yscale="log", title=f"{title} · all node sizes")
        line[0].legend(fontsize=9)
        line[1].set(title=f"{title} · detail up to 40K samples", xlim=(0, 40000), ylim=(0, zoom_max))
        line[2].plot(x, [r[f"{stat}_speedup"] for r in rows], color=speed_color, marker=".")
        if len(manifests) > 1:
            prefix = "round_speedup" if stat == "median" else "round_mean_speedup"
            line[2].fill_between(x, [r[f"{prefix}_min"] for r in rows],
                                 [r[f"{prefix}_max"] for r in rows], color=speed_color, alpha=0.15)
        line[2].axhline(1, color="#475569", linestyle="--", linewidth=1)
        line[2].set(xscale="log", ylabel=f"ranger {stat} / CUDA {stat}", title=f"{title} speedup · above 1 = CUDA faster")
    formatter = FuncFormatter(lambda value, _: f"{value / 1000:g}K" if value >= 1000 else f"{value:g}")
    for axis in (axis for row in axes for axis in row):
        axis.set_xlabel("Samples in one node")
        axis.xaxis.set_major_formatter(formatter)
        axis.grid(True, alpha=0.2)
    fig.suptitle("Covertype · single-node split search\n"
                 f"{cpu_label} | {result['mtry']} candidate features | seed {result['seed']} | "
                 f"{len(rows)} sizes × {len(manifests)} run{'s' if len(manifests) != 1 else ''} × {result['repeats_per_round']} measurements",
                 fontsize=14)
    fig.savefig(args.output / "node_benchmark.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(result, indent=2))
    print(f"Chart: {args.output / 'node_benchmark.png'}")


if __name__ == "__main__":
    main()
