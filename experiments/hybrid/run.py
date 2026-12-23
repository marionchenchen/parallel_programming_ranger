"""Hybrid experiments.

1. threshold: Covertype, sweep the hybrid's T (and CudaTree's own DFS/BFS threshold).
2. datasets:  hybrid vs CudaTree on several datasets, each method with its best threshold from 1.
3. engines:   on every dataset, the hybrid against using only one of its two split searches. All three are
              the same program: T = 0 sends every node to data-level, T = ALL_NODE sends every node to
              node-level. Everything else, including how samples are partitioned, stays the same.
              T = 0 is slow (one GPU call per node), so beyond Covertype it runs only once.
              CudaTree is timed again here. The figure and table of 2 take CudaTree and the hybrid from
              these runs, so that the hybrid has the same times in the figures of 2 and 3.

Every run is a fresh process on one GPU with one host thread. Runs are appended to raw.csv, so an
interrupted batch continues where it stopped. Every hybrid forest must be byte-identical to native
ranger's. CudaTree has its own bootstrap and split rules, so its forest cannot be compared.
"""
import argparse
import csv
import filecmp
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

LABELS = {
    "ranger": "ranger (1 CPU thread)",
    "cudatree": "CudaTree",
    "hybrid-api": "hybrid",
    "hybrid-chunked": "hybrid (built-in chunked)",
}
COLORS = {"cudatree": "#e69f00", "hybrid-api": "#d55e00", "hybrid-chunked": "#009e73"}
TUNED = list(COLORS)
PLOTTED = ["cudatree", "hybrid-api"]  # the tables also hold hybrid-chunked
NAMES = {"covertype": "Covertype", "poker": "Poker Hand", "pamap2": "PAMAP2", "intrusion": "KDD Cup 99"}
# CudaTree's sweep was repeated on a quieter machine (threshold2; a few runs are still slow outliers). Its first sweep, still in raw.csv as
# "threshold", shared the CPU with other users' jobs and was about 6% slower than the runs of 2 and 3.
SWEEP = {"cudatree": "threshold2", "hybrid-api": "threshold", "hybrid-chunked": "threshold"}
ALL_NODE = 10**9  # larger than any node
FIELDS = ["experiment", "dataset", "method", "threshold", "rep", "grow_s", "total_s", "forest_identical"]


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ranger", type=Path, required=True, help="hybrid build's ranger binary")
    p.add_argument("--covertype", type=Path, required=True, help="directory with train_<rows>.csv")
    p.add_argument("--table1", type=Path, required=True, help="directory with <dataset>/rows_<rows>.csv")
    p.add_argument("--cudatree-worker", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=list(NAMES), default=list(NAMES))
    p.add_argument("--rows", type=int, default=500000)
    p.add_argument("--thresholds", type=int, nargs="+",
                   default=[512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144])
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--partition-threshold", type=int, default=2048)
    p.add_argument("--tables-only", action="store_true", help="rebuild tables and plots from raw.csv")
    return p.parse_args()


class Runner:
    def __init__(self, args):
        self.a = args
        self.raw = args.out / "raw.csv"
        self.work = args.out / "work"
        self.work.mkdir(parents=True, exist_ok=True)
        self.done = {tuple(r[f] for f in FIELDS[:5]) for r in read_raw(args)} if self.raw.exists() else set()

    def csv_path(self, dataset):
        a = self.a
        path = (a.covertype / f"train_{a.rows}.csv" if dataset == "covertype"
                else a.table1 / dataset / f"rows_{a.rows}.csv")
        if not path.exists():
            sys.exit(f"Missing data: {path}")
        return path

    def mtry(self, dataset):
        # ceil(sqrt(features)), CudaTree's own default; 8 for Covertype, as in the team's other experiments.
        with self.csv_path(dataset).open() as f:
            return math.ceil(math.sqrt(len(f.readline().split(",")) - 1))

    def ranger(self, dataset, method, threshold):
        a = self.a
        prefix = self.work / f"{dataset}-{method}"
        cmd = [a.ranger, "--file", self.csv_path(dataset), "--depvarname", "label", "--ntree", a.trees,
               "--mtry", self.mtry(dataset), "--minbucket", 1, "--nthreads", 1, "--seed", 42, "--skipoob",
               "--write", "--split-profile", prefix, "--outprefix", prefix]
        if method != "ranger":
            cmd += ["--split-backend", "node-v2", "--split-prepare", "gpusort", "--split-partition", "device",
                    "--split-hybrid-engine", method.split("-")[1], "--split-hybrid-threshold", threshold,
                    "--split-partition-threshold", a.partition_threshold]
        self.call(cmd, prefix)
        with open(f"{prefix}.summary.csv") as f:
            s = next(csv.DictReader(f))
        grow = float(s["grow_ms"]) / 1000
        total = grow + (float(s["index_build_ms"]) + float(s["data_setup_ms"])) / 1000
        forest, reference = Path(f"{prefix}.forest"), self.work / f"{dataset}.reference"
        if method == "ranger":
            forest.replace(reference)
        else:
            same = filecmp.cmp(reference, forest, shallow=False)
            forest.unlink()
            if not same:
                sys.exit(f"MISMATCH: {method} T={threshold} on {dataset} differs from ranger")
        return grow, total, 1

    def cudatree(self, dataset, threshold):
        import numpy as np
        import pandas as pd
        folder = self.work / f"npy-{dataset}"
        if not (folder / "y.npy").exists():
            folder.mkdir(exist_ok=True)
            table = pd.read_csv(self.csv_path(dataset))
            label = table.pop("label").to_numpy()
            np.save(folder / "x.npy", np.ascontiguousarray(table.to_numpy(dtype=np.float32)))
            np.save(folder / "y.npy", np.unique(label, return_inverse=True)[1].astype(np.int32))
        output = self.work / f"{dataset}-cudatree.json"
        self.call([sys.executable, self.a.cudatree_worker, "--method", "gpu", "--rows", self.a.rows,
                   "--trees", self.a.trees, "--mtry", self.mtry(dataset), "--threads", 1, "--seed", 42,
                   "--bfs-threshold", threshold, "--data-dir", folder, "--output", output],
                  self.work / f"{dataset}-cudatree")
        # fit() always contains its own sort and upload, so there is no separate grow time.
        return "", json.loads(output.read_text())["train_seconds"], ""

    @staticmethod
    def call(cmd, prefix):
        with open(f"{prefix}.log", "w") as log:
            code = subprocess.run([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT,
                                  cwd=Path(prefix).parent).returncode
        if code:
            print(Path(f"{prefix}.log").read_text()[-2000:], file=sys.stderr)
            sys.exit(f"FAILED ({code}): {prefix}.log")

    def run(self, experiment, dataset, method, threshold, rep):
        key = (experiment, dataset, method, str(threshold), str(rep))
        if key in self.done and (method != "ranger" or (self.work / f"{dataset}.reference").exists()):
            return
        result = self.cudatree(dataset, threshold) if method == "cudatree" else self.ranger(dataset, method, threshold)
        if key not in self.done:
            new = not self.raw.exists()
            with self.raw.open("a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(FIELDS)
                w.writerow(list(key) + list(result))
            self.done.add(key)
        print(f"{experiment:9} {dataset:9} {method:14} T={threshold:<6} rep {rep}: "
              f"{result[1]:.3f} s incl. setup", flush=True)


def read_raw(args):
    with (args.out / "raw.csv").open() as f:
        return list(csv.DictReader(f))


def summarize(args):
    """(experiment, dataset, method) -> {threshold: (grow (mean, sd), total (mean, sd), runs)}"""
    groups = {}
    for r in read_raw(args):
        group = groups.setdefault((r["experiment"], r["dataset"], r["method"]), {})
        group.setdefault(int(r["threshold"] or 0), []).append(r)

    def stat(rows, field):
        v = [float(r[field]) for r in rows if r[field] != ""]
        return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)

    return {k: {t: (stat(v, "grow_s"), stat(v, "total_s"), len(v)) for t, v in sorted(g.items())}
            for k, g in groups.items()}


def best_thresholds(summary):
    return {m: min(g, key=lambda t: g[t][1][0]) for (e, _, m), g in summary.items() if e == SWEEP.get(m)}


def sweep(summary, best, method):
    """Experiment 1's curve. The best T is chosen from the sweep alone. Its point is then shown with the
    runs of 2 and 3, which have identical settings, so that every figure gives the same time for it."""
    group = dict(summary[(SWEEP[method], "covertype", method)])
    group[best[method]] = dataset_result(summary, best, "covertype", method)[1]
    return group


def source(method):
    """Experiment whose runs give a method's time in the figure and table of experiment 2."""
    return "engines" if method in PLOTTED else "datasets"


def dataset_result(summary, best, dataset, method):
    """(threshold, (grow, total, runs)) for experiment 2"""
    group = summary[(source(method), dataset, method)]
    t = best.get(method, 0)
    return t, group[t]


def engines(best):
    """Experiment 3's bars: name -> (threshold of hybrid-api, color)"""
    return {"data-level only": (0, "#56b4e9"), "node-level only": (ALL_NODE, "#0072b2"),
            "hybrid": (best["hybrid-api"], COLORS["hybrid-api"])}


def report(args):
    summary = summarize(args)
    best = best_thresholds(summary)

    def cells(*values):
        return ["" if x is None else f"{x:.4f}" for x in values]

    with (args.out / "1_threshold_covertype.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "threshold", "runs", "total_mean_s", "total_sd_s", "grow_mean_s", "grow_sd_s", "best"])
        for method in TUNED:
            for t, (grow, total, n) in sweep(summary, best, method).items():
                w.writerow([method, t, n, *cells(*total, *grow), "best" if best[method] == t else ""])
    with (args.out / "2_datasets.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "threshold", "runs", "total_mean_s", "total_sd_s", "grow_mean_s", "grow_sd_s",
                    "speedup_vs_cudatree", "speedup_vs_ranger"])
        for dataset in args.datasets:
            rows = {m: dataset_result(summary, best, dataset, m) for m in LABELS}
            base = [rows[m][1][1][0] for m in ("cudatree", "ranger")]
            for method, (t, (grow, total, n)) in rows.items():
                w.writerow([dataset, method, t or "", n, *cells(*total, *grow, *(b / total[0] for b in base))])
    with (args.out / "3_engines_datasets.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "threshold", "runs", "total_mean_s", "total_sd_s", "grow_mean_s", "grow_sd_s",
                    "hybrid_speedup"])
        for dataset in args.datasets:
            group = summary[("engines", dataset, "hybrid-api")]
            for name, (t, _) in engines(best).items():
                grow, total, n = group[t]
                w.writerow([dataset, name, t, n,
                            *cells(*total, *grow, total[0] / group[best["hybrid-api"]][1][0])])
    plots(args, summary, best)
    for name in ("1_threshold_covertype.csv", "2_datasets.csv", "3_engines_datasets.csv"):
        print(f"\n{name}\n{(args.out / name).read_text()}")


def plots(args, summary, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in PLOTTED:
        group = sweep(summary, best, method)
        ax.errorbar(list(group), [v[1][0] for v in group.values()], yerr=[v[1][1] for v in group.values()],
                    marker="o", capsize=3, color=COLORS[method], label=f"{LABELS[method]}, best T = {best[method]:,}")
        ax.plot(best[method], group[best[method]][1][0], marker="*", ms=16, color=COLORS[method], mec="black", zorder=5)
    ax.set_xscale("log", base=2)
    ax.set_ylim(bottom=0)
    ax.set(xlabel="threshold T (samples per node)", ylabel="training time incl. setup (s)",
           title=f"Covertype, {args.rows:,} rows, {args.trees} trees")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out / "1_threshold_covertype.png", dpi=180)

    # ranger is left to the table: its bar would hide the difference between the GPU methods.
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.4
    for i, method in enumerate(PLOTTED):
        for j, dataset in enumerate(args.datasets):
            _, (_, (mean, sd), _) = dataset_result(summary, best, dataset, method)
            x = j + (i - (len(PLOTTED) - 1) / 2) * (width + 0.02)
            ax.bar(x, mean, width, yerr=sd, capsize=3, color=COLORS[method], label=LABELS[method] if j == 0 else None)
            base = dataset_result(summary, best, dataset, "cudatree")[1][1][0]
            note = "" if method == "cudatree" else f"\n{base / mean:.1f}× faster"
            ax.annotate(f"{mean:.1f} s{note}", (x, mean + sd), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.5)
    ax.set_xticks(range(len(args.datasets)), [NAMES[d] for d in args.datasets])
    ax.set(ylabel="training time incl. setup (s)", title=f"{args.rows:,} rows per dataset, {args.trees} trees")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out / "2_datasets.png", dpi=180)

    fig, ax = plt.subplots(figsize=(7, 5))
    group = summary[("engines", "covertype", "hybrid-api")]
    fastest = group[best["hybrid-api"]][1][0]
    for x, (name, (t, color)) in enumerate(engines(best).items()):
        mean, sd = group[t][1]
        ax.bar(x, mean, 0.6, yerr=sd, capsize=3, color=color)
        note = "" if name == "hybrid" else f"\nhybrid is {mean / fastest:.1f}× faster"
        ax.annotate(f"{mean:.1f} s{note}", (x, mean + sd), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=9)
    ax.set_xticks(range(3), list(engines(best)))
    ax.margins(y=0.12)
    ax.set(ylabel="training time incl. setup (s)", title=f"Covertype, {args.rows:,} rows, {args.trees} trees")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / "3_engines_covertype.png", dpi=180)

    # Log scale: data-level only takes tens to hundreds of times longer than the others.
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.28
    for j, dataset in enumerate(args.datasets):
        group = summary[("engines", dataset, "hybrid-api")]
        fastest = group[best["hybrid-api"]][1][0]
        for i, (name, (t, color)) in enumerate(engines(best).items()):
            mean, sd = group[t][1]
            x = j + (i - 1) * (width + 0.02)
            ax.bar(x, mean, width, yerr=sd or None, capsize=3, color=color, label=name if j == 0 else None)
            note = "" if name == "hybrid" else f"\n({mean / fastest:.1f}×)"
            ax.annotate(f"{mean:.1f} s{note}", (x, mean + sd), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.5)
    ax.set_yscale("log")
    ax.margins(y=0.15)
    ax.set_xticks(range(len(args.datasets)), [NAMES[d] for d in args.datasets])
    ax.set(ylabel="training time incl. setup (s, log scale)",
           title=f"{args.rows:,} rows per dataset, {args.trees} trees   (N×) = time relative to hybrid")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / "3_engines_datasets.png", dpi=180)


def main():
    args = parse()
    for name in ("ranger", "covertype", "table1", "cudatree_worker", "out"):
        setattr(args, name, getattr(args, name).resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.tables_only:
        # A resumed batch must not mix settings.
        config = {k: str(v) for k, v in vars(args).items() if k != "tables_only"}
        config["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        stamp = args.out / "config.json"
        if stamp.exists() and json.loads(stamp.read_text()) != config:
            sys.exit(f"{args.out} holds runs with other settings. Choose a new output directory.")
        stamp.write_text(json.dumps(config, indent=2))

        runner = Runner(args)
        for dataset in {"covertype", *args.datasets}:
            runner.csv_path(dataset)
        # One native run per dataset gives the correctness reference and a rough baseline.
        runner.run("datasets", "covertype", "ranger", "", 1)
        # Repeats are the outer loop, so slow drifts of a shared machine hit every method alike.
        for rep in range(1, args.reps + 1):
            for threshold in args.thresholds:
                for method in TUNED:
                    runner.run(SWEEP[method], "covertype", method, threshold, rep)
        best = best_thresholds(summarize(args))
        print("best thresholds:", best, flush=True)
        for dataset in args.datasets:
            runner.run("datasets", dataset, "ranger", "", 1)
        for rep in range(1, args.reps + 1):
            for dataset in args.datasets:
                for method in TUNED:
                    runner.run("datasets", dataset, method, best[method], rep)
        for rep in range(1, args.reps + 1):
            for dataset in args.datasets:
                for threshold, _ in engines(best).values():
                    if threshold or dataset == "covertype":
                        runner.run("engines", dataset, "hybrid-api", threshold, rep)
                runner.run("engines", dataset, "cudatree", best["cudatree"], rep)
        for dataset in sorted(args.datasets, key="covertype intrusion pamap2 poker".split().index):
            runner.run("engines", dataset, "hybrid-api", 0, 1)  # fewest nodes first
    report(args)


if __name__ == "__main__":
    main()
