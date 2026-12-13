#!/usr/bin/env python3
"""CSV tables for the node-level experiments (no plotting).

usage: tables.py EXPERIMENTS_DIR
Inputs : EXPERIMENTS_DIR/raw/<rows>-100-<label>.{summary,levels,nodes}.csv (run_variants.sh)
         EXPERIMENTS_DIR/raw/cudatree.txt (bench_cudatree.py; optional)
Outputs: one sub-folder per experiment.

Level pairing: the CPU batch run (batch-cpu-fused) and the GPU run grow identical forests, so (tree, depth) names the
same level in both. level_ms covers prepare + search + apply. "width" is the number of nodes searched together in one
level; it follows from the tree shape and is not a parameter.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]).resolve()
RAW = OUT / "raw"
ALL_SIZES = sorted(int(p.name.split("-")[0]) for p in RAW.glob("*-100-native.summary.csv"))
SIZES = [n for n in ALL_SIZES if n >= 50000] or ALL_SIZES  # sizes used by the stage and per-level analyses
STAGES = ["host_prep", "cpu_search", "transfer", "gpu_sort", "kernel", "partition", "apply", "other"]
VARIANTS = ["native", "batch-cpu-fused", "node-v2-resident", "gpusort-host", "gpusort-device"]
GPU = "gpusort-device"  # pure node-level
SIZE_EDGES = [1, 64, 256, 1024, 4096, 16384, 65536, 1 << 30]
SIZE_LABELS = ["<64", "64-255", "256-1k", "1k-4k", "4k-16k", "16k-64k", ">=64k"]
WIDTH_EDGES = [1, 2, 8, 32, 128, 512, 1 << 30]
WIDTH_LABELS = ["1", "2-7", "8-31", "32-127", "128-511", ">=512"]


def path(rows, label, kind):
    return RAW / f"{rows}-100-{label}.{kind}.csv"


def load(rows, label, kind):
    p = path(rows, label, kind)
    return pd.read_csv(p) if p.exists() else None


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


def stages(rows, label):
    """Seconds per pipeline stage of one run; 'other' is the grow time the stage timers do not cover.
    Native Ranger has no stage timers, so only its total is known."""
    grow = grow_seconds(rows, label)
    lv = load(rows, label, "levels")
    if label == "native" or lv is None or lv.empty:
        return {}
    s = lambda c: float(lv[c].sum()) / 1000 if c in lv else 0.0
    out = {"host_prep": s("prepare_ms")}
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


def total_time(folder):
    totals, speedups = [], []
    for rows in ALL_SIZES:
        times = {v: grow_seconds(rows, v) for v in ("native", GPU, "cudatree")}
        times = {v: t for v, t in times.items() if t is not None}
        totals.append({"rows": rows, **{f"{v}_s": t for v, t in times.items()}})
        speedups += [{"rows": rows, "variant": v, "grow_s": t, "native_s": times["native"], "speedup": times["native"] / t}
                     for v, t in times.items() if v != "native"]
    pd.DataFrame(totals).round(3).to_csv(folder / "total_time.csv", index=False)
    pd.DataFrame(speedups).round(3).to_csv(folder / "speedup_vs_native.csv", index=False)


def stage_profiling(folder):
    wide = []
    for rows in SIZES:
        for v in VARIANTS:
            total = grow_seconds(rows, v)
            if total is None:
                continue
            st = stages(rows, v)
            wide.append({"rows": rows, "variant": v, **{f"{k}_s": st.get(k, 0.0) if st else np.nan for k in STAGES},
                         "total_s": total})
    pd.DataFrame(wide).round(3).to_csv(folder / "stage_breakdown.csv", index=False)


def level_records():
    """One row per (rows, tree, depth): level width, node sizes, node-level GPU time and CPU batch time."""
    parts = []
    keys = ["tree", "depth"]
    for rows in SIZES:
        cpu, gpu, nodes = load(rows, "batch-cpu-fused", "levels"), load(rows, GPU, "levels"), load(rows, GPU, "nodes")
        if cpu is None or gpu is None or nodes is None:
            continue
        agg = nodes.groupby(keys).samples.agg(width="size", median_samples="median", max_samples="max",
                                              total_samples="sum").reset_index()
        df = agg.merge(gpu[keys + ["level_ms"]].rename(columns={"level_ms": "gpu_level_ms"}), on=keys)
        df = df.merge(cpu[keys + ["level_ms"]].rename(columns={"level_ms": "cpu_level_ms"}), on=keys)
        df.insert(0, "rows", rows)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["size_bin"] = pd.cut(df.median_samples, SIZE_EDGES, right=False, labels=SIZE_LABELS)
    df["width_bin"] = pd.cut(df.width, WIDTH_EDGES, right=False, labels=WIDTH_LABELS)
    return df


def width_and_node_size(folder):
    d = level_records()
    d.to_csv(folder / "level_records.csv", index=False)

    def grouped(by):
        g = d.groupby(by, observed=True).agg(levels=("gpu_level_ms", "size"), gpu_ms=("gpu_level_ms", "sum"),
                                             cpu_ms=("cpu_level_ms", "sum"), samples=("total_samples", "sum")).reset_index()
        g["speedup"] = g.cpu_ms / g.gpu_ms  # time-weighted
        g["samples_per_ms"] = g.samples / g.gpu_ms
        g["share_of_time_pct"] = 100 * g.gpu_ms / g.gpu_ms.sum()
        return g

    grouped(["width_bin", "size_bin"]).to_csv(folder / "exp4_width_x_node_size.csv", index=False)
    grouped("size_bin").to_csv(folder / "exp2_by_node_size.csv", index=False)


def level_breakdown(folder):
    for rows in SIZES:
        lv, nodes = load(rows, GPU, "levels"), load(rows, GPU, "nodes")
        if lv is None:
            continue
        ntrees = lv.tree.nunique()
        agg = lv.groupby("depth").sum(numeric_only=True)
        cols = {
            "host_prep": agg.prepare_ms,
            "transfer": agg.h2d_ms + agg.d2h_ms,
            "gpu_sort": agg.gpu_sort_ms,
            "kernel": agg.kernel_event_ms,
            "partition": agg.gpu_partition_ms,
            "apply": agg.apply_ms - agg.gpu_partition_ms,
        }
        cols["other"] = (agg.level_ms - sum(cols.values())).clip(lower=0)
        table = pd.DataFrame({f"{k}_ms_per_tree": v / ntrees for k, v in cols.items()})
        table["total_ms_per_tree"] = table.sum(axis=1)
        table["share_of_time_pct"] = 100 * table.total_ms_per_tree / table.total_ms_per_tree.sum()
        per = nodes.groupby("depth").agg(mean_width=("batch_size", "mean"), median_node_samples=("samples", "median"))
        table.join(per).round(3).to_csv(folder / f"exp3_level_breakdown_{rows}.csv")


if __name__ == "__main__":
    for name, step in (("exp0_total_time", total_time), ("exp5_stage_profiling", stage_profiling),
                       ("exp2_exp4_width_nodesize", width_and_node_size), ("exp3_level_breakdown", level_breakdown)):
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        step(folder)
        made = sorted(p.name for p in folder.glob("*.csv"))
        (folder / "tables.log").write_text(f"sizes={ALL_SIZES} detail_sizes={SIZES}\n" + "\n".join(made) + "\n")
        print(f"{name}: {len(made)} CSV files")
