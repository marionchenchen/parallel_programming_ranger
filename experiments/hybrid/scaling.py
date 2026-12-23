"""Supplementary hybrid experiments on Covertype.

1. sizes:   ranger, node-level only, hybrid and CudaTree from 1,000 to 500,000 training rows.
2. steps:   what each data-level part adds to the node-level version (search, then partition).
3. threads: ranger's own tree-level CPU threads, the stronger CPU baseline.
4. full:    every method of the project on one file: all 581,012 rows in their original order, mtry=7.
            This is the data-level experiments' setup. Neighbouring rows of that file are alike, which makes
            the CPU baseline much faster than on the shuffled samples of 1-3 (better cache locality).

usage: scaling.py --hybrid-threshold T --cudatree-threshold T [--reps N] [--sizes N ...] [--threads N ...]
Run it through run_hybrid_scaling.sh, which sets the environment. Every ranger-family forest must be
byte-identical to native ranger's with one thread. Runs are appended to raw.csv; a rerun continues.
"""
import argparse
import csv
import filecmp
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

FIELDS = ["experiment", "rows", "method", "threads", "rep", "grow_s", "total_s"]
DEVICE = ["--split-backend", "node-v2", "--split-prepare", "gpusort", "--split-partition", "device"]


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ranger", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="directory with train_<rows>.csv")
    p.add_argument("--full-csv", type=Path, required=True, help="data/table1/covertype/rows_581012.csv")
    p.add_argument("--data-level", type=Path, required=True, help="pp_ranger_cli with the four optimizations")
    p.add_argument("--data-level-threshold", type=int, default=5000)
    p.add_argument("--cudatree-worker", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hybrid-threshold", type=int, required=True)
    p.add_argument("--cudatree-threshold", type=int, required=True)
    p.add_argument("--partition-threshold", type=int, default=2048)
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 10000, 50000, 100000, 500000])
    p.add_argument("--threads", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--reps", type=int, default=3)
    return p.parse_args()


def call(cmd, log, **env):
    with open(log, "w") as f:
        code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=Path(log).parent,
                              env={**os.environ, **env}).returncode
    if code:
        sys.exit(f"FAILED ({code}): {log}\n{Path(log).read_text()[-2000:]}")


def source(a, rows):
    """Training file and mtry of a row count; "full" is the complete data set in its original order."""
    return (a.full_csv, 7) if rows == "full" else (a.data / f"train_{rows}.csv", 8)


def ranger(a, work, rows, method, threads, options):
    prefix = work / f"{rows}-{method}-{threads}"
    csv_file, mtry = source(a, rows)
    call([a.ranger, "--file", csv_file, "--depvarname", "label", "--ntree", a.trees, "--mtry", mtry,
          "--minbucket", 1, "--nthreads", threads, "--seed", 42, "--skipoob", "--write", "--split-profile", prefix,
          "--outprefix", prefix, *options], f"{prefix}.log")
    with open(f"{prefix}.summary.csv") as f:
        s = next(csv.DictReader(f))
    grow = float(s["grow_ms"]) / 1000
    forest, reference = Path(f"{prefix}.forest"), work / f"{rows}.reference"
    if not reference.exists():
        if method != "ranger" or threads != 1:
            sys.exit(f"No reference forest for {rows} rows")
        forest.replace(reference)
    else:
        if not filecmp.cmp(reference, forest, shallow=False):
            sys.exit(f"MISMATCH: {rows} rows, {method}, {threads} threads differs from ranger")
        forest.unlink()
    return grow, grow + (float(s["index_build_ms"] or 0) + float(s["data_setup_ms"] or 0)) / 1000


def data_level(a, work, rows):
    """ranger grows the tree depth-first and calls the data-level splitter for nodes above the threshold."""
    prefix = work / f"{rows}-data"
    csv_file, mtry = source(a, rows)
    call([a.data_level, "--file", csv_file, "--depvarname", "label", "--ntree", a.trees, "--mtry", mtry, "--seed", 42,
          "--nthreads", 1, "--minbucket", 1, "--targetpartitionsize", 1, "--skipoob", "--outprefix", prefix],
         f"{prefix}.log", PP_RF_BACKEND="cuda", PP_RF_TRAVERSAL="dfs", PP_RF_PROGRESS="0", PP_RF_GPU_PREPARE="0",
         PP_RF_SERIAL_NODE_CACHE="1", PP_RF_CUDA_THRESHOLD=str(a.data_level_threshold))
    line = next(x for x in Path(f"{prefix}.log").read_text().splitlines() if x.startswith("PP_METRICS "))
    m = json.loads(line.removeprefix("PP_METRICS "))
    return m["grow_ms"] / 1000, (m["grow_ms"] + m["rank_prepare_ms"] + m["upload_ms"]) / 1000


def cudatree(a, work, rows):
    import numpy as np
    import pandas as pd
    folder = work / f"npy-{rows}"
    if not (folder / "y.npy").exists():
        folder.mkdir(exist_ok=True)
        table = pd.read_csv(source(a, rows)[0])
        label = table.pop("label").to_numpy()
        np.save(folder / "x.npy", np.ascontiguousarray(table.to_numpy(dtype=np.float32)))
        np.save(folder / "y.npy", np.unique(label, return_inverse=True)[1].astype(np.int32))
    output = work / f"{rows}-cudatree.json"
    samples = len(np.load(folder / "y.npy", mmap_mode="r"))
    call([sys.executable, a.cudatree_worker, "--method", "gpu", "--rows", samples, "--trees", a.trees,
          "--mtry", source(a, rows)[1],
          "--threads", 1, "--seed", 42, "--bfs-threshold", a.cudatree_threshold, "--data-dir", folder,
          "--output", output], work / f"{rows}-cudatree.log")
    return "", json.loads(output.read_text())["train_seconds"]


def main():
    a = parse()
    for name in ("ranger", "data", "cudatree_worker", "out", "full_csv", "data_level"):
        setattr(a, name, getattr(a, name).resolve())
    work = a.out / "work"
    work.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) for k, v in vars(a).items()}
    stamp = a.out / "config.json"
    if stamp.exists() and json.loads(stamp.read_text()) != config:
        sys.exit(f"{a.out} holds runs with other settings. Choose a new output directory.")
    stamp.write_text(json.dumps(config, indent=2))
    raw = a.out / "raw.csv"
    done = set()
    if raw.exists():
        with raw.open() as f:
            done = {tuple(r[k] for k in FIELDS[:5]) for r in csv.DictReader(f)}

    search = ["--split-hybrid-threshold", a.hybrid_threshold]
    partition = ["--split-partition-threshold", a.partition_threshold]
    options = {"ranger": [], "node": DEVICE, "node+search": DEVICE + search, "node+partition": DEVICE + partition,
               "hybrid": DEVICE + search + partition}

    def run(experiment, rows, method, threads, rep):
        key = (experiment, str(rows), method, str(threads), str(rep))
        if key in done and (work / f"{rows}.reference").exists():
            return
        other = {"cudatree": cudatree, "data": data_level}.get(method)
        result = other(a, work, rows) if other else ranger(a, work, rows, method, threads, options[method])
        if key not in done:
            new = not raw.exists()
            with raw.open("a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(FIELDS)
                w.writerow(list(key) + list(result))
            done.add(key)
        print(f"{experiment:8} {rows:>7} {method:15} threads {threads} rep {rep}: {result[1]:.3f} s", flush=True)

    largest = max(a.sizes)
    # Repeats are the outer loop, so slow drifts of the machine hit every method alike.
    for rep in range(1, a.reps + 1):
        for rows in a.sizes:
            for method in ("ranger", "node", "hybrid", "cudatree"):
                run("sizes", rows, method, 1, rep)
        for method in ("node", "node+search", "node+partition", "hybrid"):
            run("steps", largest, method, 1, rep)
        for threads in a.threads:
            run("threads", largest, "ranger", threads, rep)
        for method in ("ranger", "data", "node", "hybrid", "cudatree"):
            run("full", "full", method, 1, rep)
        run("full", "full", "ranger", max(a.threads), rep)

    groups = {}
    with raw.open() as f:
        for r in csv.DictReader(f):
            groups.setdefault((r["experiment"], r["rows"], r["method"], int(r["threads"])), []).append(float(r["total_s"]))
    with (a.out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "rows", "method", "threads", "runs", "total_mean_s", "total_sd_s", "speedup_vs_ranger1"])
        for (experiment, rows, method, threads), v in groups.items():
            base = groups[("full" if rows == "full" else "sizes", rows, "ranger", 1)]
            w.writerow([experiment, rows, method, threads, len(v), f"{statistics.mean(v):.4f}",
                        f"{statistics.stdev(v) if len(v) > 1 else 0:.4f}", f"{statistics.mean(base) / statistics.mean(v):.4f}"])
    print((a.out / "summary.csv").read_text())


if __name__ == "__main__":
    main()
