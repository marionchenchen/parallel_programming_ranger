"""One mapping against the other: data-level only, node-level only and the hybrid on four datasets.

Data-level only sends every node to the data-level splitter (threshold 0), one GPU call per node.
Node-level only searches and partitions every node in one CUDA block.
Every forest must be byte-identical to ranger's. Runs are appended to raw.csv; a rerun continues.
Run it through run_hybrid_mappings.sh, which sets the environment.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

from run import NAMES, Runner, read_raw


class Mappings(Runner):
    def options(self, method, threshold):
        if method == "node":
            return ["--split-backend", "node-v2", "--split-prepare", "gpusort", "--split-partition", "device"]
        return super().options("ranger" if method == "ranger" else "hybrid-api", threshold)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ranger", type=Path, required=True)
    p.add_argument("--covertype", type=Path, required=True)
    p.add_argument("--table1", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hybrid-threshold", type=int, required=True)
    p.add_argument("--datasets", nargs="+", choices=list(NAMES), default=["intrusion", "covertype", "pamap2", "poker"])
    p.add_argument("--rows", type=int, default=500000)
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--partition-threshold", type=int, default=2048)
    a = p.parse_args()
    for name in ("ranger", "covertype", "table1", "out"):
        setattr(a, name, getattr(a, name).resolve())
    runner = Mappings(a)
    for rep in range(1, a.reps + 1):
        for dataset in a.datasets:
            for method, threshold in (("ranger", ""), ("node", ""), ("hybrid", a.hybrid_threshold), ("data", 0)):
                runner.run("mappings", dataset, method, threshold, rep)
    groups = {}
    for r in read_raw(a):
        groups.setdefault((r["dataset"], r["method"]), []).append(float(r["total_s"]))
    with (a.out / "3_mappings.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "runs", "total_mean_s", "speedup_vs_ranger"])
        for (dataset, method), v in groups.items():
            w.writerow([dataset, method, len(v), f"{statistics.mean(v):.4f}",
                        f"{statistics.mean(groups[(dataset, 'ranger')]) / statistics.mean(v):.4f}"])
    print((a.out / "3_mappings.csv").read_text())


if __name__ == "__main__":
    sys.exit(main())
