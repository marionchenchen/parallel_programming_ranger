"""Append validated native CudaTree times without changing the PP reference."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import json
import shutil
import statistics

from benchmark_node_ablation import plot, write_csv
from compare_node_backends import read_csv, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--cudatree", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    base = json.loads((a.base / "manifest.json").read_text())
    ct = json.loads((a.cudatree / "manifest.json").read_text())
    if base["status"] != "passed" or ct["status"] != "passed":
        p.error("both experiments must have completed and passed validation")
    for key in ["data_sha256", "sizes", "rounds", "warmup", "mtry", "seed"]:
        if base[key] != ct[key]:
            p.error(f"incompatible experiments: {key}")
    expected_features = [int(s) for s in base["candidate_features"].split("candidate feature IDs=")[1].split()]
    if ct["candidate_features"] != expected_features:
        p.error("different features")
    raw = read_csv(a.cudatree / "runs.csv")
    rows = read_csv(a.base / "comparison.csv")
    for row in rows:
        selected = [r for r in raw if r["samples"] == row["samples"]]
        if len(selected) != 3 or {int(r["round"]) for r in selected} != {1, 2, 3}:
            p.error("missing or duplicate CudaTree observations")
        values = [float(r["cuda_ms"]) for r in selected]
        mean = statistics.mean(values)
        row.update(cudatree_cuda_ms=mean, cudatree_cuda_std_ms=statistics.stdev(values),
                   cudatree_cuda_min_ms=min(values), cudatree_cuda_max_ms=max(values),
                   cudatree_speedup_vs_ranger=float(row["ranger_shared_ms"]) / mean,
                   cudatree_speedup_vs_original=float(row["original_cuda_ms"]) / mean)
    a.output.mkdir(parents=True, exist_ok=False)
    variants = dict(base["variants"], cudatree=None)
    write_csv(a.output / "comparison.csv", rows)
    shutil.copy2(a.base / "runs.csv", a.output / "pp_runs.csv")
    shutil.copy2(a.cudatree / "runs.csv", a.output / "cudatree_runs.csv")
    # Plot expects numeric fields; keep CSV's original values verbatim above.
    numeric = [{k: float(v) for k, v in row.items()} for row in rows]
    plot(numeric, a.output, base["warmup"], 3, variants=variants,
         note=f"{len(base['variants'])} previous configurations reused; CudaTree measured separately. Shared ranger reference unchanged.")
    manifest = dict(status="passed", variants=variants, pp_base=str(a.base.resolve()), cudatree_base=str(a.cudatree.resolve()),
                    base_summary_sha256=sha(a.base / "comparison.csv"), cudatree_runs_sha256=sha(a.cudatree / "runs.csv"),
                    pp_curves_unchanged=True, data_sha256=base["data_sha256"], rounds=3, sizes=base["sizes"],
                    cudatree_scope=ct["scope"], cudatree_timing=ct["timing"], cudatree_excluded=ct["excluded"],
                    cudatree_validation=ct["validation"], statistics="shared original ranger mean / three-round mean latency")
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
