"""Measure single-node native ranger CPU and CUDA split latency at selected sizes."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import csv
import json
import math
import os
from gpu_common import ROOT, DATASETS, positive, nonnegative, prepare, run_live, sha

DENSE_SIZES = [128, 256, 512, 768, 1000, 1500, 2000, 2500, 3000, 3500,
               4000, 4500, 5000, 6000, 8000, 10000, 12000, 14000, 16000,
               18000, 20000, 22000, 24000, 26000, 28000, 30000, 35000,
               40000, 50000, 60000, 80000, 100000, 125000, 150000,
               200000, 250000, 300000, 400000, 500000, 581012]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=DATASETS, help="default: covertype")
    source.add_argument("--data", type=Path, help="custom numeric CSV with label column")
    grid = p.add_mutually_exclusive_group()
    grid.add_argument("--sizes", nargs="+", type=positive)
    grid.add_argument("--dense", action="store_true", help="40 sizes with a finer grid around 3K and 10K-30K")
    p.add_argument("--repeats", type=positive, default=11)
    p.add_argument("--warmup", type=positive, default=2)
    p.add_argument("--mtry", type=positive, help="default: floor(sqrt(features))")
    p.add_argument("--seed", type=positive, default=42)
    p.add_argument("--timeout", type=nonnegative, default=0)
    p.add_argument("--binary", type=Path, default=ROOT / "build/data-level/split_benchmark")
    p.add_argument("--output", type=Path, help="new output directory")
    args = p.parse_args()
    args.sizes = args.sizes or (DENSE_SIZES if args.dense else
        [128, 512, 1000, 2000, 3000, 4000, 5000, 10000, 30000, 100000, 300000, 581012])
    if min(args.sizes) < 2:
        p.error("node sizes must be >= 2")
    args.rows = 0
    output = None
    manifest = dict(status="running", cpu_backend="ranger", cpu_baseline="single-thread ranger native findBestSplit (normal SmallQ/LargeQ)",
                    scope="single node split search; not full forest training",
                    sizes=args.sizes, repeats=args.repeats, warmup=args.warmup, seed=args.seed,
                    timing="native ranger findBestSplit vs CUDA split host wall time; warm resident data; alternating order; ranger preprocessing and GPU upload separate; node setup and ranger partition-size verification excluded",
                    sampling="fixed seeded candidate features; nested random sample IDs without replacement; repeated same node")
    try:
        data, output = prepare(args, "node_benchmark")
        command = [str(args.binary), "--cuda", "--data", str(data), "--sizes",
                   *map(str, args.sizes), "--repeats", str(args.repeats), "--warmup", str(args.warmup),
                   "--mtry", str(args.mtry), "--seed", str(args.seed),
                   "--output", str(output / "summary.csv"), "--raw-output", str(output / "runs.csv")]
        command += ["--split-output", str(output / "splits.csv")]
        manifest.update(command=command, data=str(data), data_sha256=sha(data),
                        binary_sha256=sha(args.binary), mtry=args.mtry,
                        ranger_sources_sha256={name: sha(ROOT / "third_party/ranger/src" / name)
                          for name in ("Data.cpp", "Tree.cpp", "TreeClassification.cpp", "utility.cpp")})
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        run = run_live(command, env=os.environ.copy(),
                       log_path=output / "benchmark.log", timeout=args.timeout or None)
        if run.returncode:
            raise RuntimeError(f"benchmark failed ({run.returncode}); see {output / 'benchmark.log'}")
        with (output / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        if [int(r["samples"]) for r in rows] != args.sizes:
            raise RuntimeError("incomplete benchmark sizes")
        for row in rows:
            for key in ("ranger_median_ms", "cuda_median_ms", "speedup"):
                if not math.isfinite(float(row[key])) or float(row[key]) <= 0:
                    raise RuntimeError(f"invalid measurement: {key}")
        with (output / "splits.csv").open() as f:
            splits = list(csv.DictReader(f))
        if [int(r["samples"]) for r in splits] != args.sizes:
            raise RuntimeError("incomplete split verification")
        if any(r["status"] != "passed" or int(r["checked_pairs"]) != args.warmup + args.repeats for r in splits):
            raise RuntimeError("split verification failed or incomplete")
        manifest["split_validation"] = dict(status="passed", nodes=len(splits),
            checked_pairs_per_node=args.warmup + args.repeats, score_relative_tolerance=1e-10,
            fields=["valid", "feature", "threshold", "score", "left_size", "right_size"], output="splits.csv")
        manifest.update(status="passed", cuda_faster_sizes=[int(r["samples"]) for r in rows if float(r["speedup"]) > 1])
        print(f"Output: {output}")
        print(f"PASS: ranger/CUDA splits match at all {len(splits)} node sizes; details: {output / 'splits.csv'}")
        print(f"CUDA faster at measured sizes: {manifest['cuda_faster_sizes']} (native ranger CPU baseline)")
        return 0
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        if output is not None:
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
