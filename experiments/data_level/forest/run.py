"""Reproducible forest equivalence + timings. Stdlib only; no silent GPU fallback."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess

p = argparse.ArgumentParser()
p.add_argument("--binary", type=Path, required=True)
p.add_argument("--output", type=Path, default=Path("results/data_level/forest"))
p.add_argument("--quick", action="store_true")
p.add_argument("--cuda", action="store_true", help="Require real CUDA; any failure fails the experiment")
p.add_argument("--data", type=Path, help="ranger table with header, target column named label")
p.add_argument("--rows", type=int, default=4096)
p.add_argument("--trees", type=int, default=20)
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--mtry", type=int, default=4)
p.add_argument("--profile", action="store_true", help="Synchronized stage breakdown; do not use for headline timings")
a = p.parse_args()
a.binary = a.binary.resolve()
a.output = a.output.resolve()
a.output.mkdir(parents=True, exist_ok=True)
(a.output / "manifest.json").write_text(json.dumps({"status": "incomplete", "command": sys.argv,
    "cuda_requested": a.cuda}, indent=2) + "\n")
(a.output / "runs.json").write_text("[]\n")
if (a.output / "runs.csv").exists():
    (a.output / "runs.csv").unlink()
if a.quick:
    a.rows, a.trees, a.repeats, a.mtry = 257, 3, 1, 3
data = a.data.resolve() if a.data else a.output / "synthetic.csv"
if not a.data:
    rng = random.Random(20261204)
    with data.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([f"x{i}" for i in range(8)] + ["label"])
        for _ in range(a.rows):
            x = [rng.randrange(31) for _ in range(8)]
            w.writerow(x + [int(x[0] + x[1] > 30) + int(x[2] > 15)])
with data.open("rb") as f:
    if b"\r" in f.readline():
        raise ValueError("ranger requires LF headers; convert the input file from CRLF to LF")
with data.open(newline="") as f:
    header = next(csv.reader(f))
    if header.count("label") != 1 or not 0 < a.mtry < len(header):
        raise ValueError("expected exactly one label column and mtry within feature count")
backends = ["ranger", "cpu"] + (["cuda"] if a.cuda else [])
records = []
# Same traversal is crucial: BFS/DFS consume the random feature draws in
# different orders, even with the same seed. Compare exact forests within each.
for traversal in ["bfs", "dfs"]:
    for seed in ([17, 42] if a.quick else [17, 42, 2026]):
        # Keep ranger's default minbucket=1. Its nondefault scalar minbucket
        # path skips class-count accumulation before the first legal split;
        # matching that behavior would copy a bug into the CUDA implementation.
        for maxdepth in ([3, 10] if a.quick else [6, 10]):
            leaf = 1
            expected = None
            for backend in backends:
                for repeat in range(a.repeats):
                    prefix = a.output / f"{traversal}_{seed}_depth{maxdepth}_{backend}_{repeat}"
                    cmd = [str(a.binary), "--file", str(data), "--depvarname", "label",
                           "--ntree", str(a.trees), "--mtry", str(a.mtry), "--nthreads", "1",
                           "--seed", str(seed), "--minbucket", str(leaf), "--maxdepth", str(maxdepth),
                           "--write", "--outprefix", str(prefix)]
                    env = dict(os.environ, PP_RF_BACKEND=backend, PP_RF_TRAVERSAL=traversal,
                               PP_RF_PROFILE="1" if a.profile else "0")
                    run = subprocess.run(cmd, env=env, text=True, capture_output=True)
                    prefix.with_suffix(".stdout").write_text(run.stdout + run.stderr)
                    if run.returncode:
                        raise RuntimeError(f"{backend} failed ({run.returncode}): {run.stderr}")
                    metrics = next((json.loads(line[len("PP_METRICS "):])
                                    for line in run.stdout.splitlines() if line.startswith("PP_METRICS ")), None)
                    if metrics is None:
                        raise RuntimeError("missing timing metrics")
                    model = prefix.with_suffix(".forest").read_bytes()
                    confusion = prefix.with_suffix(".confusion").read_bytes()
                    signature = (model, confusion)
                    if expected is None:
                        expected = signature
                    if signature != expected:
                        raise RuntimeError(f"forest/OOB mismatch: {prefix}")
                    error = float(confusion.decode().splitlines()[0].rsplit(":", 1)[1])
                    record = dict(metrics, seed=seed, min_leaf=leaf, maxdepth=maxdepth, repeat=repeat,
                                  oob_error=error, trees=a.trees, mtry=a.mtry,
                                  profile=a.profile, model_sha256=hashlib.sha256(model).hexdigest())
                    records.append(record)
                    print(f"PASS {prefix.name}: grow={metrics['grow_ms']:.3f}ms OOB={error}", flush=True)
                    (a.output / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
with (a.output / "runs.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, list(records[0]))
    w.writeheader()
    w.writerows(records)
manifest = {"command": sys.argv, "cuda_requested": a.cuda, "data": str(data),
            "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            "binary_sha256": hashlib.sha256(a.binary.read_bytes()).hexdigest(),
            "comparisons": len(records), "status": "passed", "profile": a.profile}
(a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"PASS {len(records)} runs: exact serialized forests + OOB confusion matrices match ranger.")
