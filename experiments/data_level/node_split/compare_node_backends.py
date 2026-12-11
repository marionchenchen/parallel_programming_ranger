"""Compare two exact CUDA splitters against native ranger using matched nodes."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def aggregate(raw, sizes, rounds):
    """Use one pooled CPU reference for both versions; retain matched ratios."""
    summary = []
    for n in sizes:
        all_at_size = [r for r in raw if int(r["samples"]) == n]
        shared_cpu = statistics.median(float(r["ranger_ms"]) for r in all_at_size)
        row = dict(samples=n, ranger_median_ms=shared_cpu)
        for version in ("original", "optimized"):
            selected = [r for r in raw if r["version"] == version and int(r["samples"]) == n]
            cpu = statistics.median(float(r["ranger_ms"]) for r in selected)
            gpu = statistics.median(float(r["cuda_ms"]) for r in selected)
            ratios = []
            for rnd in range(1, rounds + 1):
                current = [r for r in selected if int(r["round"]) == rnd]
                round_cpu = statistics.median(float(r["ranger_ms"]) for r in all_at_size if int(r["round"]) == rnd)
                ratios.append(round_cpu /
                              statistics.median(float(r["cuda_ms"]) for r in current))
            row.update({f"{version}_ranger_ms": cpu, f"{version}_cuda_ms": gpu,
                        f"{version}_matched_speedup": cpu / gpu,
                        f"{version}_speedup": shared_cpu / gpu,
                        f"{version}_round_speedup_min": min(ratios),
                        f"{version}_round_speedup_max": max(ratios)})
        row["optimized_vs_original"] = row["original_cuda_ms"] / row["optimized_cuda_ms"]
        summary.append(row)
    return summary


def plot(summary, title, path, rounds, repeats, warmup):
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    x = [r["samples"] for r in summary]
    for version, label in (("original", "Original data-level"), ("optimized", "Optimized data-level")):
        axes[0].plot(x, [r[f"{version}_cuda_ms"] for r in summary], ".-", label=label)
        line, = axes[1].plot(x, [r[f"{version}_speedup"] for r in summary], ".-", label=label)
        axes[1].fill_between(x, [r[f"{version}_round_speedup_min"] for r in summary],
                             [r[f"{version}_round_speedup_max"] for r in summary],
                             color=line.get_color(), alpha=0.12)
    cpu = [r["ranger_median_ms"] for r in summary]
    axes[0].plot(x, cpu, ".--", color="gray", label="ranger (pooled reference)")
    axes[0].set(xscale="log", yscale="log", xlabel="Node samples", ylabel="Median split latency (ms)")
    axes[1].axhline(1, color="gray", linestyle="--")
    axes[1].set(xscale="log", yscale="log", xlabel="Node samples", ylabel="Speedup vs shared ranger median")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle(f"{title}: {rounds} rounds × {repeats} repeats; {warmup} warmups\n"
                 "Shading: range of per-round median speedups (not a confidence interval)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summarize_existing(folder, title):
    """Regenerate statistics/plots from completed runs, without running kernels."""
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "passed":
        raise ValueError("only completed experiments can be summarized")
    summary = aggregate(read_csv(folder / "runs.csv"), manifest["sizes"], manifest["rounds"])
    with (folder / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    plot(summary, title, folder / "comparison.png", manifest["rounds"], manifest["repeats"], manifest["warmup"])
    manifest["statistics"] = STATISTICS
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


STATISTICS = "pooled ranger median shared by both versions / each version's pooled CUDA median; matched ratios retained separately"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--optimized", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--title", help="plot title; default: input filename")
    p.add_argument("--sizes", type=int, nargs="+", required=True)
    p.add_argument("--mtry", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=31)
    p.add_argument("--warmup", type=int, default=5)
    a = p.parse_args()
    if min(a.sizes) < 2 or min(a.rounds, a.repeats, a.warmup, a.mtry, a.seed) < 1:
        p.error("sizes must be >= 2; counts and seed must be positive")
    if len(set(a.sizes)) != len(a.sizes):
        p.error("duplicate sizes")
    a.output.mkdir(parents=True, exist_ok=False)
    binaries = {"original": a.original.resolve(), "optimized": a.optimized.resolve()}
    manifest = dict(status="running", data=str(a.data.resolve()), data_sha256=sha(a.data),
                    binaries={k: dict(path=str(v), sha256=sha(v)) for k, v in binaries.items()},
                    sizes=a.sizes, mtry=a.mtry, seed=a.seed, rounds=a.rounds,
                    repeats=a.repeats, warmup=a.warmup,
                    scope="single-node exact split; native single-thread ranger; warm resident data",
                    timing="host wall time; initialization/upload/rank preprocessing excluded",
                    ordering="alternate version order by round; alternate CPU/GPU order within each run",
                    statistics=STATISTICS)
    manifest_path = a.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    raw, signatures, initialization = [], {}, []
    try:
        for round_number in range(a.rounds):
            order = ["original", "optimized"] if round_number % 2 == 0 else ["optimized", "original"]
            for version in order:
                folder = a.output / f"round_{round_number + 1:02d}_{version}"
                folder.mkdir()
                command = [str(binaries[version]), "--cuda", "--data", str(a.data.resolve()),
                           "--sizes", *map(str, a.sizes), "--mtry", str(a.mtry), "--seed", str(a.seed),
                           "--repeats", str(a.repeats), "--warmup", str(a.warmup),
                           "--output", str(folder / "summary.csv"),
                           "--raw-output", str(folder / "runs.csv"),
                           "--split-output", str(folder / "splits.csv")]
                print(f"Round {round_number + 1}/{a.rounds}: {version}", flush=True)
                (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n")
                with (folder / "benchmark.log").open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                splits = read_csv(folder / "splits.csv")
                if [int(r["samples"]) for r in splits] != a.sizes:
                    raise ValueError("incomplete split verification")
                for row in splits:
                    n = int(row["samples"])
                    if row["status"] != "passed" or int(row["checked_pairs"]) != a.repeats + a.warmup:
                        raise ValueError("split validation failed")
                    signature = [row[k] for k in ("cuda_valid", "cuda_feature", "cuda_threshold",
                                                  "cuda_left_size", "cuda_right_size")]
                    if n in signatures and signatures[n] != signature:
                        raise ValueError(f"versions produced different splits at n={n}")
                    signatures[n] = signature
                runs = read_csv(folder / "runs.csv")
                expected = {(n, r) for n in a.sizes for r in range(a.repeats)}
                observed = {(int(r["samples"]), int(r["repeat"])) for r in runs}
                if observed != expected or len(runs) != len(expected):
                    raise ValueError("incomplete or duplicate measurements")
                for row in runs:
                    for key in ("ranger_ms", "cuda_ms"):
                        if not 0 < float(row[key]) < math.inf:
                            raise ValueError("invalid latency")
                    raw.append(dict(version=version, round=round_number + 1, **row))
                row = read_csv(folder / "summary.csv")[0]
                initialization.append(dict(version=version, round=round_number + 1,
                                           upload_ms=float(row["upload_ms"]),
                                           rank_prepare_ms=float(row.get("rank_prepare_ms") or 0)))
        summary = aggregate(raw, a.sizes, a.rounds)
        for filename, rows in (("comparison.csv", summary), ("runs.csv", raw),
                               ("initialization.csv", initialization)):
            with (a.output / filename).open("w", newline="") as file:
                writer = csv.DictWriter(file, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        plot(summary, a.title or a.data.stem, a.output / "comparison.png", a.rounds, a.repeats, a.warmup)
        for version, binary in binaries.items():
            if sha(binary) != manifest["binaries"][version]["sha256"]:
                raise ValueError("binary changed during measurements")
        if sha(a.data) != manifest["data_sha256"]:
            raise ValueError("dataset changed during measurements")
        manifest.update(status="passed", split_validation="all versions/rounds match ranger",
                        measured_pairs=len(raw), checked_pairs=len(a.sizes) * a.rounds * 2 * (a.repeats + a.warmup))
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PASS: {a.output}", flush=True)


if __name__ == "__main__":
    main()
