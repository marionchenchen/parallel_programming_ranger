"""Six-way independent CUDA ablation with arithmetic means across rounds."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import csv
from datetime import datetime
import json
import math
import os
import random
import shutil
import statistics
import subprocess
from zoneinfo import ZoneInfo

from compare_node_backends import read_csv, sha


SIZES = list(range(5000, 100001, 5000)) + [200000, 300000, 400000, 500000]
# workspace, block scan, rank, block histogram; these are not cumulative.
VARIANTS = {
    "original": (0, 0, 0, 0), "workspace": (1, 0, 0, 0),
    "blockscan": (0, 1, 0, 0), "rank": (0, 0, 1, 0),
    "histogram": (0, 0, 0, 1), "all": (1, 1, 1, 1),
}
LABELS = {
    "all_pinned": "All four + pinned H2D",
    "all_gpu_validation": "All four + GPU ID validation",
    "all_plan_cache": "All four + cached CUB plans",
    "gpu_prepare_host": "All four + GPU preparation (host IDs)",
    "all_feature_parallel": "All four + parallel features",
    "original": "Original data-level", "workspace": "1: Reuse workspace",
    "blockscan": "2: Block scan + score", "rank": "3: Integer ranks",
    "histogram": "4: Block histogram", "all": "All four optimizations",
    "workspace_blockscan": "1+2: Workspace + block scan",
    "workspace_blockscan_rank": "1+2+3: Workspace + scan + rank",
    "workspace_blockscan_histogram": "1+2+4: Workspace + scan + histogram",
    "workspace_rank_histogram": "1+3+4: Workspace + rank + histogram",
    "workspace_rank": "1+3: Workspace + rank",
    "workspace_histogram": "1+4: Workspace + histogram",
    "cudatree": "CudaTree",
}


def summarize(records, sizes, rounds=1, variants=None, reference_records=None):
    """Divide mean CPU latency by mean GPU latency; never average speedup ratios."""
    names = tuple(VARIANTS if variants is None else variants)
    result = []
    expected = {(name, rnd) for name in names for rnd in range(1, rounds + 1)}
    for n in sizes:
        selected = [r for r in records if int(r["samples"]) == n]
        keys = {(r["variant"], int(r.get("round", 1))) for r in selected}
        if len(selected) != len(expected) or keys != expected:
            raise ValueError(f"missing or duplicate variant/round at n={n}")
        reference = selected if reference_records is None else [r for r in reference_records if int(r["samples"]) == n]
        if not reference:
            raise ValueError(f"missing ranger reference at n={n}")
        cpu = statistics.mean(float(r["ranger_ms"]) for r in reference)
        row = dict(samples=n, rounds=rounds, ranger_shared_ms=cpu)
        gpu_means = {}
        for name in names:
            current = [r for r in selected if r["variant"] == name]
            gpu = [float(r["cuda_ms"]) for r in current]
            own_cpu = [float(r["ranger_ms"]) for r in current]
            gpu_means[name] = statistics.mean(gpu)
            mean_cpu = statistics.mean(own_cpu)
            row.update({f"{name}_cuda_ms": gpu_means[name], f"{name}_ranger_ms": mean_cpu,
                        f"{name}_cuda_std_ms": statistics.stdev(gpu) if rounds > 1 else 0,
                        f"{name}_ranger_std_ms": statistics.stdev(own_cpu) if rounds > 1 else 0,
                        f"{name}_cuda_min_ms": min(gpu), f"{name}_cuda_max_ms": max(gpu),
                        f"{name}_speedup_vs_ranger": cpu / gpu_means[name],
                        f"{name}_matched_speedup": mean_cpu / gpu_means[name]})
        for name in names:
            row[f"{name}_speedup_vs_original"] = gpu_means["original"] / gpu_means[name]
        result.append(row)
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, output, warmup=0, rounds=1, variants=None, note=None, *,
         subtitle=None, panel_titles=None, fixed_x_range=False, full_limit=500000,
         fixed_points=()):
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    names = tuple(VARIANTS if variants is None else variants)
    colors = dict(zip(VARIANTS, ["#444444", "#2563eb", "#f59e0b", "#16a34a", "#9333ea", "#dc2626"]))
    colors["workspace_blockscan"] = "#0891b2"
    colors.update(workspace_blockscan_rank="#a16207", workspace_blockscan_histogram="#ec4899", workspace_rank_histogram="#64748b")
    colors.update(all_pinned="#d946ef", all_gpu_validation="#4d7c0f", all_plan_cache="#0c4a6e", gpu_prepare_host="#1e3a8a", all_feature_parallel="#006400", workspace_rank="#84cc16", workspace_histogram="#c2410c", cudatree="#000000")
    styles = {"original": "--", "workspace_blockscan": "-.", "workspace_blockscan_rank": "--",
              "workspace_blockscan_histogram": ":", "workspace_rank_histogram": "-."}
    for metric, filename, ylabel in [
        ("speedup_vs_ranger", "speedup.png", "Speedup: mean ranger / mean CUDA"),
        ("cuda_ms", "latency.png", "Mean split latency (ms, log scale)"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(18, 7.5) if len(names) > 10 else (16, 6))
        titles = panel_titles or ("5k–100k (step 5k)", "Full range including 200k–500k")
        for axis, limit, title in zip(axes, [100000, full_limit], titles):
            current = [r for r in rows if r["samples"] <= limit]
            x = [r["samples"] / 1000 for r in current]
            sampled = [r for r in fixed_points if r["samples"] <= limit]
            sampled_x = [r["samples"] / 1000 for r in sampled]
            for name in names:
                axis.plot(x, [r[f"{name}_{metric}"] for r in current],
                          marker="D" if name == "all_feature_parallel" else "^" if name in {"workspace_blockscan_rank", "workspace_blockscan_histogram", "workspace_rank_histogram"} else "o",
                          markersize=4, color=colors[name],
                          linewidth=2.4 if name in {"all", "all_feature_parallel"} else 1.5,
                          linestyle=styles.get(name, "-"), label=LABELS[name])
                if sampled:
                    axis.plot(sampled_x, [r[f"{name}_{metric}"] for r in sampled],
                              linestyle="none", marker="D", markersize=5,
                              markerfacecolor="none", color=colors[name])
            if metric == "cuda_ms":
                axis.plot(x, [r["ranger_shared_ms"] for r in current], ":", color="#888888", label="ranger")
                if sampled:
                    axis.plot(sampled_x, [r["ranger_shared_ms"] for r in sampled], linestyle="none",
                              marker="D", markerfacecolor="none", markersize=5, color="#888888")
                axis.set_yscale("log")
            else:
                axis.set_yscale("linear")
                axis.axhline(1, color="#888888", linestyle=":", linewidth=1.5)
                axis.yaxis.set_major_locator(MultipleLocator(5 if limit == 100000 else 10))
                axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
            axis.set(title=title, xlabel="Node samples (thousands)",
                     ylabel=ylabel)
            axis.set_xticks([5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] if limit == 100000
                            else [5, 50, 100, 200, 300, 400, 500])
            if fixed_x_range:
                axis.set_xlim(0, limit/1000 + 5)
            axis.grid(alpha=0.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4 if len(names) > 7 else 3,
                   fontsize=9.5 if len(names) > 7 else 11, bbox_to_anchor=(0.5, 0.045 if note else 0.01))
        detail = subtitle or (f"{rounds} rounds × 1 measured split; arithmetic mean; "
                              f"{warmup} warmups per round; mtry=7; seed=42; initialization excluded")
        fig.suptitle(f"Covertype: {len(names)} data-level configurations vs native ranger\n{detail}", fontsize=14)
        if note:
            fig.text(0.5, 0.012, note, ha="center", fontsize=9)
        fig.subplots_adjust(top=0.82, bottom=0.32 if len(names) > 10 else 0.28 if note else 0.23, left=0.06, right=0.98, wspace=0.23)
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=ROOT / "build/data-level-ablation")
    p.add_argument("--data", type=Path, default=ROOT / "data/table1/covertype/rows_581012.csv")
    p.add_argument("--output", type=Path, default=ROOT / "results/data_level" /
                   ("node_ablation_" + datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%d_%H%M%S")))
    p.add_argument("--rounds", type=int, default=1, help="independent rounds, averaged arithmetically")
    p.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    a = p.parse_args()
    if a.rounds < 1:
        p.error("--rounds must be positive")
    sizes = sorted(set(a.sizes))
    if sizes[0] < 2:
        p.error("--sizes must be at least 2")
    a.output.mkdir(parents=True, exist_ok=False)
    binaries = a.output / "binaries"
    binaries.mkdir()
    manifest = dict(status="running", sizes=sizes, variants=VARIANTS, rounds=a.rounds, repeats=1, warmup=5,
                    mtry=7, seed=42, dataset=str(a.data.resolve()), data_sha256=sha(a.data),
                    statistics="pooled arithmetic mean of ranger observations / per-variant arithmetic mean CUDA latency; never mean of speedups",
                    dispersion="CSV reports sample standard deviation of per-round latencies (ddof=1)",
                    timing="host wall time; warm resident data; initialization/upload/rank construction excluded",
                    sampling="same seeded nested samples without replacement and candidate features for all variants",
                    rank_isolation="rank-only uses 32-bit Thrust sort; reduced radix bit ranges require workspace+rank",
                    binary_metadata={})
    manifest_path = a.output / "manifest.json"
    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    save()
    try:
        sources = ["cpp_version/data_level/CMakeLists.txt", "experiments/data_level/ablation/ablation.cmake", "experiments/data_level/ablation/split_cuda_ablation.cu",
                   "experiments/data_level/node_split/split_benchmark.cpp", "experiments/data_level/node_split/ranger_node.cpp", "cpp_version/data_level/src/split_cpu.cpp",
                   "cpp_version/data_level/tests/split_tests.cpp", "cpp_version/data_level/include/pp/split.hpp", "cpp_version/data_level/include/pp/ranger_node.hpp",
                   "experiments/data_level/ablation/benchmark_node_ablation.py"]
        for source in sources:
            target = a.output / "sources" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / source, target)
        for name, flags in VARIANTS.items():
            build_flags = (a.build / f"CMakeFiles/pp_ablation_{name}.dir/flags.make").read_text()
            for flag, value in zip(["WORKSPACE", "BLOCK_SCAN", "RANK", "HISTOGRAM"], flags):
                if f"-DPP_ABLATION_{flag}={value}" not in build_flags:
                    raise ValueError(f"unexpected compiled flags for {name}/{flag}")
            for kind in ["benchmark", "tests"]:
                filename = f"split_{kind}_ablation_{name}"
                shutil.copy2(a.build / filename, binaries / filename)
                manifest["binary_metadata"][filename] = dict(sha256=sha(binaries / filename))
            (a.output / f"{name}_build_flags.txt").write_text(build_flags)
            link = (a.build / f"CMakeFiles/split_benchmark_ablation_{name}.dir/link.txt").read_text()
            if f"libpp_ablation_{name}.a" not in link or "libpp_split.a" in link:
                raise ValueError(f"unexpected backend linkage for {name}")
            (a.output / f"{name}_link.txt").write_text(link)
            print(f"Validate {name}: flags={flags}", flush=True)
            with (a.output / f"{name}_oracle.log").open("w") as log:
                subprocess.run([str((binaries / f"split_tests_ablation_{name}").resolve()), "--cuda"],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        hardware = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used",
                                   "--format=csv"], capture_output=True, text=True)
        (a.output / "hardware_before.csv").write_text(hardware.stdout + hardware.stderr)
        order_rng = random.Random(42)
        orders = []
        for _ in range(a.rounds):
            order = list(VARIANTS)
            order_rng.shuffle(order)
            orders.append(order)
        manifest["execution_orders"] = orders
        save()
        records, initialization, signatures = [], [], {}
        candidate_header = None
        for round_number, order in enumerate(orders, 1):
            for name in order:
                folder = a.output / name if a.rounds == 1 else a.output / f"round_{round_number:02d}" / name
                folder.mkdir(parents=True)
                command = [str((binaries / f"split_benchmark_ablation_{name}").resolve()), "--cuda",
                           "--data", str(a.data.resolve()), "--sizes", *map(str, sizes),
                           "--repeats", "1", "--warmup", "5", "--mtry", "7", "--seed", "42",
                           "--output", str(folder / "summary.csv"), "--raw-output", str(folder / "runs.csv"),
                           "--split-output", str(folder / "splits.csv")]
                (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n")
                print(f"Round {round_number}/{a.rounds}: measure {name}, {len(sizes)} sizes", flush=True)
                with (folder / "benchmark.log").open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                header = next(line for line in (folder / "benchmark.log").read_text().splitlines()
                              if line.startswith("CPU baseline:"))
                if candidate_header is not None and candidate_header != header:
                    raise ValueError("candidate features or dataset differ between variants")
                candidate_header = header
                splits = read_csv(folder / "splits.csv")
                if [int(r["samples"]) for r in splits] != sizes:
                    raise ValueError("incomplete split validation")
                for row in splits:
                    if row["status"] != "passed" or int(row["checked_pairs"]) != 6:
                        raise ValueError("split verification failed")
                    n = int(row["samples"])
                    signature = [row[k] for k in ["cuda_valid", "cuda_feature", "cuda_threshold", "cuda_left_size", "cuda_right_size"]]
                    if n in signatures and signature != signatures[n]:
                        raise ValueError(f"variants disagree at n={n}")
                    signatures[n] = signature
                runs = read_csv(folder / "runs.csv")
                if [int(r["samples"]) for r in runs] != sizes or any(int(r["repeat"]) != 0 for r in runs):
                    raise ValueError("missing/duplicate/extra measurements")
                for row in runs:
                    if any(not 0 < float(row[key]) < math.inf for key in ["ranger_ms", "cuda_ms"]):
                        raise ValueError("invalid timing")
                    records.append(dict(variant=name, round=round_number, **row))
                init = read_csv(folder / "summary.csv")[0]
                initialization.append(dict(variant=name, round=round_number, upload_ms=init["upload_ms"],
                                           rank_prepare_ms=init.get("rank_prepare_ms", "0"),
                                           ranger_prepare_ms=init["ranger_prepare_ms"]))
                write_csv(a.output / "runs.csv", records)
        rows = summarize(records, sizes, a.rounds)
        write_csv(a.output / "comparison.csv", rows)
        write_csv(a.output / "initialization.csv", initialization)
        plot(rows, a.output, 5, a.rounds)
        if sha(a.data) != manifest["data_sha256"]:
            raise ValueError("dataset changed")
        for filename, metadata in manifest["binary_metadata"].items():
            if sha(binaries / filename) != metadata["sha256"]:
                raise ValueError("binary changed")
        manifest.update(status="passed", measured_pairs=len(records), verified_pairs=len(records) * 6,
                        candidate_features=candidate_header, correctness="all six oracle suites and every ranger split comparison passed")
        print(f"PASS: {a.output}", flush=True)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
