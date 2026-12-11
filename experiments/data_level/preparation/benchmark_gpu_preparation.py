"""All-four baseline versus GPU preparation, including parent/child setup costs."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess

from benchmark_node_ablation import ROOT, SIZES, plot, write_csv
from compare_node_backends import read_csv, sha

MODES = ("all", "gpu_prepare_host", "gpu_prepare_resident", "all_lifecycle", "gpu_prepare_lifecycle")
SOURCES = ["cpp_version/data_level/CMakeLists.txt", "experiments/data_level/node_split/ranger_node.cpp", "cpp_version/data_level/include/pp/ranger_node.hpp", "cpp_version/data_level/tests/test_gpu_preparation.py", "cpp_version/data_level/include/pp/gpu_prepared_split.hpp", "cpp_version/data_level/src/split_cuda_gpu_prepare.cu", "experiments/data_level/preparation/gpu_prepare_benchmark.cpp",
           "experiments/data_level/ablation/split_cuda_ablation.cu", "experiments/data_level/ablation/ablation.cmake", "cpp_version/data_level/src/split_cpu.cpp", "cpp_version/data_level/include/pp/split.hpp",
           "cpp_version/data_level/tests/split_tests.cpp", "cpp_version/data_level/tests/gpu_prepared_node_tests.cpp", "experiments/data_level/preparation/benchmark_gpu_preparation.py",
           "experiments/data_level/ablation/benchmark_node_ablation.py"]


def summarize_runs(records):
    rows = []
    for n in SIZES:
        row = dict(samples=n)
        for mode in MODES:
            current = [r for r in records if int(r["samples"]) == n and r["mode"] == mode]
            if len(current) != 3 or {int(r["round"]) for r in current} != {1, 2, 3}:
                raise ValueError(f"missing/duplicate observations: {n}/{mode}")
            values = [float(r["cuda_ms"]) for r in current]
            if any(not 0 < v < math.inf for v in values):
                raise ValueError("invalid timing")
            row[f"{mode}_cuda_ms"] = statistics.mean(values)
            row[f"{mode}_cuda_std_ms"] = statistics.stdev(values)
        row["host_vs_all"] = row["all_cuda_ms"] / row["gpu_prepare_host_cuda_ms"]
        row["resident_vs_all"] = row["all_cuda_ms"] / row["gpu_prepare_resident_cuda_ms"]
        row["lifecycle_vs_all"] = row["all_lifecycle_cuda_ms"] / row["gpu_prepare_lifecycle_cuda_ms"]
        rows.append(row)
    return rows


def plot_details(rows, initialization, output):
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#e62222", "#1e3a8a", "#007f5f"]
    for name, modes, labels, ylabel, note in [
        ("single_split.png", MODES[:3], ["All four", "All four + GPU preparation (host IDs)", "All four + GPU preparation (resident IDs)"],
         "Mean split latency (ms)", "Resident IDs: one-time upload/validation excluded here; fully included in lifecycle measurement."),
        ("lifecycle.png", MODES[3:], ["All four: CPU partition + child ID uploads", "All four + GPU preparation: GPU partition + resident child IDs"],
         "Mean parent + partition + two child splits (ms)", "Both paths include parent preparation, parent ID upload, partition, child searches and node buffer lifetime."),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, limit in zip(axes, [100000, 500000]):
            current = [r for r in rows if r["samples"] <= limit]
            for mode, label, color in zip(modes, labels, colors):
                ax.errorbar([r["samples"] / 1000 for r in current], [r[f"{mode}_cuda_ms"] for r in current],
                            yerr=[r[f"{mode}_cuda_std_ms"] for r in current], marker="o", markersize=3,
                            linewidth=1.5, capsize=2, color=color, label=label)
            ax.set(xlabel="Node samples (thousands)", ylabel=ylabel,
                   title="5k–100k (step 5k)" if limit == 100000 else "Full range including 200k–500k")
            ax.set_xticks([5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] if limit == 100000 else [5, 50, 100, 200, 300, 400, 500])
            ax.grid(alpha=.2)
        fig.suptitle("Covertype: all four optimizations + GPU preparation\n3 rounds × 1 measurement; 5 warmups; mtry=7; seed=42; error bars: sample SD")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=1, bbox_to_anchor=(.5, .055))
        fig.text(.5, .015, note, ha="center", fontsize=9)
        fig.subplots_adjust(top=.80, bottom=.27, left=.06, right=.98, wspace=.22)
        fig.savefig(output / name, dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    backends = ["all", "gpu_prepare"]
    values = [[float(r["total_ms"]) for r in initialization if r["backend"] == mode] for mode in backends]
    ax.bar([0, 1], [statistics.mean(v) for v in values], yerr=[statistics.stdev(v) for v in values],
           capsize=5, color=["#e62222", "#1e3a8a"])
    ax.set_xticks([0, 1], ["All four: CPU ranks", "All four + GPU ranks"])
    ax.set(ylabel="Mean initialization time (ms)", title="Full Covertype initialization, 3 rounds\nIncludes validation, rank/dictionary construction and dataset upload")
    ax.grid(axis="y", alpha=.2); fig.tight_layout(); fig.savefig(output / "initialization.png", dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=ROOT / "build/data-level-ablation")
    p.add_argument("--base", type=Path, default=ROOT / "results/data_level/node_ablation_20261211_feature_parallel_with_cudatree")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    if (a.output / "manifest.json").exists():
        p.error("output already contains an experiment")
    reference = ROOT / "results/data_level/node_ablation_20261210_3rounds_mean"
    ref = json.loads((reference / "manifest.json").read_text())
    old_meta = json.loads((a.base / "manifest.json").read_text())
    if old_meta["status"] != "passed" or old_meta["sizes"] != SIZES or old_meta["rounds"] != 3:
        p.error("incompatible previous experiment")
    data = Path(ref["dataset"])
    if sha(data) != ref["data_sha256"] or old_meta["data_sha256"] != ref["data_sha256"]:
        p.error("dataset differs from previous experiment")
    flags = (a.build / "CMakeFiles/pp_ablation_all.dir/flags.make").read_text()
    if any(f"-DPP_ABLATION_{key}=1" not in flags for key in ["WORKSPACE", "BLOCK_SCAN", "RANK", "HISTOGRAM"]):
        p.error("baseline is not the original all-four backend")
    manifest = dict(status="running", base=str(a.base.resolve()), data_sha256=sha(data), dataset=str(data),
                    sizes=SIZES, rounds=3, repeats=1, warmup=5, mtry=7, seed=42, modes=MODES,
                    feature_parallel=False, baseline="original serial all-four backend, freshly measured alongside GPU preparation",
                    main_plot="new host-ID GPU preparation mean added to existing ranger reference; every old curve retained",
                    resident_scope="resident single split excludes upload/validation; upload setup saved separately and included in lifecycle",
                    lifecycle_scope="parent IDs start on CPU; includes parent preparation/upload, root split, stable partition, left and right child splits, allocation and release; no simultaneous nodes",
                    integration="GPU node API benchmark; ranger integration is opt-in via PP_RF_GPU_PREPARE=1; lifecycle is not full-forest timing",
                    initialization="full-dataset constructor wall time recorded separately; not included in node split curves",
                    base_summary_sha256=sha(a.base / "comparison.csv"), source_sha256={}, binary_sha256={})
    meta_path = a.output / "manifest.json"
    def save():
        meta_path.write_text(json.dumps(manifest, indent=2) + "\n")
    save()
    try:
        for source in SOURCES:
            target = a.output / "sources" / source; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / source, target); manifest["source_sha256"][source] = sha(ROOT / source)
        bins = a.output / "binaries"; bins.mkdir()
        for name in ["split_tests_gpu_prepare", "gpu_prepared_node_tests", "gpu_prepare_benchmark"]:
            shutil.copy2(a.build / name, bins / name); manifest["binary_sha256"][name] = sha(bins / name)
        (a.output / "baseline_build_flags.txt").write_text(flags)
        for target in ["pp_gpu_prepare", "gpu_prepare_benchmark"]:
            for file in ["flags.make", "link.txt"]:
                source = a.build / f"CMakeFiles/{target}.dir" / file
                if source.exists(): shutil.copy2(source, a.output / f"{target}_{file}")
        for name, log in [("split_tests_gpu_prepare", "oracle.log"), ("gpu_prepared_node_tests", "resident_tests.log")]:
            existing = a.output / log
            # Tests must run against the copied, hashed binaries, even when an
            # earlier manual test log exists in the output directory.
            command = [str((bins / name).resolve())] + (["--cuda"] if name == "split_tests_gpu_prepare" else [])
            print("Validate " + name, flush=True)
            with existing.open("w") as file: subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=True)
            if "PASS" not in existing.read_text(): raise ValueError("CUDA test skipped or failed")
        hardware = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used", "--format=csv"], text=True, capture_output=True, check=True)
        (a.output / "hardware_before.csv").write_text(hardware.stdout)
        save()
        records, initialization = [], []
        for rnd in range(1, 4):
            folder = a.output / f"round_{rnd:02d}"; folder.mkdir()
            command = [str((bins / "gpu_prepare_benchmark").resolve()), "--data", str(data), "--sizes", *map(str, SIZES), "--output", str(folder)]
            (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n")
            print(f"Measure round {rnd}/3: all four and GPU preparation, 24 sizes, 5 modes", flush=True)
            with (folder / "benchmark.log").open("w") as file:
                subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=True)
            header = next(line for line in (folder / "benchmark.log").read_text().splitlines() if line.startswith("candidate_features="))
            expected = ref["candidate_features"].split("candidate feature IDs=")[1].strip()
            if header.split("=")[1].strip() != expected: raise ValueError("candidate features changed")
            splits = read_csv(folder / "splits.csv")
            if [int(r["samples"]) for r in splits] != SIZES or any(r["status"] != "passed" or int(r["checked_pairs"]) != 36 for r in splits):
                raise ValueError("incomplete split verification")
            current = read_csv(folder / "runs.csv")
            if len(current) != len(SIZES) * len(MODES) or {(int(r["samples"]), r["mode"]) for r in current} != {(n, mode) for n in SIZES for mode in MODES}:
                raise ValueError("incomplete measurements")
            records.extend(dict(round=rnd, **r) for r in current)
            initialization.extend(dict(round=rnd, **r) for r in read_csv(folder / "initialization.csv"))
            write_csv(a.output / "runs.csv", records)
        rows = summarize_runs(records)
        write_csv(a.output / "preparation_comparison.csv", rows)
        write_csv(a.output / "initialization.csv", initialization)
        old_rows = read_csv(a.base / "comparison.csv")
        assert [int(r["samples"]) for r in old_rows] == SIZES
        for row, fresh in zip(old_rows, rows):
            mean = fresh["gpu_prepare_host_cuda_ms"]
            row.update(gpu_prepare_host_cuda_ms=mean, gpu_prepare_host_cuda_std_ms=fresh["gpu_prepare_host_cuda_std_ms"],
                       gpu_prepare_host_speedup_vs_ranger=float(row["ranger_shared_ms"]) / mean)
        write_csv(a.output / "comparison.csv", old_rows)
        variants = dict(old_meta["variants"], gpu_prepare_host=[1, 1, 1, 1])
        plot([{k:float(v) for k,v in r.items()} for r in old_rows], a.output, 5, 3, variants=variants,
             note=f"{len(old_meta['variants'])} previous curves reused; GPU preparation with host IDs measured now; shared ranger reference unchanged.")
        plot_details(rows, initialization, a.output)
        for name, digest in manifest["binary_sha256"].items():
            if sha(bins / name) != digest: raise ValueError("benchmark binary changed")
        for name, digest in manifest["source_sha256"].items():
            if sha(ROOT / name) != digest: raise ValueError("source changed during experiment")
        if sha(a.base / "comparison.csv") != manifest["base_summary_sha256"] or sha(data) != manifest["data_sha256"]:
            raise ValueError("input data changed")
        for previous, current in zip(read_csv(a.base / "comparison.csv"), read_csv(a.output / "comparison.csv")):
            if any(current[k] != v for k,v in previous.items()): raise ValueError("existing curves changed")
        manifest.update(status="passed", variants=variants, candidate_features=expected,
                        measured_observations=len(records), verified_split_pairs=24 * 3 * 36,
                        old_curves_unchanged=True, speedup_axes=dict(scale="linear", detail_tick_step=5, full_range_tick_step=10))
    except Exception as error:
        manifest.update(status="failed", error=str(error)); raise
    finally:
        save()
    print(f"PASS: {a.output}", flush=True)


if __name__ == "__main__":
    main()
