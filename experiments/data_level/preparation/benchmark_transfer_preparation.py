"""Independent CPU preparation/H2D experiments on the serial all-four backend."""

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

from benchmark_node_ablation import ROOT, SIZES, LABELS, plot, write_csv
from compare_node_backends import read_csv, sha

VARIANTS = {"all": None, "all_pinned": (1, 0, 0), "all_gpu_validation": (0, 1, 0), "all_plan_cache": (0, 0, 1)}
TARGETS = {"all": "split_benchmark_ablation_all", "all_pinned": "split_benchmark_transfer_pinned",
           "all_gpu_validation": "split_benchmark_transfer_gpu_validation", "all_plan_cache": "split_benchmark_transfer_plan_cache"}
SOURCES = ["cpp_version/data_level/CMakeLists.txt", "experiments/data_level/ablation/ablation.cmake", "experiments/data_level/preparation/split_cuda_transfer.cu",
           "experiments/data_level/ablation/split_cuda_ablation.cu", "experiments/data_level/node_split/split_benchmark.cpp", "experiments/data_level/node_split/ranger_node.cpp",
           "cpp_version/data_level/include/pp/split.hpp", "cpp_version/data_level/include/pp/ranger_node.hpp", "cpp_version/data_level/src/split_cpu.cpp", "cpp_version/data_level/tests/split_tests.cpp",
           "cpp_version/data_level/tests/split_thread_tests.cpp", "cpp_version/data_level/tests/transfer_edge_tests.cpp", "experiments/data_level/preparation/benchmark_transfer_preparation.py",
           "experiments/data_level/ablation/benchmark_node_ablation.py", "cpp_version/data_level/tests/test_transfer_preparation.py"]


def summarize(records, reference_rows):
    result = []
    for old in reference_rows:
        n = int(old["samples"])
        row = dict(samples=n, ranger_shared_ms=float(old["ranger_shared_ms"]))
        for name in VARIANTS:
            current = [r for r in records if int(r["samples"]) == n and r["variant"] == name]
            if len(current) != 3 or {int(r["round"]) for r in current} != {1, 2, 3}:
                raise ValueError(f"missing/duplicate observations: {n}/{name}")
            values = [float(r["cuda_ms"]) for r in current]
            if any(not 0 < v < math.inf for v in values): raise ValueError("invalid time")
            mean = statistics.mean(values)
            row.update({f"{name}_cuda_ms": mean, f"{name}_cuda_std_ms": statistics.stdev(values),
                        f"{name}_cuda_min_ms": min(values), f"{name}_cuda_max_ms": max(values),
                        f"{name}_speedup_vs_ranger": row["ranger_shared_ms"] / mean})
        for name in VARIANTS:
            row[f"{name}_speedup_vs_all_four"] = row["all_cuda_ms"] / row[f"{name}_cuda_ms"]
        result.append(row)
    return result


def plot_latency(rows, output):
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(all="#e62222", all_pinned="#d946ef", all_gpu_validation="#4d7c0f", all_plan_cache="#0c4a6e")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, limit in zip(axes, [100000, 500000]):
        current = [r for r in rows if r["samples"] <= limit]
        for name in VARIANTS:
            ax.errorbar([r["samples"] / 1000 for r in current], [r[f"{name}_cuda_ms"] for r in current],
                        yerr=[r[f"{name}_cuda_std_ms"] for r in current], capsize=2, marker="o", markersize=3,
                        linewidth=1.5, color=colors[name], label=LABELS[name])
        ax.set(xlabel="Node samples (thousands)", ylabel="Mean split latency (ms)",
               title="5k–100k (step 5k)" if limit == 100000 else "Full range including 200k–500k")
        ax.set_xticks([5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] if limit == 100000 else [5, 50, 100, 200, 300, 400, 500])
        ax.grid(alpha=.2)
    fig.suptitle("Covertype: CPU preparation / H2D methods on all four optimizations\n3 rounds × 1 measurement; 5 warmups; mtry=7; seed=42; error bars: sample SD")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.5, .045))
    fig.subplots_adjust(top=.80, bottom=.25, left=.06, right=.98, wspace=.22)
    fig.savefig(output / "latency_with_std.png", dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=ROOT / "build/data-level-ablation")
    p.add_argument("--base", type=Path, default=ROOT / "results/data_level/node_gpu_prepare_20261211")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    ref_path = ROOT / "results/data_level/node_ablation_20261210_3rounds_mean"
    ref = json.loads((ref_path / "manifest.json").read_text())
    old_meta = json.loads((a.base / "manifest.json").read_text())
    if old_meta["status"] != "passed" or old_meta["sizes"] != SIZES or old_meta["rounds"] != 3:
        p.error("incompatible base")
    data = Path(ref["dataset"])
    if sha(data) != ref["data_sha256"] or old_meta["data_sha256"] != ref["data_sha256"]: p.error("different dataset")
    for source in ["experiments/data_level/node_split/split_benchmark.cpp", "experiments/data_level/ablation/split_cuda_ablation.cu", "cpp_version/data_level/src/split_cpu.cpp", "cpp_version/data_level/include/pp/split.hpp"]:
        if sha(ROOT / source) != sha(ref_path / "sources" / source): p.error(f"baseline source changed: {source}")
    a.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="running", variants=VARIANTS, added_variants={k:v for k,v in VARIANTS.items() if k != "all"},
                    base=str(a.base.resolve()), base_summary_sha256=sha(a.base / "comparison.csv"), dataset=str(data),
                    data_sha256=sha(data), sizes=SIZES, rounds=3, repeats=1, warmup=5, mtry=7, seed=42,
                    scope="single-node serial-feature all-four exact splitter; host node IDs uploaded on every call; no resident-ID reuse",
                    methods=dict(pinned="reusable pinned host buffer + CPU staging copy + async H2D, all staging costs included",
                                 gpu_validation="ID bounds checking fused into GPU class counting; safe gather guards; error returned with final result, no extra validation round trip",
                                 plan_cache="reuse exact n/features CUB storage queries; all input validation/copy/computation still repeated"),
                    timing="host wall split time; same warmup policy; initial data/rank upload excluded and recorded separately",
                    limitations="plan cache measurement has repeated shapes after five warmups; first-use query cost remains in warmup; unseen shapes still query CUB",
                    comparison="same-session all-four control; previous curves and original shared ranger mean unchanged",source_sha256={},binary_sha256={})
    meta_path = a.output / "manifest.json"
    def save(): meta_path.write_text(json.dumps(manifest, indent=2) + "\n")
    save()
    try:
        for name in SOURCES:
            dest = a.output / "sources" / name; dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, dest); manifest["source_sha256"][name] = sha(ROOT / name)
        bins = a.output / "binaries"; bins.mkdir()
        names = list(TARGETS.values())
        for suffix in ["pinned", "gpu_validation", "plan_cache"]:
            flags = (a.build / f"CMakeFiles/pp_transfer_{suffix}.dir/flags.make").read_text()
            for key, value in zip(["PINNED", "GPU_VALIDATION", "PLAN_CACHE"], VARIANTS[f"all_{suffix}"]):
                if f"-DPP_TRANSFER_{key}={value}" not in flags: raise ValueError("unexpected transfer flags")
            (a.output / f"{suffix}_flags.txt").write_text(flags)
            names.extend([f"split_tests_transfer_{suffix}", f"split_thread_tests_transfer_{suffix}", f"transfer_edge_tests_{suffix}"])
            link = a.build / f"CMakeFiles/split_benchmark_transfer_{suffix}.dir/link.txt"
            link_text = link.read_text()
            if f"libpp_transfer_{suffix}.a" not in link_text or "libpp_split.a" in link_text: raise ValueError("incorrect backend linkage")
            (a.output / f"{suffix}_link.txt").write_text(link_text)
        for name in names:
            shutil.copy2(a.build / name, bins / name); manifest["binary_sha256"][name] = sha(bins / name)
        for suffix in ["pinned", "gpu_validation", "plan_cache"]:
            for kind, args in [("split_tests_transfer", ["--cuda"]), ("split_thread_tests_transfer", []), ("transfer_edge_tests", [])]:
                name = f"{kind}_{suffix}"; print("Validate " + name, flush=True)
                log = a.output / f"{name}.log"
                with log.open("w") as file:
                    subprocess.run([str((bins / name).resolve()), *args], stdout=file, stderr=subprocess.STDOUT, check=True)
                if "PASS" not in log.read_text(): raise ValueError("CUDA validation skipped")
        hardware = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used", "--format=csv"], capture_output=True, text=True, check=True)
        (a.output / "hardware_before.csv").write_text(hardware.stdout)
        orders = []; variants = list(VARIANTS)
        for rnd in range(3): orders.append(variants[rnd:] + variants[:rnd])
        manifest["execution_orders"] = orders; save()
        reference_splits = {int(r["samples"]): r for r in read_csv(ref_path / "round_01/original/splits.csv")}
        records, initialization = [], []
        for rnd, order in enumerate(orders, 1):
            for name in order:
                folder = a.output / f"round_{rnd:02d}" / name; folder.mkdir(parents=True)
                command = [str((bins / TARGETS[name]).resolve()), "--cuda", "--data", str(data), "--sizes", *map(str, SIZES),
                           "--warmup", "5", "--repeats", "1", "--mtry", "7", "--seed", "42", "--output", str(folder / "summary.csv"),
                           "--raw-output", str(folder / "runs.csv"), "--split-output", str(folder / "splits.csv")]
                (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n")
                print(f"Measure round {rnd}/3: {name}, 24 sizes", flush=True)
                with (folder / "benchmark.log").open("w") as file:
                    subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=True)
                header = next(s for s in (folder / "benchmark.log").read_text().splitlines() if s.startswith("CPU baseline:"))
                if header != ref["candidate_features"]: raise ValueError("different features")
                splits = read_csv(folder / "splits.csv")
                if [int(r["samples"]) for r in splits] != SIZES: raise ValueError("incomplete split checks")
                for row in splits:
                    old = reference_splits[int(row["samples"])]
                    if row["status"] != "passed" or int(row["checked_pairs"]) != 6 or any(row[k] != old[k] for k in ["cuda_valid", "cuda_feature", "cuda_threshold", "cuda_left_size", "cuda_right_size"]):
                        raise ValueError("split mismatch")
                current = read_csv(folder / "runs.csv")
                if [int(r["samples"]) for r in current] != SIZES or any(int(r["repeat"]) != 0 for r in current): raise ValueError("incomplete timings")
                records.extend(dict(variant=name, round=rnd, **r) for r in current)
                initialization.extend(dict(variant=name, round=rnd, **r) for r in read_csv(folder / "summary.csv"))
                write_csv(a.output / "runs.csv", records)
        old_rows = read_csv(a.base / "comparison.csv")
        rows = summarize(records, old_rows)
        write_csv(a.output / "fresh_comparison.csv", rows)
        write_csv(a.output / "initialization.csv", initialization)
        focused = a.output / "focused"; focused.mkdir()
        plot(rows, focused, 5, 3, variants=VARIANTS, note="All four and three transfer variants measured in this session; original shared ranger reference retained.")
        plot_latency(rows, focused)
        combined = dict(old_meta["variants"])
        for row, fresh in zip(old_rows, rows):
            for name in VARIANTS:
                if name == "all": continue
                for metric in ["cuda_ms", "cuda_std_ms", "cuda_min_ms", "cuda_max_ms", "speedup_vs_ranger"]:
                    row[f"{name}_{metric}"] = fresh[f"{name}_{metric}"]
        combined.update({k:list(v) for k,v in VARIANTS.items() if k != "all"})
        write_csv(a.output / "comparison.csv", old_rows)
        plot([{k:float(v) for k,v in r.items()} for r in old_rows], a.output, 5, 3, variants=combined,
             note=f"{len(old_meta['variants'])} previous curves reused; three CPU preparation/H2D methods measured now; shared ranger reference unchanged.")
        for old, current in zip(read_csv(a.base / "comparison.csv"), read_csv(a.output / "comparison.csv")):
            if any(current[k] != v for k,v in old.items()): raise ValueError("old curves changed")
        for name, digest in manifest["binary_sha256"].items():
            if sha(bins / name) != digest: raise ValueError("binary changed")
        for name, digest in manifest["source_sha256"].items():
            if sha(ROOT / name) != digest: raise ValueError("source changed")
        if sha(data) != manifest["data_sha256"] or sha(a.base / "comparison.csv") != manifest["base_summary_sha256"]: raise ValueError("input changed")
        manifest.update(status="passed", variants=combined, measured_variants=VARIANTS, measured_observations=len(records), verified_split_pairs=len(records) * 6,
                        exhaustive_cases=3 * 434, threaded_split_count_pairs=3 * 192, old_curves_unchanged=True,
                        speedup_axes=dict(scale="linear", detail_tick_step=5, full_range_tick_step=10))
    except Exception as error:
        manifest.update(status="failed", error=str(error)); raise
    finally: save()
    print(f"PASS: {a.output}", flush=True)


if __name__ == "__main__": main()
