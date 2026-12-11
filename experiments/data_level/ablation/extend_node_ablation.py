"""Measure selected extra combinations and preserve existing ablation curves."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import json
import math
import shutil
import subprocess

from benchmark_node_ablation import ROOT, SIZES, VARIANTS, plot, summarize, write_csv
from compare_node_backends import read_csv, sha

COMBINATIONS = {
    "all_feature_parallel": (1, 1, 1, 1),
    "workspace_rank": (1, 0, 1, 0),
    "workspace_histogram": (1, 0, 0, 1),
    "workspace_blockscan": (1, 1, 0, 0),
    "workspace_blockscan_rank": (1, 1, 1, 0),
    "workspace_blockscan_histogram": (1, 1, 0, 1),
    "workspace_rank_histogram": (1, 0, 1, 1),
}
CORE_SOURCES = ["experiments/data_level/ablation/split_cuda_ablation.cu", "experiments/data_level/node_split/split_benchmark.cpp",
                "experiments/data_level/node_split/ranger_node.cpp", "cpp_version/data_level/src/split_cpu.cpp", "cpp_version/data_level/include/pp/split.hpp"]
CANONICAL_VARIANTS = {k: list(v) for k, v in VARIANTS.items()}


def resolve_reference(folder):
    """Follow chained extensions to the original six-configuration CPU reference."""
    visited = set()
    while True:
        folder = folder.resolve()
        if folder in visited:
            raise ValueError("cycle in ablation reference chain")
        visited.add(folder)
        meta = json.loads((folder / "manifest.json").read_text())
        if meta["status"] != "passed":
            raise ValueError("incomplete ablation in reference chain")
        if meta["variants"] == CANONICAL_VARIANTS:
            return folder, meta
        folder = Path(meta.get("reference_base") or meta["base"])


def split_signature(row):
    return [row[k] for k in ["cuda_valid", "cuda_feature", "cuda_threshold", "cuda_left_size", "cuda_right_size"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=ROOT / "results/data_level/node_ablation_20261210_3rounds_mean")
    p.add_argument("--build", type=Path, default=ROOT / "build/data-level-ablation")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--add", nargs="+", choices=COMBINATIONS, default=["workspace_blockscan"])
    p.add_argument("--resume", action="store_true", help="reuse completed runs in this output directory")
    a = p.parse_args()
    base = json.loads((a.base / "manifest.json").read_text())
    if base["status"] != "passed" or base["rounds"] != 3 or base["sizes"] != SIZES:
        p.error("base must be a completed three-round experiment with the same 24 sizes")
    known = {**VARIANTS, **COMBINATIONS}
    if any(name not in known or tuple(flags) != known[name] for name, flags in base["variants"].items()):
        p.error("unexpected base configurations")
    if len(set(a.add)) != len(a.add) or any(name in base["variants"] for name in a.add):
        p.error("each added configuration must be unique and absent from the base")
    reference_path, reference_meta = resolve_reference(a.base)
    for key in ["data_sha256", "mtry", "seed", "sizes", "warmup", "rounds", "candidate_features"]:
        if base[key] != reference_meta[key]:
            p.error(f"base differs from original reference: {key}")
    data = Path(base["dataset"])
    if sha(data) != base["data_sha256"]:
        p.error("dataset differs from the base experiment")
    for source in CORE_SOURCES:
        if sha(ROOT / source) != sha(reference_path / "sources" / source):
            p.error(f"source differs from original experiment: {source}")
    old_records = read_csv(a.base / "runs.csv")
    reference_records = read_csv(reference_path / "runs.csv")
    summarize(reference_records, SIZES, 3)  # validate all reference variant/round pairs
    old_summary = summarize(old_records, SIZES, 3, variants=base["variants"], reference_records=reference_records)
    saved_summary = read_csv(a.base / "comparison.csv")
    if len(saved_summary) != len(old_summary):
        p.error("incomplete base summary")
    for saved, computed in zip(saved_summary, old_summary):
        if any(float(saved[key]) != value for key, value in computed.items()):
            p.error("base summary does not match its raw records and original CPU reference")
    variants = {name: flags for name, flags in base["variants"].items() if name != "all"}
    variants.update({name: COMBINATIONS[name] for name in a.add})
    variants["all"] = VARIANTS["all"]
    a.output.mkdir(parents=True, exist_ok=a.resume)
    manifest = dict(status="running", variants=variants, added_variants={name: COMBINATIONS[name] for name in a.add},
                    base=str(a.base.resolve()), base_manifest_sha256=sha(a.base / "manifest.json"),
                    base_raw_sha256=sha(a.base / "runs.csv"), dataset=str(data), data_sha256=sha(data),
                    reference_base=str(reference_path), reference_raw_sha256=sha(reference_path / "runs.csv"),
                    rounds=3, repeats=1, warmup=base["warmup"], mtry=base["mtry"], seed=base["seed"], sizes=SIZES,
                    statistics="mean CUDA times across three rounds; original shared ranger mean retained for every curve",
                    session_note="previous configurations reused; only added combinations measured now; existing curves unchanged")
    if a.resume:
        previous = json.loads((a.output / "manifest.json").read_text())
        for key in ["variants", "added_variants", "base_raw_sha256", "reference_raw_sha256", "data_sha256", "sizes", "rounds", "warmup", "mtry", "seed"]:
            if json.dumps(previous[key], sort_keys=True) != json.dumps(manifest[key], sort_keys=True):
                raise ValueError(f"resume configuration changed: {key}")
        previous["status"] = "running"
        previous["resumed"] = True
        previous.pop("error", None)
        manifest = previous
    manifest_path = a.output / "manifest.json"
    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    save()
    try:
        bins = a.output / "binaries"
        bins.mkdir(exist_ok=a.resume)
        manifest.setdefault("binaries", {})
        for combination in a.add:
            flags_text = (a.build / f"CMakeFiles/pp_ablation_{combination}.dir/flags.make").read_text()
            for key, value in zip(["WORKSPACE", "BLOCK_SCAN", "RANK", "HISTOGRAM"], COMBINATIONS[combination]):
                if f"-DPP_ABLATION_{key}={value}" not in flags_text:
                    raise ValueError(f"unexpected compiled option: {combination}/{key}")
            (a.output / f"{combination}_build_flags.txt").write_text(flags_text)
            link = (a.build / f"CMakeFiles/split_benchmark_ablation_{combination}.dir/link.txt").read_text()
            if f"libpp_ablation_{combination}.a" not in link or "libpp_split.a" in link:
                raise ValueError("unexpected CUDA backend linkage")
            (a.output / f"{combination}_link.txt").write_text(link)
            for kind in ["benchmark", "tests"]:
                name = f"split_{kind}_ablation_{combination}"
                if a.resume and (bins / name).exists():
                    if sha(bins / name) != manifest["binaries"][name] or sha(a.build / name) != manifest["binaries"][name]:
                        raise ValueError("resume binary changed")
                else:
                    shutil.copy2(a.build / name, bins / name)
                    manifest["binaries"][name] = sha(bins / name)
            oracle_log = a.output / f"{combination}_oracle.log"
            if a.resume and oracle_log.exists() and "PASS 434" in oracle_log.read_text():
                print(f"Reuse validated oracle: {combination}", flush=True)
            else:
                print(f"Validate {combination}: {COMBINATIONS[combination]}", flush=True)
                with oracle_log.open("w") as log:
                    subprocess.run([str((bins / f"split_tests_ablation_{combination}").resolve()), "--cuda"],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
        for source in CORE_SOURCES + ["cpp_version/data_level/src/split_cuda.cu", "cpp_version/data_level/tests/split_tests.cpp", "cpp_version/data_level/tests/split_thread_tests.cpp", "experiments/data_level/ablation/ablation.cmake", "experiments/data_level/ablation/benchmark_node_ablation.py", "experiments/data_level/ablation/extend_node_ablation.py"]:
            dest = a.output / "sources" / source
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / source, dest)
        hardware = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used",
                                   "--format=csv"], capture_output=True, text=True)
        (a.output / "hardware_before.csv").write_text(hardware.stdout + hardware.stderr)
        if hardware.returncode:
            raise RuntimeError("GPU unavailable: " + (hardware.stderr + hardware.stdout).strip())
        expected = {int(r["samples"]): split_signature(r) for r in read_csv(reference_path / "round_01/original/splits.csv")}
        added, initialization = [], read_csv(a.base / "initialization.csv")
        orders = [a.add[rnd:] + a.add[:rnd] for rnd in (i % len(a.add) for i in range(3))]
        manifest["execution_orders"] = orders
        save()
        for rnd, order in enumerate(orders, 1):
            for combination in order:
                folder = a.output / f"round_{rnd:02d}" / combination
                reuse = False
                if folder.exists() and a.resume:
                    try:
                        complete_splits = read_csv(folder / "splits.csv")
                        complete_runs = read_csv(folder / "runs.csv")
                        reuse = ([int(r["samples"]) for r in complete_splits] == SIZES and
                                 [int(r["samples"]) for r in complete_runs] == SIZES and
                                 all(r["status"] == "passed" and int(r["checked_pairs"]) == base["warmup"] + 1 for r in complete_splits))
                    except (OSError, ValueError, KeyError):
                        reuse = False
                    if not reuse:
                        interrupted = a.output / "interrupted_attempts"
                        interrupted.mkdir(exist_ok=True)
                        attempt = len(list(interrupted.iterdir())) + 1
                        folder.rename(interrupted / f"round_{rnd:02d}_{combination}_attempt{attempt}")
                folder.mkdir(parents=True, exist_ok=reuse)
                command = [str((bins / f"split_benchmark_ablation_{combination}").resolve()), "--cuda", "--data", str(data),
                           "--sizes", *map(str, SIZES), "--repeats", "1", "--warmup", str(base["warmup"]),
                           "--mtry", str(base["mtry"]), "--seed", str(base["seed"]),
                           "--output", str(folder / "summary.csv"), "--raw-output", str(folder / "runs.csv"),
                           "--split-output", str(folder / "splits.csv")]
                (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n")
                print(f"{'Reuse' if reuse else 'Measure'} {combination} round {rnd}/3: 24 node sizes", flush=True)
                if not reuse:
                    with (folder / "benchmark.log").open("w") as log:
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                header = next(s for s in (folder / "benchmark.log").read_text().splitlines() if s.startswith("CPU baseline:"))
                if header != base["candidate_features"]:
                    raise ValueError("candidate features or dataset differ from previous experiment")
                splits = read_csv(folder / "splits.csv")
                if [int(r["samples"]) for r in splits] != SIZES:
                    raise ValueError("incomplete split verification")
                for row in splits:
                    if row["status"] != "passed" or int(row["checked_pairs"]) != base["warmup"] + 1 or split_signature(row) != expected[int(row["samples"])]:
                        raise ValueError("split differs from ranger or previous configurations")
                records = read_csv(folder / "runs.csv")
                if [int(r["samples"]) for r in records] != SIZES or any(int(r["repeat"]) != 0 for r in records):
                    raise ValueError("missing/duplicate measurements")
                for row in records:
                    if any(not 0 < float(row[key]) < math.inf for key in ["cuda_ms", "ranger_ms"]):
                        raise ValueError("invalid timing")
                    added.append(dict(variant=combination, round=rnd, **row))
                init = read_csv(folder / "summary.csv")[0]
                initialization.append(dict(variant=combination, round=rnd, upload_ms=init["upload_ms"],
                                           rank_prepare_ms=init["rank_prepare_ms"], ranger_prepare_ms=init["ranger_prepare_ms"]))
                write_csv(a.output / "added_runs.csv", added)
        rows = summarize(old_records + added, SIZES, 3, variants=variants, reference_records=reference_records)
        for previous, current in zip(old_summary, rows):
            if any(current[key] != value for key, value in previous.items()):
                raise ValueError("merging unexpectedly changed an existing curve")
        write_csv(a.output / "runs.csv", old_records + added)
        write_csv(a.output / "comparison.csv", rows)
        write_csv(a.output / "initialization.csv", initialization)
        plot(rows, a.output, base["warmup"], 3, variants=variants,
             note=f"{len(base['variants'])} previous configurations reused; {len(a.add)} combinations measured in this session. Shared ranger reference unchanged.")
        if (sha(data) != manifest["data_sha256"] or sha(a.base / "runs.csv") != manifest["base_raw_sha256"]
                or sha(reference_path / "runs.csv") != manifest["reference_raw_sha256"]):
            raise ValueError("dataset or base measurements changed")
        for name, digest in manifest["binaries"].items():
            if sha(bins / name) != digest:
                raise ValueError("binary changed during measurement")
        manifest.update(status="passed", reused_observations=len(old_records), added_observations=len(added),
                        added_verified_pairs=len(added) * (base["warmup"] + 1),
                        existing_curves_unchanged=True, candidate_features=base["candidate_features"])
        print(f"PASS: {a.output}", flush=True)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
