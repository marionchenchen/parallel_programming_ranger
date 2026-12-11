"""Fetch Table-1 datasets; prepare class-covering subsets or full Covertype.

Stdlib only. ImageNet's private CNN-feature pickle is explicitly missing.
Subset mode is for functional comparison, not the paper's full benchmark.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import io
import json
import math
import random
import shutil
import statistics
import sys
import tarfile
import urllib.request
import zipfile

SOURCES = {
    "cifar100": dict(url="https://data.brainchip.com/dataset-mirror/cifar100/cifar-100-binary.tar.gz",
        publisher_url="https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz",
        file="cifar-100-binary.tar.gz", features=3072,
        page="https://www.cs.toronto.edu/~kriz/cifar.html",
        md5="03b5dce01913d631647c71ecec9e9cb8"),
    "covertype": dict(url="https://archive.ics.uci.edu/static/public/31/covertype.zip",
        file="covertype.zip", features=54, page="https://archive.ics.uci.edu/dataset/31/covertype"),
    "poker": dict(url="https://archive.ics.uci.edu/static/public/158/poker%2Bhand.zip",
        file="poker.zip", features=10, page="https://archive.ics.uci.edu/dataset/158/poker+hand"),
    "pamap2": dict(url="https://archive.ics.uci.edu/static/public/231/pamap2%2Bphysical%2Bactivity%2Bmonitoring.zip",
        file="pamap2.zip", features=52,
        page="https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring"),
    "intrusion": dict(url="https://ndownloader.figshare.com/files/5976045",
        file="kddcup99-full.gz", features=41,
        page="https://archive.ics.uci.edu/dataset/130/kdd+cup+1999+data",
        mirror_reference="https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/_kddcup99.py",
        sha256="3b6c942aa0356c0ca35b7b595a26c89d343652c9db428893e7494f837b274292"),
}

def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download(name, root):
    spec = SOURCES[name]
    path = root / spec["file"]
    # Reuse the earlier official Covertype download.
    if name == "covertype" and not path.exists() and Path("data/covertype.zip").exists():
        shutil.copyfile("data/covertype.zip", path)
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".part")
        print(f"DOWNLOAD {name}: {spec['url']}", flush=True)
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "PPfinal-dataset-validation/1.0"})
        with urllib.request.urlopen(req, timeout=120) as response, partial.open("wb") as f:
            shutil.copyfileobj(response, f, 1024 * 1024)
        partial.replace(path)
    for algorithm in ("sha256", "md5"):
        if algorithm in spec and digest(path, algorithm) != spec[algorithm]:
            raise ValueError(f"{name}: source {algorithm} mismatch")
    print(f"READY {name}: {path.stat().st_size} bytes", flush=True)
    return path

def records(name, path, domains):
    """Yield (unique source ID, raw record, raw label). Never extract archive paths."""
    if name == "cifar100":
        with tarfile.open(path, "r:gz") as archive:
            member = next(x for x in archive.getmembers() if x.name.endswith("/train.bin"))
            if member.size != 50000 * 3074:
                raise ValueError("unexpected CIFAR-100 training shape")
            with archive.extractfile(member) as f:
                for i in range(50000):
                    row = f.read(3074)
                    if len(row) != 3074:
                        raise ValueError("truncated CIFAR-100 record")
                    yield f"train:{i}", row[2:], str(row[1])
        return
    if name == "intrusion":
        with gzip.open(path, "rt", encoding="ascii") as f:
            for i, line in enumerate(f):
                values = line.strip().split(",")
                if len(values) != 42:
                    raise ValueError("expected 41 intrusion features plus target")
                for col in (1, 2, 3):
                    domains[col].add(values[col])
                yield f"full-training:{i}", line.strip(), values[-1].rstrip(".")
        return
    if name == "pamap2":
        # The official UCI outer archive wraps a second ZIP. Keep it on disk.
        with zipfile.ZipFile(path) as outer:
            if any("/Protocol/" in n for n in outer.namelist()):
                inner_path = path
            else:
                member = next(n for n in outer.namelist() if n.endswith("PAMAP2_Dataset.zip"))
                inner_path = path.parent / "PAMAP2_Dataset.inner.zip"
                if not inner_path.exists():
                    partial = inner_path.with_suffix(".part")
                    with outer.open(member) as src, partial.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                    partial.replace(inner_path)
        with zipfile.ZipFile(inner_path) as archive:
            members = sorted(n for n in archive.namelist() if "/Protocol/" in n and n.endswith(".dat"))
            if not members:
                raise ValueError("no PAMAP2 Protocol data")
            for member in members:
                with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="ascii") as f:
                    for i, line in enumerate(f):
                        # Timestamp and target precede the 52 sensor features.
                        pieces = line.split(None, 2)
                        if len(pieces) != 3:
                            raise ValueError("invalid PAMAP2 record")
                        yield f"{member}:{i}", pieces[2].strip(), str(int(pieces[1]))
        return
    with zipfile.ZipFile(path) as archive:
        if name == "covertype":
            member = next(n for n in archive.namelist() if n.endswith("covtype.data.gz"))
            with archive.open(member) as raw, gzip.open(raw, "rt") as f:
                for i, line in enumerate(f):
                    yield f"covtype:{i}", line.strip(), line.rsplit(",", 1)[1].strip()
        else:
            # Use the million-row official testing pool as a training benchmark,
            # as in the paper's 1M scale. It is NOT used as a held-out test set.
            member = next(n for n in archive.namelist() if n.endswith("poker-hand-testing.data"))
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="ascii") as f:
                for i, line in enumerate(f):
                    yield f"official-testing-pool:{i}", line.strip(), line.rsplit(",", 1)[1].strip()

def prepare_full_covertype(path, output, expected_rows=581012):
    """Stream all official rows in source order without reservoir sampling."""
    folder = output / "covertype"
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / f"rows_{expected_rows}.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    counts = Counter()
    try:
        with temporary.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow([f"x{i}" for i in range(54)] + ["label"])
            for _, raw, label in records("covertype", path, {}):
                fields = raw.split(",")
                if len(fields) != 55 or not all(math.isfinite(float(v)) for v in fields):
                    raise ValueError("invalid Covertype row")
                writer.writerow(fields)
                counts[label] += 1
        total = sum(counts.values())
        if total != expected_rows:
            raise ValueError(f"expected {expected_rows} Covertype rows, got {total}")
        metadata = dict(dataset="covertype", status="ready", rows=total, source_rows=total,
                        features=54, classes=len(counts), selection="all rows in original source order",
                        source_class_counts=dict(counts), source=SOURCES["covertype"],
                        source_sha256=digest(path), csv_sha256=digest(temporary), csv=str(csv_path.resolve()))
        temporary.replace(csv_path)
        csv_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"PREPARED covertype: all {total} rows, 54 features, {len(counts)} classes", flush=True)
        return metadata
    finally:
        temporary.unlink(missing_ok=True)


def prepare(name, path, output, sizes, seed, per_class):
    rng = random.Random(seed)
    maximum = max(sizes)
    reservoir, banks = [], defaultdict(list)
    counts, domains = Counter(), defaultdict(set)
    total = 0
    for total, record in enumerate(records(name, path, domains), 1):
        label = record[2]
        counts[label] += 1
        if len(reservoir) < maximum:
            reservoir.append(record)
        else:
            j = rng.randrange(total)
            if j < maximum:
                reservoir[j] = record
        bank = banks[label]
        if len(bank) < per_class:
            bank.append(record)
        else:
            j = rng.randrange(counts[label])
            if j < per_class:
                bank[j] = record
    labels = sorted(counts, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    label_map = {v: i for i, v in enumerate(labels)}
    category_maps = {col: {v: i for i, v in enumerate(sorted(values))} for col, values in domains.items()}
    mandatory = [r for label in labels for r in banks[label]]
    mandatory_ids = {r[0] for r in mandatory}
    remainder = [r for r in reservoir if r[0] not in mandatory_ids]
    random.Random(seed + 1).shuffle(remainder)
    manifests = []
    for size in sizes:
        if size < len(mandatory) or size > total:
            raise ValueError(f"{name}: sample size {size} cannot satisfy class coverage")
        chosen = mandatory + remainder[:size - len(mandatory)]
        if len(chosen) != size or len({r[0] for r in chosen}) != size:
            raise ValueError("sampling lost unique rows")
        random.Random(seed + 2).shuffle(chosen)
        rows, imputed, medians = [], 0, []
        for _, raw, label in chosen:
            if name == "cifar100":
                values = list(raw)
            else:
                values = raw.split() if name == "pamap2" else raw.split(",")[:-1]
                values = [category_maps[col][v] if col in category_maps else float(v)
                          for col, v in enumerate(values)]
            if len(values) != SOURCES[name]["features"]:
                raise ValueError(f"{name}: wrong feature width {len(values)}")
            rows.append(values + [label_map[label]])
        if name == "pamap2":
            for col in range(52):
                observed = [r[col] for r in rows if math.isfinite(r[col])]
                median = statistics.median(observed) if observed else 0.0
                medians.append(median)
                for r in rows:
                    if not math.isfinite(r[col]):
                        r[col] = median
                        imputed += 1
        for row in rows:
            if not all(math.isfinite(v) for v in row):
                raise ValueError("nonfinite prepared data")
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        csv_path = folder / f"rows_{size}.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow([f"x{i}" for i in range(SOURCES[name]["features"])] + ["label"])
            writer.writerows(rows)
        notes = {
            "cifar100": "Official training split; fine labels; all 3072 raw RGB pixel features; coarse label excluded.",
            "covertype": "54 predictors, not 57; target excluded from features.",
            "poker": "10 predictors, not 11; official 1M testing pool used as training benchmark, not held-out evaluation; suit/rank treated as ordered numeric codes.",
            "pamap2": "Protocol only; include label 0 (transient), omit timestamp; 52 sensors; per-subset medians for missing values (0 for entirely missing columns). OOB is only a backend consistency check, not subject-independent activity-recognition accuracy.",
            "intrusion": "Full 4,898,431-row training source; 41 predictors; protocol/service/flag mapped to sorted integer codes, treated as ordered; encoding may differ from the paper. OOB is not an external test score.",
        }
        manifest = dict(dataset=name, status="ready", rows=size, features=SOURCES[name]["features"],
            source_rows=total, source_classes=len(counts), classes=len(set(r[-1] for r in rows)),
            seed=seed, selection=f"class-covering sample: up to {per_class} unique examples/class plus uniform reservoir; not prevalence preserving",
            source_class_counts=dict(counts), selected_class_counts=dict(Counter(r[2] for r in chosen)),
            label_map=label_map, category_maps=category_maps, imputed_values=imputed, imputation_medians=medians,
            source=SOURCES[name], source_sha256=digest(path), csv_sha256=digest(csv_path),
            selected_source_ids=[r[0] for r in chosen], notes=notes[name], csv=str(csv_path.resolve()))
        csv_path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
        manifests.append(manifest)
        print(f"PREPARED {name}: {size} rows, {manifest['features']} features, {manifest['classes']} classes", flush=True)
    return manifests

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    p.add_argument("--sizes", nargs="+", type=int, default=[512, 2048],
                   help="subset sizes; 0 selects full Covertype in source order")
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--per-class", type=int, default=4)
    p.add_argument("--root", type=Path, default=ROOT / "data/table1")
    a = p.parse_args()
    if not a.sizes or min(a.sizes) < 0 or a.per_class < 1:
        p.error("nonnegative sample sizes and positive per-class count required")
    if 0 in a.sizes and a.datasets != ["covertype"]:
        p.error("--sizes 0 requires --datasets covertype")
    raw = a.root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    index_path = a.root / "index.json"
    index = {"imagenet": {"status": "missing", "reason": "author's /ssd/imagenet-subset.pickle (4096-D CNN features) unavailable; user confirmed no file/link; no substitute used"}}
    # Downloads are independent. Parsing/GPU experiments run sequentially.
    paths = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(download, name, raw): name for name in a.datasets}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                paths[name] = job.result()
            except Exception as e:
                index[name] = {"status": "download_failed", "error": str(e), "source": SOURCES[name]}
                print(f"FAIL DOWNLOAD {name}: {e}", flush=True)
            index_path.write_text(json.dumps(index, indent=2) + "\n")
    for name in a.datasets:
        if name not in paths:
            continue
        try:
            manifests = []
            if 0 in a.sizes:
                manifests.append(prepare_full_covertype(paths[name], a.root))
            subsets = [size for size in a.sizes if size > 0]
            if subsets:
                manifests += prepare(name, paths[name], a.root, subsets, a.seed, a.per_class)
            index[name] = {"status": "ready", "subsets": [{k: m[k] for k in ("rows", "features", "classes", "csv", "csv_sha256")} for m in manifests]}
        except Exception as e:
            index[name] = {"status": "prepare_failed", "error": str(e)}
            print(f"FAIL PREPARE {name}: {e}", flush=True)
        index_path.write_text(json.dumps(index, indent=2) + "\n")

    return int(any(index[name].get("status") != "ready" for name in a.datasets))

if __name__ == "__main__":
    sys.exit(main())
