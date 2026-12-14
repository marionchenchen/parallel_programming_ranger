"""Dataset selection and CUDA training with optional native ranger node routing."""

from project_paths import ROOT

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import codecs
import selectors
import sys
import time
from prepare_benchmark_datasets import download, prepare as prepare_dataset, prepare_full_covertype


DATASETS = ("covertype", "cifar100", "poker", "pamap2", "intrusion", "imagenet")
FULL_ROWS = dict(covertype=581012, cifar100=50000, poker=1000000, pamap2=2872533, intrusion=4898431)


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parser(description):
    p = argparse.ArgumentParser(description=description)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=DATASETS, help="default: covertype")
    source.add_argument("--data", type=Path, help="custom numeric CSV with a label column and LF header")
    p.add_argument("--rows", type=nonnegative, default=0,
                   help="0 uses the full dataset; ignored for --data (default: %(default)s)")
    p.add_argument("--binary", type=Path, default=ROOT / "build/data-level/pp_ranger_cli")
    p.add_argument("--output", type=Path, help="new output directory; must not already exist")
    p.add_argument("--trees", type=positive, default=100)
    p.add_argument("--depth", type=nonnegative, default=0,
                   help="0 grows trees without a depth limit (default: %(default)s)")
    p.add_argument("--bootstrap", action=argparse.BooleanOptionalAction, default=True,
                   help="bootstrap sampling (default: on); use --no-bootstrap to disable")
    p.add_argument("--seed", type=positive, default=42)
    p.add_argument("--mtry", type=positive, help="default: floor(sqrt(feature count))")
    p.add_argument("--threads", type=positive, default=1, help="CPU tree workers (default: %(default)s)")
    p.add_argument("--node-threshold", type=nonnegative, default=0,
                   help="CUDA for node sample count > threshold, otherwise native ranger (default: %(default)s)")
    p.add_argument("--traversal", choices=("dfs", "bfs"), default="dfs")
    p.add_argument("--timeout", type=nonnegative, default=0,
                   help="seconds per training run; 0 disables timeout (default: %(default)s)")
    return p


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_live(command, *, env, log_path, timeout):
    """Tee merged output immediately, including partial lines; retain timeout logs."""
    chunks = []
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    started = time.monotonic()
    timed_out = False
    with log_path.open("w") as log, subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map() or process.poll() is None:
                    if timeout and not timed_out and time.monotonic() - started >= timeout:
                        timed_out = True
                        process.kill()
                    for key, _ in selector.select(timeout=0.2):
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        text = decoder.decode(chunk, final=not chunk)
                        if text:
                            chunks.append(text)
                            log.write(text)
                            log.flush()
                            sys.stdout.write(text)
                            sys.stdout.flush()
                        if not chunk:
                            selector.unregister(key.fileobj)
                code = process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
    output = "".join(chunks)
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output=output)
    return subprocess.CompletedProcess(command, code, output, "")


def prepare(args, kind):
    print("[Prepare] Checking binary and dataset...", flush=True)
    args.binary = args.binary.resolve()
    if not args.binary.is_file():
        raise ValueError("training binary missing; activate PPfinal and run cmake --workflow --preset pp")
    name = args.dataset or "covertype"
    if args.data:
        data = args.data.resolve()
        name = data.stem
    else:
        if name == "imagenet":
            raise ValueError("ImageNet subset unavailable: original CNN feature file is missing; use --data if supplied")
        rows = args.rows or FULL_ROWS[name]
        data = ROOT / "data/table1" / name / f"rows_{rows}.csv"
        if not data.exists():
            print(f"Preparing {name}: {rows} rows", flush=True)
            raw = ROOT / "data/table1/raw"
            raw.mkdir(parents=True, exist_ok=True)
            archive = download(name, raw)
            if name == "covertype" and rows == FULL_ROWS[name]:
                prepare_full_covertype(archive, data.parent.parent)
            else:
                prepare_dataset(name, archive, data.parent.parent, [rows], 20261204, 4)
        metadata = json.loads(data.with_suffix(".json").read_text())
        if sha(data) != metadata["csv_sha256"]:
            raise ValueError(f"dataset checksum mismatch: {data}")
    with data.open("rb") as f:
        if b"\r" in f.readline():
            raise ValueError("CSV header must use LF, not CRLF")
    with data.open(newline="") as f:
        header = next(csv.reader(f), [])
    if header.count("label") != 1 or len(header) < 2:
        raise ValueError("CSV must have features and exactly one label column")
    args.mtry = args.mtry or math.isqrt(len(header) - 1)
    if args.mtry >= len(header):
        raise ValueError("mtry exceeds feature count")
    output = args.output or ROOT / "results/data_level" / kind / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    return data, output


def train(args, data, output, name):
    prefix = output / name
    command = [str(args.binary), "--file", str(data), "--depvarname", "label",
               "--ntree", str(args.trees), "--mtry", str(args.mtry), "--nthreads", str(args.threads),
               "--seed", str(args.seed), "--minbucket", "1", "--targetpartitionsize", "1",
               "--maxdepth", str(args.depth), "--fraction", "1",
               "--verbose", "--write", "--outprefix", str(prefix)]
    if not args.bootstrap:
        command += ["--noreplace", "--skipoob"]
    env = dict(os.environ, PP_RF_BACKEND="cuda", PP_RF_TRAVERSAL=args.traversal,
               PP_RF_PROFILE="0", PP_RF_PROGRESS="1", PP_RF_CUDA_THRESHOLD=str(args.node_threshold))
    record = dict(status="running", backend="cuda", command=command, data_sha256=sha(data),
                  binary_sha256=sha(args.binary), seed=args.seed, traversal=args.traversal,
                  trees=args.trees, max_depth=args.depth, mtry=args.mtry, bootstrap=args.bootstrap,
                  cpu_workers=args.threads, node_threshold=args.node_threshold)
    manifest = output / f"{name}.json"
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    print(f"[Train {name}] data={data}, trees={args.trees}, depth={args.depth or 'unlimited'}, "
          f"mtry={args.mtry}, bootstrap={args.bootstrap}, threads={args.threads}, "
          f"node_threshold={args.node_threshold}\nLog: {prefix.with_suffix('.stdout')}", flush=True)
    try:
        run = run_live(command, env=env, log_path=prefix.with_suffix(".stdout"), timeout=args.timeout or None)
        record["returncode"] = run.returncode
        if run.returncode:
            raise RuntimeError(f"CUDA training failed ({run.returncode}); see {prefix.with_suffix('.stdout')}")
        metrics = next((json.loads(line[len("PP_METRICS "):]) for line in run.stdout.splitlines()
                        if line.startswith("PP_METRICS ")), None)
        cpu_only_expected = (args.node_threshold > 0 and metrics and
                             metrics.get("ranger_split_calls", 0) > 0 and
                             metrics.get("ranger_max_node_samples", args.node_threshold+1) <= args.node_threshold and
                             metrics.get("cuda_split_calls") == 0 and metrics.get("split_calls") == 0)
        if not metrics or metrics.get("backend") != "cuda" or (metrics.get("split_calls", 0) < 1 and not cpu_only_expected):
            raise RuntimeError("missing CUDA metrics or no GPU split calls")
        if args.node_threshold > 0:
            if (metrics.get("ranger_max_node_samples", args.node_threshold+1) > args.node_threshold or
                (metrics.get("split_calls", 0) > 0 and metrics.get("cuda_min_node_samples", 0) <= args.node_threshold)):
                raise RuntimeError("node threshold routing metrics are inconsistent")
        model, confusion = prefix.with_suffix(".forest"), prefix.with_suffix(".confusion")
        if not model.stat().st_size:
            raise RuntimeError("empty model")
        oob = None
        if args.bootstrap:
            if not confusion.stat().st_size:
                raise RuntimeError("empty OOB output")
            oob = float(confusion.read_text().splitlines()[0].rsplit(":", 1)[1])
            if not math.isfinite(oob) or not 0 <= oob <= 1:
                raise RuntimeError("invalid OOB error")
        record.update(status="passed", metrics=metrics, model_sha256=sha(model),
                      confusion_sha256=sha(confusion) if args.bootstrap else None, oob_error=oob)
    except Exception as error:
        if isinstance(error, subprocess.TimeoutExpired):
            def decoded(value):
                return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
            prefix.with_suffix(".stdout").write_text(decoded(error.stdout) + decoded(error.stderr))
        record.update(status="failed", error=str(error))
        raise
    finally:
        manifest.write_text(json.dumps(record, indent=2) + "\n")
    print(f"PASS {name}: CUDA grow={metrics['grow_ms']:.2f} ms, OOB error={oob if oob is not None else 'N/A (bootstrap off)'}", flush=True)
    return record
