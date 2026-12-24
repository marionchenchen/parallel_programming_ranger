"""Native ranger with several CPU threads on the datasets of experiment 2.

Usage: python experiments/hybrid/ranger_threads.py THREADS REPS WORK_DIR [RESULTS]
RESULTS is the output folder of ./run_hybrid_exps.sh full, whose one-thread forests are the reference
(default results/hybrid/full). The table is written next to it.
ranger's profile needs one thread, so growing is timed from its own progress messages. Building the
sort index is single-threaded; its time is taken from the one-thread runs in results/hybrid/full/raw.csv.
"""
import csv, filecmp, math, os, subprocess, sys, time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
threads, reps, work = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]).resolve()
work.mkdir(parents=True, exist_ok=True)
full = Path(sys.argv[4]).resolve() if len(sys.argv) > 4 else root / "results/hybrid/full"
suffix = full.name.removeprefix("full")  # "-local" keeps the team's table
out = full.parent / f"ranger_{threads}_threads{suffix}.csv"
data = {"covertype": root / "data_prepare/data/prepared/train_500000.csv",
        **{d: root / f"data/table1/{d}/rows_500000.csv" for d in ("poker", "pamap2", "intrusion")}}
setup = {r["dataset"]: float(r["total_s"]) - float(r["grow_s"])
         for r in csv.DictReader((full / "raw.csv").open()) if r["method"] == "ranger"}
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "threads", "rep", "grow_s", "total_s", "forest_identical", "load_before"])
    for rep in range(1, reps + 1):
        for name, path in data.items():
            mtry = math.ceil(math.sqrt(len(path.open().readline().split(",")) - 1))
            load = os.getloadavg()[0]
            p = subprocess.Popen([root / "build-hybrid/ranger", "--file", path, "--depvarname", "label", "--ntree", "100",
                                  "--mtry", str(mtry), "--minbucket", "1", "--nthreads", str(threads), "--seed", "42",
                                  "--skipoob", "--write", "--verbose", "--outprefix", work / name],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            seen, log = {}, []
            for line in p.stdout:
                log.append(line)
                for key in ("Growing trees ..", "Computing prediction error"):
                    if line.startswith(key):
                        seen.setdefault(key, time.perf_counter())
            if p.wait() or len(seen) != 2:
                sys.exit("".join(log[-30:]))
            grow = seen["Computing prediction error"] - seen["Growing trees .."]
            forest = work / f"{name}.forest"
            same = filecmp.cmp(forest, full / f"work/{name}.reference", shallow=False)
            forest.unlink()
            w.writerow([name, threads, rep, f"{grow:.3f}", f"{grow + setup[name]:.3f}", int(same), f"{load:.1f}"])
            f.flush()
            print(f"{name:10} rep {rep}: grow {grow:.2f} s, total {grow + setup[name]:.2f} s, identical={same}, load {load:.1f}", flush=True)
