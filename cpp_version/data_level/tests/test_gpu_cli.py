"""Check CLI failure reporting and CUDA enforcement without requiring a GPU."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import gzip
import zipfile
import os
import io
import threading
from contextlib import redirect_stdout


import gpu_common as gpu

class GpuCliTests(unittest.TestCase):
    def test_training_defaults_and_bootstrap_override(self):
        args = gpu.parser("train").parse_args([])
        self.assertEqual((args.rows, args.trees, args.depth, args.timeout), (0, 100, 0, 0))
        self.assertTrue(args.bootstrap)
        self.assertEqual((args.threads,args.node_threshold),(1,0))
        self.assertFalse(gpu.parser("train").parse_args(["--no-bootstrap"]).bootstrap)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "input.csv"
        self.data.write_text("x,label\n0,0\n1,1\n")
        self.binary = self.root / "binary"
        self.binary.write_text("fixture")
        self.args = gpu.parser("test").parse_args([
            "--data", str(self.data), "--binary", str(self.binary),
            "--output", str(self.root / "output")])
        self.data, self.output = gpu.prepare(self.args, "test")

    def test_runtime_failure_enforces_cuda_and_preserves_log(self):
        result = subprocess.CompletedProcess([], 255, "", "GPU unavailable")
        def failed_run(*args, **kwargs):
            kwargs["log_path"].write_text("GPU unavailable")
            return result
        with patch.dict("os.environ", {"PP_RF_BACKEND": "cpu"}), \
                patch.object(gpu, "run_live", side_effect=failed_run) as run:
            with self.assertRaisesRegex(RuntimeError, "CUDA training failed"):
                gpu.train(self.args, self.data, self.output, "cuda")
        self.assertEqual(run.call_count, 1)  # no retry or fallback
        self.assertEqual(run.call_args.kwargs["env"]["PP_RF_BACKEND"], "cuda")
        self.assertEqual((self.output / "cuda.stdout").read_text(), "GPU unavailable")
        self.assertEqual(json.loads((self.output / "cuda.json").read_text())["status"], "failed")

    def test_timeout_preserves_partial_output_and_fails(self):
        error = subprocess.TimeoutExpired([], 1, output=b"partial stdout", stderr=b"GPU timeout")
        with patch.object(gpu, "run_live", side_effect=error):
            with self.assertRaises(subprocess.TimeoutExpired):
                gpu.train(self.args, self.data, self.output, "cuda")
        self.assertIn("partial stdout", (self.output / "cuda.stdout").read_text())
        self.assertEqual(json.loads((self.output / "cuda.json").read_text())["status"], "failed")

    def test_successful_process_with_cpu_metrics_is_rejected(self):
        result = subprocess.CompletedProcess([], 0, 'PP_METRICS {"backend":"cpu","split_calls":1}\n', "")
        with patch.object(gpu, "run_live", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "CUDA metrics"):
                gpu.train(self.args, self.data, self.output, "cuda")

    def test_no_bootstrap_uses_all_samples_and_does_not_report_oob(self):
        self.args.bootstrap = False
        self.data.write_text(",".join([f"x{i}" for i in range(54)] + ["label"]) + "\n")
        self.args.mtry = None
        self.args.output = self.root / "no-bootstrap"
        data, output = gpu.prepare(self.args, "train")
        self.assertEqual(self.args.mtry, 7)

        def run(command, **kwargs):
            self.assertIn("--noreplace", command)
            self.assertIn("--skipoob", command)
            self.assertEqual(command[command.index("--fraction") + 1], "1")
            self.assertEqual(command[command.index("--maxdepth") + 1], "0")
            self.assertIsNone(kwargs["timeout"])
            (output / "cuda.forest").write_bytes(b"forest fixture")
            return subprocess.CompletedProcess(command, 0,
                'PP_METRICS {"backend":"cuda","split_calls":1,"grow_ms":1}\n', "")

        with patch.object(gpu, "run_live", side_effect=run):
            record = gpu.train(self.args, data, output, "cuda")
        self.assertIsNone(record["oob_error"])
        self.assertIsNone(record["confusion_sha256"])

    def test_default_bootstrap_samples_with_replacement_and_reports_oob(self):
        def run(command, **kwargs):
            self.assertNotIn("--noreplace", command)
            self.assertNotIn("--skipoob", command)
            self.assertEqual(command[command.index("--fraction") + 1], "1")
            (self.output / "cuda.forest").write_bytes(b"forest fixture")
            (self.output / "cuda.confusion").write_text("Overall OOB prediction error: 0.25\n")
            return subprocess.CompletedProcess(command, 0,
                'PP_METRICS {"backend":"cuda","split_calls":1,"grow_ms":1}\n', "")

        with patch.object(gpu, "run_live", side_effect=run):
            record = gpu.train(self.args, self.data, self.output, "cuda")
        self.assertTrue(record["bootstrap"])
        self.assertEqual(record["oob_error"], 0.25)
        self.assertEqual(record["confusion_sha256"], gpu.sha(self.output / "cuda.confusion"))

    def test_worker_count_and_threshold_reach_binary_and_manifest(self):
        self.args.threads=8
        self.args.node_threshold=10000
        self.args.bootstrap=False
        def run(command,**kwargs):
            self.assertEqual(command[command.index('--nthreads')+1],'8')
            self.assertEqual(kwargs['env']['PP_RF_CUDA_THRESHOLD'],'10000')
            (self.output/'cuda.forest').write_bytes(b'forest fixture')
            metrics=dict(backend='cuda',split_calls=2,cuda_split_calls=2,ranger_split_calls=3,
                         cuda_min_node_samples=10001,ranger_max_node_samples=10000,grow_ms=1)
            return subprocess.CompletedProcess(command,0,'PP_METRICS '+json.dumps(metrics)+'\n','')
        with patch.object(gpu,'run_live',side_effect=run):
            record=gpu.train(self.args,self.data,self.output,'cuda')
        self.assertEqual((record['cpu_workers'],record['node_threshold']),(8,10000))

    def test_threshold_can_intentionally_route_all_small_nodes_to_ranger(self):
        self.args.node_threshold=10000
        self.args.bootstrap=False
        def run(command,**kwargs):
            (self.output/'cuda.forest').write_bytes(b'forest fixture')
            metrics=dict(backend='cuda',split_calls=0,cuda_split_calls=0,ranger_split_calls=3,
                         ranger_max_node_samples=10000,grow_ms=1)
            return subprocess.CompletedProcess(command,0,'PP_METRICS '+json.dumps(metrics)+'\n','')
        with patch.object(gpu,'run_live',side_effect=run):
            record=gpu.train(self.args,self.data,self.output,'cuda')
        self.assertEqual(record['status'],'passed')

    def test_missing_subset_is_prepared_at_the_selected_dataset_path(self):
        archive = self.root / "covertype.zip"
        raw = "\n".join(",".join([str(i)] * 54 + [str(1 + i % 2)]) for i in range(6)) + "\n"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("covtype.data.gz", gzip.compress(raw.encode()))
        args = gpu.parser("test").parse_args([
            "--dataset", "covertype", "--rows", "6", "--binary", str(self.binary),
            "--output", str(self.root / "prepared-output")])
        with patch.object(gpu, "ROOT", self.root), patch.object(gpu, "download", return_value=archive):
            data, _ = gpu.prepare(args, "test")
        self.assertEqual(data, self.root / "data/table1/covertype/rows_6.csv")
        self.assertEqual(len(data.read_text().splitlines()), 7)
        self.assertEqual(gpu.sha(data), json.loads(data.with_suffix(".json").read_text())["csv_sha256"])

    def test_full_covertype_preserves_all_rows_and_source_order(self):
        archive = self.root / "full.zip"
        rows = [",".join([str(i)] * 54 + [str(1 + i % 2)]) for i in range(6)]
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("covtype.data.gz", gzip.compress(("\n".join(rows) + "\n").encode()))
        metadata = gpu.prepare_full_covertype(archive, self.root, expected_rows=6)
        data = self.root / "covertype/rows_6.csv"
        self.assertEqual(data.read_text().splitlines()[1:], rows)
        self.assertEqual(metadata["rows"], 6)
        self.assertEqual(metadata["classes"], 2)
        self.assertEqual(gpu.sha(data), metadata["csv_sha256"])
        with self.assertRaisesRegex(ValueError, "expected 7"):
            gpu.prepare_full_covertype(archive, self.root, expected_rows=7)
        self.assertFalse((self.root / "covertype/rows_7.csv").exists())
        self.assertFalse((self.root / "covertype/rows_7.csv.tmp").exists())

    def test_live_output_is_visible_before_process_finishes(self):
        release = self.root / "release"
        log = self.root / "live.log"
        visible = threading.Event()
        done = threading.Event()
        errors = []

        class Display(io.StringIO):
            def write(self, text):
                result = super().write(text)
                if "ready" in self.getvalue():
                    visible.set()
                return result

        code = ("import sys,time; from pathlib import Path; "
                "sys.stdout.write('ready'); sys.stdout.flush(); "
                f"p=Path({str(release)!r})\n"
                "while not p.exists(): time.sleep(0.01)\n"
                "print(' done', file=sys.stderr, flush=True)")

        def worker():
            try:
                gpu.run_live([sys.executable, "-c", code], env=os.environ.copy(), log_path=log, timeout=5)
            except BaseException as error:
                errors.append(error)
            finally:
                done.set()

        with redirect_stdout(Display()) as display:
            thread = threading.Thread(target=worker)
            thread.start()
            try:
                self.assertTrue(visible.wait(3), "output was buffered until process completion")
                self.assertFalse(done.is_set())
                self.assertEqual(log.read_text(), "ready")
            finally:
                release.touch()
                thread.join(timeout=6)
        self.assertFalse(errors)
        self.assertTrue(done.is_set())
        self.assertEqual(log.read_text(), display.getvalue())
        self.assertIn("done", log.read_text())

    def test_live_timeout_kills_child_and_keeps_output(self):
        log = self.root / "timeout.log"
        code = "import time; print('started', flush=True); time.sleep(10)"
        with redirect_stdout(io.StringIO()), self.assertRaises(subprocess.TimeoutExpired):
            gpu.run_live([sys.executable, "-c", code], env=os.environ.copy(), log_path=log, timeout=0.5)
        self.assertIn("started", log.read_text())


if __name__ == "__main__":
    unittest.main()
