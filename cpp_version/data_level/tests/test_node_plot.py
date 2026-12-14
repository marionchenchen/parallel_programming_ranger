"""Validate pooling and experiment compatibility without plotting dependencies."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import csv
import json
import tempfile
import unittest


from plot_node_benchmark import aggregate


class NodePlotTests(unittest.TestCase):
    def fixture(self, root, name, cpu, cuda, seed=42):
        folder = root / name
        folder.mkdir()
        manifest = dict(status="passed", cpu_backend="ranger", cpu_baseline="single-thread ranger native findBestSplit", data_sha256="same-data",
                        binary_sha256="same-binary", sizes=[3000], seed=seed, mtry=8, repeats=3, warmup=2)
        (folder / "manifest.json").write_text(json.dumps(manifest))
        with (folder / "runs.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["samples", "repeat", "ranger_ms", "cuda_ms"])
            for index, (c, g) in enumerate(zip(cpu, cuda)):
                writer.writerow([3000, index, c, g])
        return folder

    def test_pool_raw_timings_and_report_round_variation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = self.fixture(root, "one", [1, 2, 9], [2, 4, 6])
            two = self.fixture(root, "two", [3, 4, 5], [1, 2, 3])
            _, raw, rows = aggregate([one, two])
        self.assertEqual(len(raw), 6)
        self.assertEqual(rows[0]["ranger_median_ms"], 3.5)
        self.assertEqual(rows[0]["cuda_median_ms"], 2.5)
        self.assertEqual(rows[0]["speedup"], 1.4)
        self.assertEqual(rows[0]["round_speedup_min"], 0.5)
        self.assertEqual(rows[0]["round_speedup_max"], 2)
        self.assertEqual(rows[0]["ranger_mean_ms"], 4)
        self.assertEqual(rows[0]["cuda_mean_ms"], 3)
        self.assertAlmostEqual(rows[0]["mean_speedup"], 4 / 3)
        self.assertEqual(rows[0]["median_speedup"], 1.4)
        self.assertEqual(rows[0]["round_mean_speedup_min"], 1)
        self.assertEqual(rows[0]["round_mean_speedup_max"], 2)

    def test_single_run_mean_speedup_is_ratio_of_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            one = self.fixture(Path(tmp), "one", [1, 2, 9], [2, 4, 6])
            _, _, rows = aggregate([one])
        row = rows[0]
        self.assertEqual(row["ranger_mean_ms"], 4)
        self.assertEqual(row["cuda_mean_ms"], 4)
        self.assertEqual(row["mean_speedup"], 1)
        self.assertEqual(row["median_speedup"], .5)
        self.assertNotAlmostEqual(row["mean_speedup"], (.5 + .5 + 1.5) / 3)

    def test_reject_mixed_seeds_instead_of_silently_pooling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = self.fixture(root, "one", [1, 2, 3], [2, 3, 4])
            two = self.fixture(root, "two", [1, 2, 3], [2, 3, 4], seed=17)
            with self.assertRaisesRegex(ValueError, "different seed"):
                aggregate([one, two])

    def test_reject_duplicate_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.fixture(Path(tmp), "one", [1, 2, 3], [2, 3, 4])
            path = folder / "runs.csv"
            text = path.read_text().replace("3000,1,", "3000,0,")
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                aggregate([folder])

    def test_native_ranger_columns_and_reject_reference_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = self.fixture(root, "native", [1, 2, 3], [2, 3, 4])
            _, raw, rows = aggregate([native])
            self.assertEqual(rows[0]["ranger_median_ms"], 2)
            self.assertNotIn("cpu_reference_median_ms", rows[0])
            self.assertIn("ranger_ms", raw[0])
            reference = self.fixture(root, "reference", [1, 2, 3], [2, 3, 4])
            path = reference / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest.update(cpu_backend="cpu_reference")
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "ranger CPU baseline required"):
                aggregate([native, reference])


if __name__ == "__main__":
    unittest.main()
