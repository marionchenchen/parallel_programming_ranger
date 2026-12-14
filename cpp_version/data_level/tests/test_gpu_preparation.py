
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import unittest


from benchmark_gpu_preparation import MODES, SIZES, summarize_runs


class GpuPreparationSummaryTests(unittest.TestCase):
    def records(self):
        return [dict(samples=n, mode=mode, round=rnd, cuda_ms=scale * factor)
                for n in SIZES for mode, scale in zip(MODES, [6, 3, 2, 12, 4])
                for rnd, factor in enumerate([1, 2, 6], 1)]

    def test_three_round_mean_and_ratio_of_means(self):
        rows = summarize_runs(self.records())
        self.assertEqual(len(rows), 24)
        for row in rows:
            self.assertEqual(row["all_cuda_ms"], 18)
            self.assertEqual(row["gpu_prepare_host_cuda_ms"], 9)
            self.assertEqual(row["host_vs_all"], 2)
            self.assertEqual(row["resident_vs_all"], 3)
            self.assertEqual(row["lifecycle_vs_all"], 3)
            self.assertGreater(row["all_cuda_std_ms"], 0)

    def test_reject_missing_duplicate_or_invalid_observations(self):
        records = self.records()
        for bad in [records[:-1], records + [records[0]],
                    [dict(r, cuda_ms=0) if i == 0 else r for i, r in enumerate(records)]]:
            with self.assertRaises(ValueError):
                summarize_runs(bad)


if __name__ == "__main__":
    unittest.main()
