
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import unittest


from benchmark_transfer_preparation import VARIANTS, summarize


class TransferSummaryTests(unittest.TestCase):
    def records(self):
        return [dict(samples=5000, variant=name, round=rnd, cuda_ms=scale * factor)
                for name, scale in zip(VARIANTS, [6, 3, 2, 1])
                for rnd, factor in enumerate([1, 2, 6], 1)]

    def test_mean_and_shared_ranger_and_same_session_control(self):
        row = summarize(self.records(), [dict(samples=5000, ranger_shared_ms=36)])[0]
        self.assertEqual(row['all_cuda_ms'], 18)
        self.assertEqual(row['all_speedup_vs_ranger'], 2)
        self.assertEqual(row['all_pinned_speedup_vs_all_four'], 2)
        self.assertEqual(row['all_gpu_validation_speedup_vs_all_four'], 3)
        self.assertEqual(row['all_plan_cache_speedup_vs_all_four'], 6)
        self.assertGreater(row['all_cuda_std_ms'], 0)

    def test_missing_duplicate_invalid_measurements(self):
        rows = self.records()
        for bad in [rows[:-1], rows + [rows[0]], [dict(r, cuda_ms=0) if i == 0 else r for i,r in enumerate(rows)]]:
            with self.assertRaises(ValueError): summarize(bad, [dict(samples=5000, ranger_shared_ms=36)])


if __name__ == '__main__': unittest.main()
