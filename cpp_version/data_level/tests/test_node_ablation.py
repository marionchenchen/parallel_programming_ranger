
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import unittest


from benchmark_node_ablation import SIZES, VARIANTS, summarize


class AblationTests(unittest.TestCase):
    def fixture(self):
        return [dict(samples="5000", variant=name, ranger_ms=str(i + 1), cuda_ms=str(12 / (i + 1)))
                for i, name in enumerate(VARIANTS)]

    def test_exact_grid_and_independent_flags(self):
        self.assertEqual(SIZES, list(range(5000, 100001, 5000)) + [200000, 300000, 400000, 500000])
        self.assertEqual(len(SIZES), 24)
        self.assertEqual(VARIANTS["original"], (0, 0, 0, 0))
        self.assertEqual(VARIANTS["all"], (1, 1, 1, 1))
        for name in ["workspace", "blockscan", "rank", "histogram"]:
            self.assertEqual(sum(VARIANTS[name]), 1)

    def test_shared_reference_and_direct_speedup(self):
        row = summarize(self.fixture(), [5000])[0]
        self.assertEqual(row["ranger_shared_ms"], 3.5)
        self.assertEqual(row["all_cuda_ms"], 2)
        self.assertEqual(row["all_speedup_vs_ranger"], 1.75)
        self.assertEqual(row["all_matched_speedup"], 3)
        self.assertEqual(row["all_speedup_vs_original"], 6)
        for name in VARIANTS:
            self.assertAlmostEqual(row[f"{name}_speedup_vs_ranger"] / row["original_speedup_vs_ranger"],
                                   row[f"{name}_speedup_vs_original"])

    def test_reject_missing_and_duplicate_measurements(self):
        for records in [self.fixture()[:-1], self.fixture() + [self.fixture()[0]]]:
            with self.assertRaises(ValueError):
                summarize(records, [5000])

    def three_rounds(self):
        return [dict(samples="5000", variant=name, round=str(rnd), ranger_ms=str(cpu),
                     cuda_ms=str(gpu / (i + 1)))
                for rnd, cpu, gpu in [(1, 2, 1), (2, 4, 1), (3, 6, 10)]
                for i, name in enumerate(VARIANTS)]

    def test_three_rounds_average_latencies_not_speedups(self):
        row = summarize(self.three_rounds(), [5000], 3)[0]
        self.assertEqual(row["rounds"], 3)
        self.assertEqual(row["ranger_shared_ms"], 4)
        self.assertEqual(row["original_cuda_ms"], 4)
        self.assertEqual(row["original_speedup_vs_ranger"], 1)
        self.assertNotAlmostEqual(row["original_speedup_vs_ranger"], (2 + 4 + 0.6) / 3)
        self.assertAlmostEqual(row["original_cuda_std_ms"], 27 ** 0.5)
        self.assertEqual(row["original_cuda_min_ms"], 1)
        self.assertEqual(row["original_cuda_max_ms"], 10)
        self.assertAlmostEqual(row["all_speedup_vs_original"], 6)

    def test_reject_duplicate_round_even_with_correct_total_count(self):
        records = self.three_rounds()
        records[-1] = dict(records[-1], round="2")
        with self.assertRaises(ValueError):
            summarize(records, [5000], 3)

    def test_append_combination_preserves_the_existing_reference(self):
        previous = self.three_rounds()
        original = summarize(previous, [5000], 3)[0]
        variants = dict(VARIANTS, workspace_blockscan=(1, 1, 0, 0))
        added = [dict(samples="5000", variant="workspace_blockscan", round=rnd,
                      ranger_ms="1000", cuda_ms="2") for rnd in range(1, 4)]
        combined = summarize(previous + added, [5000], 3, variants=variants, reference_records=previous)[0]
        for key, value in original.items():
            self.assertEqual(combined[key], value)
        self.assertEqual(combined["workspace_blockscan_speedup_vs_ranger"], 2)
        self.assertEqual(combined["workspace_blockscan_matched_speedup"], 500)


if __name__ == "__main__":
    unittest.main()
