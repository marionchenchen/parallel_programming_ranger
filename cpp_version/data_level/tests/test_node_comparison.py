"""Keep version comparisons independent of changes in CPU baseline latency."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import unittest


from compare_node_backends import aggregate


class NodeComparisonTests(unittest.TestCase):
    def test_common_reference_preserves_direct_gpu_speedup(self):
        raw = [dict(version="original", samples="100", round="1", ranger_ms="10", cuda_ms="2"),
               dict(version="optimized", samples="100", round="1", ranger_ms="100", cuda_ms="1")]
        row = aggregate(raw, [100], 1)[0]
        self.assertEqual(row["ranger_median_ms"], 55)
        self.assertEqual(row["original_speedup"], 27.5)
        self.assertEqual(row["optimized_speedup"], 55)
        self.assertEqual(row["original_matched_speedup"], 5)
        self.assertEqual(row["optimized_matched_speedup"], 100)
        self.assertEqual(row["optimized_speedup"] / row["original_speedup"], row["optimized_vs_original"])

    def test_pool_latencies_and_use_common_reference_within_each_round(self):
        raw = []
        for rnd, old_cpu, new_cpu, old_gpu, new_gpu in [(1, 10, 100, 2, 1), (2, 20, 200, 10, 5)]:
            for version, cpu, gpu in [("original", old_cpu, old_gpu), ("optimized", new_cpu, new_gpu)]:
                raw.append(dict(version=version, samples="100", round=str(rnd), ranger_ms=str(cpu), cuda_ms=str(gpu)))
        row = aggregate(raw, [100], 2)[0]
        self.assertEqual(row["ranger_median_ms"], 60)
        self.assertEqual(row["original_cuda_ms"], 6)
        self.assertEqual(row["optimized_cuda_ms"], 3)
        self.assertEqual(row["original_speedup"], 10)
        self.assertEqual(row["optimized_speedup"], 20)
        self.assertEqual(row["original_round_speedup_min"], 11)
        self.assertEqual(row["original_round_speedup_max"], 27.5)
        self.assertEqual(row["optimized_round_speedup_min"], 22)
        self.assertEqual(row["optimized_round_speedup_max"], 55)


if __name__ == "__main__":
    unittest.main()
