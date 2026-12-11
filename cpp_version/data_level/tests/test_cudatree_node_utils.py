
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import unittest
import numpy as np


from cudatree_node_utils import prepare_node, validate_result


class CudaTreeNodeTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0, 1, 2, 3]], dtype=np.float32)
        self.y = np.array([0, 0, 1, 1], dtype=np.uint8)
        self.ids = np.array([3, 0, 2, 1], dtype=np.uint32)

    def test_native_sorted_input_and_known_gini(self):
        ordered, best = prepare_node(self.x, self.y, self.ids, [0])
        np.testing.assert_array_equal(ordered[0], [0, 1, 2, 3])
        self.assertEqual(best, 0)
        self.assertEqual(validate_result(self.x, self.y, self.ids, (0, 1.5, 1, 0), best), (0, 2))

    def test_reject_partition_and_nonoptimal_score(self):
        with self.assertRaisesRegex(ValueError, "partition"):
            validate_result(self.x, self.y, self.ids, (0, 1.5, 0, 0), 0)
        with self.assertRaisesRegex(ValueError, "Gini"):
            validate_result(self.x, self.y, self.ids, (0, 0.5, 0, 1 / 3), 0)

    def test_native_threshold_tolerance(self):
        x = np.array([[0, 0.000001, 1, 1]], dtype=np.float32)
        _, best = prepare_node(x, np.array([0, 1, 1, 1]), self.ids, [0])
        self.assertAlmostEqual(best, 0.25)


if __name__ == "__main__":
    unittest.main()
