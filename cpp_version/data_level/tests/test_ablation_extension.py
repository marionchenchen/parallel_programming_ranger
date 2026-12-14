
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import json
import tempfile
import unittest


from benchmark_node_ablation import VARIANTS, summarize
from extend_node_ablation import CANONICAL_VARIANTS, COMBINATIONS, resolve_reference


class ExtensionTests(unittest.TestCase):
    def test_resolve_seven_variant_base_to_original_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, extended = root / "original", root / "extended"
            original.mkdir(); extended.mkdir()
            (original / "manifest.json").write_text(json.dumps(dict(status="passed", variants=CANONICAL_VARIANTS)))
            variants = dict(CANONICAL_VARIANTS, workspace_blockscan=[1, 1, 0, 0])
            (extended / "manifest.json").write_text(json.dumps(dict(status="passed", variants=variants, base=str(original))))
            folder, meta = resolve_reference(extended)
            self.assertEqual(folder, original.resolve())
            self.assertEqual(meta["variants"], CANONICAL_VARIANTS)

    def test_reject_reference_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps(dict(status="passed", variants={}, base=str(root))))
            with self.assertRaisesRegex(ValueError, "cycle"):
                resolve_reference(root)

    def test_three_new_combinations_preserve_seven_previous_curves(self):
        reference = [dict(samples=5000, variant=name, round=rnd, cuda_ms=6, ranger_ms=12)
                     for name in VARIANTS for rnd in range(1, 4)]
        seven = dict(VARIANTS, workspace_blockscan=COMBINATIONS["workspace_blockscan"])
        previous = reference + [dict(samples=5000, variant="workspace_blockscan", round=rnd, cuda_ms=3, ranger_ms=99)
                                for rnd in range(1, 4)]
        old = summarize(previous, [5000], 3, variants=seven, reference_records=reference)[0]
        ten = dict(seven, **{name: flags for name, flags in COMBINATIONS.items() if sum(flags) == 3})
        self.assertEqual(COMBINATIONS["workspace_blockscan_rank"], (1, 1, 1, 0))
        self.assertEqual(COMBINATIONS["workspace_blockscan_histogram"], (1, 1, 0, 1))
        self.assertEqual(COMBINATIONS["workspace_rank_histogram"], (1, 0, 1, 1))
        added = [dict(samples=5000, variant=name, round=rnd, cuda_ms=2, ranger_ms=1000)
                 for name in ten if name not in seven for rnd in range(1, 4)]
        result = summarize(previous + added, [5000], 3, variants=ten, reference_records=reference)[0]
        for key, value in old.items():
            self.assertEqual(result[key], value)
        self.assertEqual(result["workspace_blockscan_rank_speedup_vs_ranger"], 6)
        self.assertEqual(len(ten), 10)


if __name__ == "__main__":
    unittest.main()
