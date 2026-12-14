"""Small independent raw-file fixtures guard against label/timestamp leakage."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import csv
import gzip
import json
import tempfile
import unittest
import zipfile


from prepare_benchmark_datasets import prepare

class PreparationTests(unittest.TestCase):
    def test_covertype_width_target_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "source.zip"
            raw = "\n".join(",".join([str(100 + i)] * 54 + [str(1 + i % 2)]) for i in range(6)) + "\n"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("covtype.data.gz", gzip.compress(raw.encode()))
            first = prepare("covertype", archive, root / "one", [4], 17, 1)[0]
            second = prepare("covertype", archive, root / "two", [4], 17, 1)[0]
            self.assertEqual(first["csv_sha256"], second["csv_sha256"])
            self.assertEqual(first["source_rows"], 6)
            with Path(first["csv"]).open() as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(len(r) == 55 for r in rows))
            self.assertTrue(all(float(v) >= 100 for r in rows[1:] for v in r[:-1]))
            self.assertEqual(set(r[-1] for r in rows[1:]), {"0", "1"})

    def test_pamap_timestamp_excluded_and_missing_imputation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); archive = root / "source.zip"
            rows = []
            for i, first in enumerate(["NaN", "10", "30"]):
                sensors = [first, "NaN"] + [str(100 + j) for j in range(50)]
                rows.append(" ".join([str(9999 + i), str(i % 2)] + sensors))
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("PAMAP2_Dataset/Protocol/subject101.dat", "\n".join(rows) + "\n")
            m = prepare("pamap2", archive, root, [3], 17, 1)[0]
            self.assertEqual(m["features"], 52)
            self.assertEqual(m["imputed_values"], 4)
            self.assertEqual(m["imputation_medians"][:2], [20, 0])
            with Path(m["csv"]).open() as f:
                data = list(csv.reader(f))[1:]
            self.assertEqual(sorted(float(r[0]) for r in data), [10, 20, 30])
            self.assertTrue(all(float(r[1]) == 0 and len(r) == 53 for r in data))

    def test_intrusion_categorical_encoding_target_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); archive = root / "source.gz"
            rows = []
            for protocol, label in [("udp", "attack."), ("tcp", "normal."), ("tcp", "attack.")]:
                values = ["7"] * 41
                values[1:4] = [protocol, "http", "SF"]
                rows.append(",".join(values + [label]))
            with gzip.open(archive, "wt") as f:
                f.write("\n".join(rows) + "\n")
            m = prepare("intrusion", archive, root, [3], 17, 1)[0]
            self.assertEqual(m["category_maps"][1], {"tcp": 0, "udp": 1})
            self.assertEqual(m["label_map"], {"attack": 0, "normal": 1})
            with Path(m["csv"]).open() as f:
                data = list(csv.reader(f))[1:]
            self.assertTrue(all(len(r) == 42 and float(r[40]) == 7 for r in data))
            self.assertEqual(set(r[-1] for r in data), {"0", "1"})

if __name__ == "__main__":
    unittest.main()
