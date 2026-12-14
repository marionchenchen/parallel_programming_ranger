"""Repository paths shared by training tools, experiments and tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "experiments/data_level"
for folder in [ROOT / "data_prepare", *sorted(p for p in EXPERIMENTS.iterdir() if p.is_dir())]:
    sys.path.insert(0, str(folder))
