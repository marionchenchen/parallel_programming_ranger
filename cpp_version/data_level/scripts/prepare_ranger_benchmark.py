"""Copy the native core for an isolated benchmark; grant access without changing search code."""


from pathlib import Path
import sys

root, output = map(Path, sys.argv[1:])
source = root / "src"
output.mkdir(parents=True, exist_ok=True)
for path in source.glob("*.h"):
    text = path.read_text()
    if path.name == "TreeClassification.h":
        marker = "class TreeClassification: public Tree {"
        if text.count(marker) != 1:
            raise RuntimeError("ranger TreeClassification declaration changed")
        text = "namespace pp {class RangerNodeBenchmark;}\n" + text.replace(
            marker, marker + "\n  friend class pp::RangerNodeBenchmark;", 1)
    (output / path.name).write_text(text)
for name in ("Data", "Tree", "TreeClassification", "utility"):
    (output / f"{name}.cpp").write_text((source / f"{name}.cpp").read_text())
