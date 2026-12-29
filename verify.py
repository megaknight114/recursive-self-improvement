"""Recompute the headline quantities from archived evidence. Run with Python 3.10+."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O to enable the checks.")

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))

for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    checksum, filename = line.split("  ", 1)
    assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == checksum, filename

curve = rows("math/full512_curve/curve512.csv")
reference = read("math/full512_curve/summary.json")
assert len(curve) == len(reference["trajectory"]) == 21
for i, (row, orig) in enumerate(zip(curve, reference["trajectory"])):
    assert int(row["round"]) == orig["round"] == i
    assert int(row["n"]) == orig["n"] == 512
    assert int(row["correct"]) == orig["correct"]
    assert int(row["correct"])/512 == float(row["accuracy"])
joint = reference["pooled"]
assert joint["correct"]/joint["n"] == joint["accuracy"]
print("Initial, sequential, pooled:", curve[0]["correct"], curve[-1]["correct"], joint["correct"], "out of 512")
robot = read("robot/results/comparison_summary.json")
assert robot["sequential_successes"] - robot["pooled_successes"] == robot["sequential_only_successes"] - robot["pooled_only_successes"]
print("MetaWorld, sequential and pooled:", robot["sequential_successes"], robot["pooled_successes"], "out of", robot["heldout_states"])
assert all(read("theory/rsi_bellman_probe_results.json")["checks"].values())
