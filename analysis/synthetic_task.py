"""Synthetic-task results quoted in the letter (8 Gabor filters, 400 steps, 3 seeds)."""
import json, sys, collections
from pathlib import Path
import numpy as np

PATH = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "results.jsonl")
acc = collections.defaultdict(list)
for r in map(json.loads, PATH.read_text().splitlines()):
    c = r["cfg"]
    if c["task"] == "toy": acc[(c["init"], c["method"], c["flr"], c["target"])].append(r["test_acc"])
print(f"{'init':8s} {'method':12s} {'filter lr':>9s} {'target':9s} test accuracy (mean, per seed)")
for (init, m, flr, t), v in sorted(acc.items()):
    print(f"{init:8s} {m:12s} {flr:9g} {t:9s} {np.mean(v):5.1f}  {[round(x, 1) for x in v]}")
