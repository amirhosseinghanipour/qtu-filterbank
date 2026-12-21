"""Rebuild Tables I and II of the letter from results/results.jsonl.

Usage: python analysis/make_tables.py [results/results.jsonl]

Each entry is the mean over seeds of the paired difference from Euclidean Gabor
started in the low band, +- the half-width of a 95% t interval. An asterisk marks
intervals that exclude zero (bold in the letter).
"""
import json, math, sys, collections
from pathlib import Path
import numpy as np

PATH = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "results.jsonl")
R = [json.loads(l) for l in PATH.read_text().splitlines() if l.strip()]
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}   # two-decimal t values, as used for the letter
METRICS = ("test_acc", "test_acc_babble10", "test_acc_babble0")
SWGP_DEFAULTS = dict(gamma=1.5, ema=0.9, decay=0.5)

# Filter settings chosen on the validation set (seed 100, 1600 steps). As in the benchmark,
# a tie goes to the later trial, i.e. the larger learning rate (Riemannian, low band: 0.01 and 0.03 tie).
best = {}
for r in R:
    c = r["cfg"]
    if c["task"] == "gsc" and not c["test"]:
        k, v = (c["method"], c["init"]), (r["val_score"], c["flr"], c["lam"])
        best[k] = max(best.get(k, v), v)

def runs(method, init, steps, frac=1.0, target=None):
    """Test runs of one arm, by seed, using the tuned settings."""
    out = {}
    for r in R:
        c = r["cfg"]
        if not (c["test"] and c["task"] == "gsc" and c["method"] == method and c["init"] == init and c["steps"] == steps
                and c.get("frac", 1.0) == frac and c["K"] == 40 and c["backbone"] == "ecapa" and c["C"] == 256): continue
        if method == "gabor_swgp" and (c["target"] != target or any(c[a] != v for a, v in SWGP_DEFAULTS.items())): continue
        if (method, init) in best and (c["flr"], c["lam"]) != best[(method, init)][1:]: continue
        out[c["seed"]] = r
    return out

def block(title, steps, frac, arms):
    base = runs("gabor", "lowband", steps, frac)
    print(f"\n{title}  (seeds {sorted(base)})")
    print(f"  {'Euclidean (accuracy %)':28s}" + "".join(f"{np.mean([r[m] for r in base.values()]):>18.2f}" for m in METRICS))
    for name, args in arms:
        v = runs(*args[:2], steps, frac, *args[2:]); line = f"  {name:28s}"
        for m in METRICS:
            d = np.array([v[s][m] - base[s][m] for s in sorted(v) if s in base])
            h = T95[len(d)] * d.std(ddof=1) / math.sqrt(len(d))
            line += f"{d.mean():>+10.2f} ± {h:4.2f}{'*' if abs(d.mean()) > h else ' '}"
        print(line)

LOW = [("Frozen", ("gabor_fixed", "lowband")), ("Riemannian", ("gabor_riem", "lowband")),
       ("SWGP, saliency", ("gabor_swgp", "lowband", "saliency")), ("SWGP, uniform", ("gabor_swgp", "lowband", "uniform")),
       ("SWGP, Mel target", ("gabor_swgp", "lowband", "mel"))]

print(f"{len(R)} runs, {sum(r['minutes'] for r in R) / 60:.1f} GPU-hours")
print("Tuned settings (validation accuracy, filter learning rate, lambda):")
for k in sorted(best): print(f"  {k[0]:12s}{k[1]:8s}", best[k])
print("\n=== Table I: limited training, 5 seeds")
for steps, frac, title in ((400, 1.0, "400 steps, all data"), (1600, 1.0, "1600 steps, all data"), (1600, 0.1, "1600 steps, 10% of the data")):
    block(title, steps, frac, LOW + [("Euclidean, Mel start", ("gabor", "mel"))])
print("\n=== Table II: full-length training (6600 steps), 3 seeds")
block("Low-band start", 6600, 1.0, LOW + [("SWGP, -align", ("gabor_swgp", "lowband", "no_align")),
                                         ("SWGP, -mod", ("gabor_swgp", "lowband", "no_mod"))])
block("Mel start or fixed features", 6600, 1.0, [("Euclidean", ("gabor", "mel")), ("Riemannian", ("gabor_riem", "mel")),
                                                 ("SWGP, saliency", ("gabor_swgp", "mel", "saliency")),
                                                 ("Frozen Gabor", ("gabor_fixed", "mel")), ("Log-Mel", ("logmel", "mel"))])
