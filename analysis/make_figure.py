"""Fig. 1: centre-frequency trajectories over 1600 steps from the low-band start, seed 0.

Usage: python analysis/make_figure.py [output.pdf]
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "results"
R = [json.loads(l) for l in (ROOT / "results.jsonl").read_text().splitlines() if l.strip()]

def find(method, target, flr, lam):
    for r in R:
        c = r["cfg"]
        if (c["task"], c["test"], c["steps"], c["seed"], c["init"], c["method"], c["target"], c["flr"], c["lam"]) == \
           ("gsc", True, 1600, 0, "lowband", method, target, flr, lam) and "frac" not in c: return r

arms = [("Euclidean", find("gabor", "-", 0.03, 0.0)), ("SWGP, saliency", find("gabor_swgp", "saliency", 0.003, 0.6)),
        ("SWGP, uniform", find("gabor_swgp", "uniform", 0.003, 0.6))]
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.55), sharey=True)
for a, (name, r) in zip(ax, arms):
    fc = np.load(ROOT / "traj" / f"{r['key']}.npz")["fc"]
    a.plot(np.linspace(0, 1600, len(fc)), fc / 1000, lw=0.45, color="0.15")
    a.axhspan(0.2, 1.3, color="0.85", lw=0)
    a.set_title(f"{name}\n{r['test_acc']:.1f}% / {r['test_acc_babble0']:.1f}%", fontsize=6.5)
    a.set_xlabel("step"); a.set_xticks([0, 800, 1600]); a.set_ylim(0, 8)
ax[0].set_ylabel("centre frequency (kHz)")
fig.tight_layout(pad=0.25, w_pad=0.3)
out = sys.argv[1] if len(sys.argv) > 1 else "fig_traj.pdf"
fig.savefig(out); print("saved", out, "from runs", [r["key"] for _, r in arms])
