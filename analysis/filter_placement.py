"""Table III of the letter: where the filters end up, and how that relates to accuracy under low-band babble.

Usage: python analysis/filter_placement.py
Needs scipy for the rank correlations.
"""
import json, collections
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1] / "results"
R = [json.loads(l) for l in (ROOT / "results.jsonl").read_text().splitlines() if l.strip()]
EDGE = 2000.0   # Hz; the babble is low-pass filtered at 1.7 kHz

best = {}       # tuned settings, ties to the later trial (see make_tables.py)
for r in R:
    c = r["cfg"]
    if c["task"] == "gsc" and not c["test"]:
        k, v = (c["method"], c["init"]), (r["val_score"], c["flr"], c["lam"]); best[k] = max(best.get(k, v), v)

runs = collections.defaultdict(list)
for r in R:
    c = r["cfg"]
    if not (c["task"] == "gsc" and c["test"] and c["K"] == 40 and c["backbone"] == "ecapa" and c["C"] == 256): continue
    if c["method"] not in ("gabor", "gabor_riem", "gabor_qtu"): continue
    if (c["flr"], c["lam"]) != best[(c["method"], c["init"])][1:]: continue
    p = ROOT / "traj" / f"{r['key']}.npz"
    if not p.exists(): continue
    z = np.load(p); fc = z["fc"]; steps = np.linspace(0, c["steps"], len(fc)); above = (fc > EDGE).sum(1)
    runs[(c["steps"], c.get("frac", 1.0), c["init"], c["method"], c["target"])].append(dict(
        n=int(above[-1]), median=float(np.median(fc[-1])), bw=float(np.median(z["sigma"])), first10=float(steps[np.argmax(above >= 10)]) if (above >= 10).any() else None,
        clean=r["test_acc"], b0=r["test_acc_babble0"]))

e = 2595 * np.log10(1 + np.array([60, 7800]) / 700); m = np.linspace(e[0], e[1], 42)[1:-1]
print(f"Mel initialisation: {(700 * (10 ** (m / 2595) - 1) > EDGE).sum()} of 40 centres above {EDGE:.0f} Hz\n")

ARMS = [("Euclidean", "lowband", "gabor", "-"), ("Riemannian", "lowband", "gabor_riem", "-"), ("QTU, saliency", "lowband", "gabor_qtu", "saliency"),
        ("QTU, uniform", "lowband", "gabor_qtu", "uniform"), ("QTU, Mel target", "lowband", "gabor_qtu", "mel"), ("Euclidean, Mel start", "mel", "gabor", "-")]
BUDGETS = [(400, 1.0), (1600, 1.0), (1600, 0.1), (6600, 1.0)]
print(f"Filters above {EDGE:.0f} Hz at the end (mean over seeds; range in brackets) and median centre and bandwidth after 1600 steps")
print(f"{'':22s}" + "".join(f"{f'{s} st, {f:.0%}':>16s}" for s, f in BUDGETS) + f"{'median Hz':>11s}{'step 10>2k':>12s}{'bw Hz':>8s}")
for name, init, m_, t in ARMS:
    row = f"{name:22s}"
    for s, f in BUDGETS:
        v = [x["n"] for x in runs[(s, f, init, m_, t)]]
        row += f"{np.mean(v):9.1f} [{min(v)}-{max(v)}]" if v else f"{'--':>16s}"
    v = runs[(1600, 1.0, init, m_, t)]; firsts = [x["first10"] for x in v if x["first10"] is not None]
    row += f"{np.mean([x['median'] for x in v]):11.0f}" + (f"{max(firsts):12.0f}" if len(firsts) == len(v) else f"{'never':>12s}") + f"{np.mean([x['bw'] for x in v]):8.0f}"
    print(row)

print("\nSpearman correlation over the low-band runs of each budget (filters above the edge vs accuracy)")
for s, f in BUDGETS:
    v = [x for (s_, f_, i, *_), xs in runs.items() if (s_, f_, i) == (s, f, "lowband") for x in xs]
    n = [x["n"] for x in v]
    r0, p0 = stats.spearmanr(n, [x["b0"] for x in v]); rc, pc = stats.spearmanr(n, [x["clean"] for x in v])
    print(f"  {s:5d} steps, {f:4.0%} data, {len(v)} runs:  0 dB rho={r0:+.2f} (p={p0:.1e})   clean rho={rc:+.2f} (p={pc:.1e})")
