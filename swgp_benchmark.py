# %% [markdown]
# # SWGP benchmark: learnable filterbanks started from a poor initialisation
#
# Code for the letter "Quantile Transport Updates Speed Up the Recovery of Learnable Filterbanks from a Poor Initialisation".
#
# - Two initialisations: `lowband` (centres in 200-1300 Hz, the poor start) and `mel` (the usual start).
# - Every learnable method gets the same backbone, steps, augmentation and number of tuning trials. Settings are chosen on validation data only.
# - The noise test adds low-band babble to the test clips at a stated SNR; the speech itself is not filtered.
# - Speech Commands v2 uses the official splits.
#
# Finished runs are appended to `swgp_results/<preset>/results.jsonl` and skipped when the script is run again.
# Set `SWGP_PRESET=smoke` for a quick check of the whole pipeline.

# %%
import os, json, math, time, glob, shutil, tarfile, hashlib, urllib.request
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
import soundfile as sf

PRESET = os.environ.get("SWGP_PRESET", "full")      # "smoke" or "full"
STAGES = os.environ.get("SWGP_STAGES", "toy,tune,targets,gsc_main,budget").split(",")
TIME_BUDGET_H = float(os.environ.get("SWGP_HOURS", 1e9))  # stop launching new runs after this many hours
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FS = 16000

P = {
    "smoke": dict(seeds=[0], toy=30, tune=10, gsc=10, libri=10, bs=32, channels=64, big=96, ssl=5, budget=[(5, 1.0), (8, 0.5)], budget_seeds=[0]),
    "full":  dict(seeds=[0, 1, 2], toy=400, tune=1600, gsc=6600, libri=8000, bs=256, channels=256, big=512, ssl=1500,
                 budget=[(400, 1.0), (1600, 1.0), (1600, 0.1)], budget_seeds=[0, 1, 2, 3, 4]),
}[PRESET]

DATA = Path(os.environ.get("SWGP_DATA", "/tmp/swgp_data")); DATA.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("SWGP_OUT", "swgp_results")) / PRESET; (OUT / "traj").mkdir(parents=True, exist_ok=True)
RESULTS = OUT / "results.jsonl"
if not RESULTS.exists():                              # resume: merge every attached results file made with this preset
    old = []
    for f in glob.glob(os.environ.get("SWGP_RESUME", "/kaggle/input") + "/**/results.jsonl", recursive=True):
        rs = [json.loads(l) for l in open(f)]
        if any(r["cfg"]["task"] == "gsc" and r["cfg"]["steps"] == P["tune"] and not r["cfg"]["test"] for r in rs): old.append((len(rs), f, rs))
    merged = {}
    for n, f, rs in sorted(old, key=lambda o: o[0]):   # the larger file (later session) wins for repeated runs, including its tuning
        print("Resumed", n, "runs from", f); shutil.copytree(Path(f).parent / "traj", OUT / "traj", dirs_exist_ok=True)
        merged.update({r["key"]: r for r in rs})
    if merged: RESULTS.write_text("".join(json.dumps(r) + "\n" for r in merged.values())); print("Merged:", len(merged), "runs")
T0 = time.time()
print(PRESET, DEVICE, torch.__version__)

# %% [markdown]
# ## 1. Filterbanks
# Gabor and sinc filters share the parameters (centre frequency, bandwidth), so SWGP applies to both.
# Filters are analytic (quadrature pairs) and L2-normalised, followed by short-time smoothing and a 10 ms hop.
# The `leaf` variant adds learnable Gaussian pooling and learnable PCEN.
# These are re-implementations of SincNet and LEAF inside a shared pipeline, not the original code.

# %%
def hz2mel(f): return 2595 * np.log10(1 + np.asarray(f) / 700)
def mel2hz(m): return 700 * (10 ** (np.asarray(m) / 2595) - 1)

S_MIN, S_MAX, F_MIN, F_MAX = 30.0, 600.0, 50.0, 7900.0

def init_filters(kind, K):
    if kind == "mel":
        e = mel2hz(np.linspace(hz2mel(60), hz2mel(7800), K + 2))
        fc, bw = e[1:-1], (e[2:] - e[:-2]) / 2
        sig = bw / (2 * math.sqrt(math.log(2)))       # power response exp(-d^2/sigma^2): match half-power width
    elif kind == "lowband":
        fc, sig = np.linspace(200, 1300, K), np.full(K, 70.0)
    else:
        raise ValueError(kind)
    return torch.tensor(fc, dtype=torch.float32), torch.tensor(np.clip(sig, S_MIN, S_MAX), dtype=torch.float32)


class LogMel(nn.Module):
    def __init__(self, K):
        super().__init__()
        e, f = mel2hz(np.linspace(hz2mel(60), hz2mel(7800), K + 2)), np.linspace(0, FS / 2, 257)
        fb = np.stack([np.clip(np.minimum((f - e[k]) / (e[k + 1] - e[k]), (e[k + 2] - f) / (e[k + 2] - e[k + 1])), 0, None) for k in range(K)])
        self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))
        self.register_buffer("win", torch.hann_window(400))
    def forward(self, x):
        s = torch.stft(x, 512, 160, 400, self.win, return_complex=True).abs() ** 2
        return torch.log(self.fb @ s + 1e-5)


class FilterBank(nn.Module):
    N, HOP1, HOP2 = 401, 8, 20
    def __init__(self, K, shape="gabor", init="mel", leaf=False, learn=True):
        super().__init__()
        fc, sig = init_filters(init, K)
        self.shape, self.leaf, self.learn = shape, leaf, learn
        self.u = nn.Parameter(fc / (FS / 2), requires_grad=learn)          # centre frequency / Nyquist
        self.logs = nn.Parameter(torch.log(sig), requires_grad=learn)      # log bandwidth (Hz)
        self.register_buffer("t", (torch.arange(self.N) - self.N // 2) / FS)
        self.register_buffer("tp", torch.linspace(-1, 1, 51))
        self.pool_w = nn.Parameter(torch.full((K, 1), 0.4), requires_grad=leaf)
        if leaf:
            self.alpha = nn.Parameter(torch.full((K, 1), 0.96)); self.delta = nn.Parameter(torch.full((K, 1), 2.0))
            self.root = nn.Parameter(torch.full((K, 1), 2.0)); self.s = nn.Parameter(torch.full((K,), 0.04))
        self.logE = None
    def hz(self): return self.u * (FS / 2), self.logs.exp()
    @torch.no_grad()
    def project(self):
        self.u.clamp_(F_MIN / (FS / 2), F_MAX / (FS / 2)); self.logs.clamp_(math.log(S_MIN), math.log(S_MAX))
    def kernels(self):
        fc, sig = self.hz(); t = self.t[None]
        if self.shape == "gabor":
            env = torch.exp(-0.5 * (2 * math.pi * sig[:, None] * t) ** 2)
        else:                                          # sinc: rectangular band, half-width 0.83*sigma (same half-power width)
            hw = 0.8326 * sig[:, None]
            env = torch.sinc(2 * hw * t) * (0.54 + 0.46 * torch.cos(2 * math.pi * t * FS / self.N))
        env = env / env.norm(dim=1, keepdim=True)
        ph = 2 * math.pi * fc[:, None] * t
        return torch.cat([env * torch.cos(ph), env * torch.sin(ph)])[:, None]
    def forward(self, x):
        y = F.conv1d(x[:, None], self.kernels(), stride=self.HOP1, padding=self.N // 2)
        K = self.u.numel(); e = y[:, :K] ** 2 + y[:, K:] ** 2
        w = torch.exp(-0.5 * (self.tp[None] / self.pool_w.clamp(0.05, 1.0)) ** 2)
        e = F.conv1d(e, (w / w.sum(1, keepdim=True))[:, None], stride=self.HOP2, padding=25, groups=K)
        logE = torch.log(e + 1e-5)
        if self.training and self.learn and logE.requires_grad:
            logE.retain_grad(); self.logE = logE
        return self.pcen(logE) if self.leaf else logE
    def pcen(self, logE):
        E, T = logE.exp(), logE.shape[-1]; n = torch.arange(T, device=logE.device)
        s = self.s.clamp(0.01, 0.99)[:, None, None]
        lag = n[:, None] - n[None]
        W = torch.where(lag >= 0, s * (1 - s) ** lag.clamp(min=0), torch.zeros_like(s))
        first = (n == 0).float()[None, None]
        W = W + first * (1 - s) ** (n[None, :, None] + 1)   # exponential moving average, started at the first frame
        M = torch.einsum("kts,bks->bkt", W, E)
        a, r, d = self.alpha.clamp(0, 1), 1 / self.root.clamp(min=1), self.delta.clamp(min=1e-2)
        return (E / (1e-6 + M) ** a + d) ** r - d ** r

# %% [markdown]
# ## 2. SWGP
# After `loss.backward()`, the filter gradients are replaced by
# $g_k=(1-\alpha_k)\,\hat g_k+\lambda_t\,\alpha_k\,(f_k-\tau_k)$, with $\alpha_k=\tanh((f_k-\tau_k)^2/\sigma_k^2)$.
# The same gate is used for bandwidth. $\tau_k$ are the quantile barycentres of the saliency distribution.
#
# Implementation details: the saliency is averaged over batches (`ema`),
# the bandwidth update uses the same gate as Eq. (8), and $\lambda_t$ decays linearly (`decay`, `floor`).
#
# `target` options: `saliency` (full method), `no_align`, `no_mod`, and two controls that ignore the task: `mel`, `uniform`.
# If `mel` or `uniform` matches `saliency`, the benefit comes from spreading the filters, not from task information.

# %%
class SWGP:
    def __init__(self, fb, mode, lam=1.8, gamma=1.5, target="saliency", ema=0.9, decay=0.5, floor=0.05, total=1000):
        self.fb, self.mode, self.lam, self.gamma, self.target = fb, mode, lam, gamma, target
        self.ema, self.decay, self.floor, self.total, self.pdf, self.step = ema, decay, floor, total, None, 0
        dev = fb.u.device
        self.f = torch.linspace(0, FS / 2, 257, device=dev); self.win = torch.hann_window(512, device=dev)
        self.band = ((self.f >= 100) & (self.f <= 7800)).float()

    def batch_pdf(self, x, gZ):
        if self.target == "uniform": p = self.band.clone()
        elif self.target == "mel": p = self.band / (700 + self.f)
        else:
            L = torch.log(torch.stft(x, 512, 160, window=self.win, return_complex=True).abs() + 1e-3)
            p = self.band.clone()
            if self.target != "no_align":
                S = L.mean(-1); S = (S - S.mean(0)) / (S.std(0) + 1e-5)
                U = gZ.mean(-1); U = U - U.mean(0); U = U / (U.norm(dim=0) + 1e-20)
                p = p * ((U.T @ S) ** 2).mean(0)
            if self.target != "no_mod":
                m = L.std(-1).mean(0); p = p * (m - m.min()) ** 2
            p = F.avg_pool1d(p[None, None], 7, 1, 3)[0, 0] * self.band
            p = (p / (p.max() + 1e-20) + 1e-4 * self.band) ** self.gamma
        return p / p.sum()

    @torch.no_grad()
    def precondition(self, x):
        fb = self.fb; self.step += 1
        if self.mode == "euclid": return
        fc, sig = fb.hz(); g, gs = fb.u.grad, fb.logs.grad
        g = g * (sig / 200.0) ** 2
        if self.mode == "riem":
            fb.u.grad = g; return
        p = self.batch_pdf(x, fb.logE.grad.float())
        if not (torch.isfinite(p).all() and torch.isfinite(g).all() and torch.isfinite(gs).all()): return
        self.pdf = p if self.pdf is None else self.ema * self.pdf + (1 - self.ema) * p
        K, M = fc.numel(), 16
        q = (torch.arange(K * M, device=fc.device) + 0.5) / (K * M)
        cdf = torch.cumsum(self.pdf, 0); cdf = cdf / cdf[-1]
        Q = self.f[torch.searchsorted(cdf, q).clamp(max=256)].view(K, M)
        order = torch.argsort(fc); tau, sd = torch.empty_like(fc), torch.empty_like(fc)
        tau[order] = Q.mean(1); sd[order] = Q.std(1).clamp(S_MIN, S_MAX)
        w = fc - tau; a = torch.tanh((w / sig) ** 2)
        lam = self.lam * max(self.floor, 1 - self.step / max(1, self.decay * self.total)) if self.decay > 0 else self.lam
        ghat = g / (g.abs().max() + 1e-20) * sig
        gshat = gs / (gs.abs().max() + 1e-20)
        fb.u.grad = ((1 - a) * ghat + lam * a * w) / (FS / 2)
        fb.logs.grad = (1 - a) * gshat + lam * a * (sig - sd) / sig

# %% [markdown]
# ## 3. Backbones

# %%
class SE(nn.Module):
    def __init__(s, C):
        super().__init__(); s.f = nn.Sequential(nn.Conv1d(C, 64, 1), nn.ReLU(), nn.Conv1d(64, C, 1), nn.Sigmoid())
    def forward(s, x): return x * s.f(x.mean(-1, keepdim=True))

class Res2Block(nn.Module):
    def __init__(s, C, d, scale=8):
        super().__init__(); w = C // scale; s.scale = scale
        s.a = nn.Sequential(nn.Conv1d(C, C, 1), nn.ReLU(), nn.BatchNorm1d(C))
        s.c = nn.ModuleList(nn.Sequential(nn.Conv1d(w, w, 3, dilation=d, padding=d), nn.ReLU(), nn.BatchNorm1d(w)) for _ in range(scale - 1))
        s.b = nn.Sequential(nn.Conv1d(C, C, 1), nn.ReLU(), nn.BatchNorm1d(C), SE(C))
    def forward(s, x):
        p = s.a(x).chunk(s.scale, 1); out, y = [p[0]], 0
        for i, c in enumerate(s.c): y = c(p[i + 1] + y); out.append(y)
        return x + s.b(torch.cat(out, 1))

class ASP(nn.Module):
    def __init__(s, C):
        super().__init__(); s.a = nn.Sequential(nn.Conv1d(3 * C, 128, 1), nn.ReLU(), nn.BatchNorm1d(128), nn.Tanh(), nn.Conv1d(128, C, 1))
    def forward(s, h):
        mu, sd = h.mean(-1, keepdim=True), (h.var(-1, keepdim=True) + 1e-4).sqrt()
        w = s.a(torch.cat([h, mu.expand_as(h), sd.expand_as(h)], 1)).float().softmax(-1); h = h.float()
        m = (h * w).sum(-1); return torch.cat([m, ((w * (h - m[..., None]) ** 2).sum(-1) + 1e-4).sqrt()], 1)

def head(C, emb): return nn.Sequential(nn.BatchNorm1d(2 * C), nn.Linear(2 * C, emb), nn.BatchNorm1d(emb))

class ECAPA(nn.Module):
    def __init__(s, K, C, emb=192):
        super().__init__()
        s.i = nn.Sequential(nn.Conv1d(K, C, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(C))
        s.l = nn.ModuleList(Res2Block(C, d) for d in (2, 3, 4))
        s.m = nn.Sequential(nn.Conv1d(3 * C, 3 * C, 1), nn.ReLU()); s.p = ASP(3 * C); s.o = head(3 * C, emb); s.emb = emb
    def forward(s, x):
        x = s.i(x); hs = []
        for l in s.l: x = l(x); hs.append(x)
        return s.o(s.p(s.m(torch.cat(hs, 1))))

class TDNN(nn.Module):
    def __init__(s, K, C, emb=192):
        super().__init__()
        s.l = nn.ModuleList(nn.Sequential(nn.Conv1d(a, C, k, dilation=d, padding=d * (k // 2)), nn.BatchNorm1d(C), nn.ReLU())
                            for a, k, d in ((K, 5, 1), (C, 3, 2), (C, 3, 3)))
        s.se = SE(3 * C); s.p = ASP(3 * C); s.o = head(3 * C, emb); s.emb = emb
    def forward(s, x):
        a = s.l[0](x); b = s.l[1](a) + a; c = s.l[2](b) + b
        return s.o(s.p(s.se(torch.cat([a, b, c], 1))))

class StatsPool(nn.Module):                            # synthetic task only
    def __init__(s, K, C=0): super().__init__(); s.emb = 2 * K
    def forward(s, x): return torch.cat([x.mean(-1), (x.var(-1) + 1e-5).sqrt()], 1)


# name -> (filter shape, LEAF extras, gradient mode or None for frozen)
METHODS = {
    "logmel": None,
    "gabor_fixed": ("gabor", False, None), "gabor": ("gabor", False, "euclid"),
    "gabor_riem": ("gabor", False, "riem"), "gabor_swgp": ("gabor", False, "swgp"),
    "sinc": ("sinc", False, "euclid"), "sinc_swgp": ("sinc", False, "swgp"),
    "leaf": ("gabor", True, "euclid"), "leaf_swgp": ("gabor", True, "swgp"),
}

class Model(nn.Module):
    def __init__(s, c, n_cls, margin):
        super().__init__(); K = c["K"]; m = METHODS[c["method"]]
        s.fe = LogMel(K) if m is None else FilterBank(K, m[0], c["init"], m[1], m[2] is not None)
        s.norm = nn.BatchNorm1d(K)
        s.bb = {"ecapa": ECAPA, "tdnn": TDNN, "stats": StatsPool}[c["backbone"]](K, c["C"])
        s.margin, s.W = margin, nn.Parameter(torch.empty(n_cls, s.bb.emb)); nn.init.xavier_normal_(s.W)
        s.b = nn.Parameter(torch.zeros(n_cls), requires_grad=not margin); s.specaug = c["backbone"] != "stats"
    def embed(s, x):
        with torch.autocast(x.device.type, enabled=False): z = s.fe(x.float())
        z = s.norm(z)
        if s.training and s.specaug:
            B, K, T = z.shape
            def mask(n, w):
                a = torch.rand(B, 1, device=z.device) * (n - w); L = torch.rand(B, 1, device=z.device) * w
                i = torch.arange(n, device=z.device)[None]; return (i >= a) & (i < a + L)
            z = z.masked_fill(mask(T, T // 5)[:, None], 0).masked_fill(mask(K, K // 8)[:, :, None], 0)
        return s.bb(z)
    def forward(s, x, y=None):
        e = s.embed(x).float()
        with torch.autocast(x.device.type, enabled=False):
            if not s.margin: return F.linear(e, s.W, s.b)
            cos = F.linear(F.normalize(e), F.normalize(s.W)).clamp(-1 + 1e-6, 1 - 1e-6)
            if y is not None: cos = torch.where(F.one_hot(y, cos.shape[1]).bool(), torch.cos(torch.acos(cos) + s.margin), cos)
            return 30 * cos

# %% [markdown]
# ## 4. Tasks and data

# %%
def to_float(x):
    x = x.to(DEVICE).float() / 32768; return 0.1 * x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-4)

def add_noise(x, n, snr):
    snr = torch.as_tensor(snr, dtype=torch.float32).to(x.device).view(-1, 1)
    g = (x.pow(2).mean(-1, keepdim=True) / (n.pow(2).mean(-1, keepdim=True) + 1e-9) * 10 ** (-snr / 10)).sqrt()
    return x + g * n

def lowband_babble(bank, B, T, gen):
    """Sum of 5 random training clips, limited to below 1700 Hz."""
    i = torch.randint(len(bank), (B * 5,), generator=gen)
    n = to_float(bank[i.to(bank.device)][:, :T]).view(B, 5, -1).sum(1)
    S = torch.fft.rfft(n); f = torch.fft.rfftfreq(n.shape[-1], 1 / FS).to(n.device)
    return torch.fft.irfft(S * (f < 1700), n=n.shape[-1])

def fetch(url, member):
    """Download and unpack; the final folder appears only once extraction is complete."""
    dst = DATA / member
    if dst.exists(): return dst
    arc, tmp = DATA / url.split("/")[-1], DATA / "tmp_extract"
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(); print("Downloading", url, flush=True)
    urllib.request.urlretrieve(url, arc)
    with tarfile.open(arc) as t: t.extractall(tmp, filter="data")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp / member if (tmp / member).exists() else tmp), str(dst)); arc.unlink(); return dst

def read_clips(paths, T):
    X = np.zeros((len(paths), T), dtype=np.int16)
    for i, p in enumerate(paths):
        w = sf.read(str(p), frames=T, dtype="int16")[0]
        if T > FS and 0 < len(w) < T: w = np.resize(w, T)        # speaker clips repeat; command clips are zero-padded
        X[i, :len(w)] = w
    return torch.from_numpy(X)

@torch.no_grad()
def predict(model, X, fn, bs=256, noise=None):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        x = to_float(X[i:i + bs])
        if noise: bank, snr, gen = noise; x = add_noise(x, lowband_babble(bank, len(x), x.shape[1], gen), [snr] * len(x))
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"): out.append(fn(x).float())
    model.train(); return torch.cat(out)


class Toy:
    """Four classes marked only by a resonance at 3.1, 4.3, 5.5 or 6.7 kHz, above shared low harmonics."""
    n_cls, margin = 4, 0.0
    def sample(s, B, g):
        t = torch.arange(4000) / FS; r = lambda *a: torch.rand(*a, generator=g)
        y = torch.randint(4, (B,), generator=g); x = torch.zeros(B, 4000)
        for i, f in enumerate((320, 640, 960, 1280)): x += (0.5 - 0.04 * i) * torch.cos(2 * math.pi * (f * t + r(B, 1)))
        f = torch.tensor([3100., 4300., 5500., 6700.])[y][:, None] + 70 * r(B, 1) - 35
        x += 0.9 * (1 + 0.25 * torch.sin(2 * math.pi * (4 + 4 * r(B, 1)) * t)) * torch.cos(2 * math.pi * (f * t + r(B, 1)))
        x += 0.1 * torch.randn(B, 4000, generator=g); return (0.1 * x).to(DEVICE), y.to(DEVICE)
    def evaluate(s, model, test):
        out = {}; model.eval()
        for k, seed in [("val", 10**6)] + ([("test", 2 * 10**6)] if test else []):
            x, y = s.sample(512, torch.Generator().manual_seed(seed))
            with torch.no_grad(): out[k + "_acc"] = 100 * (model(x).argmax(1) == y).float().mean().item()
        model.train(); out["val_score"] = out["val_acc"]; return out


class GSC:
    """Google Speech Commands v2, 35 classes, official split lists."""
    margin, frac = 0.0, 1.0
    def __init__(s):
        root = fetch("http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz", "gsc")
        val, test = (set((root / f"{n}_list.txt").read_text().split()) for n in ("validation", "testing"))
        split = {"train": [], "val": [], "test": []}
        for p in sorted(root.glob("*/*.wav")):
            r = f"{p.parent.name}/{p.name}"
            if not r.startswith("_"): split["val" if r in val else "test" if r in test else "train"].append(p)
        words = sorted({p.parent.name for v in split.values() for p in v}); s.n_cls = len(words)
        s.X = {k: read_clips(v, FS).to(DEVICE) for k, v in split.items()}
        s.Y = {k: torch.tensor([words.index(p.parent.name) for p in v], device=DEVICE) for k, v in split.items()}
        s.bg = [torch.from_numpy(sf.read(str(p), dtype="float32")[0]) for p in sorted((root / "_background_noise_").glob("*.wav"))]
        print("GSC", s.n_cls, {k: len(v) for k, v in s.X.items()})
    def sample(s, B, g):
        N = len(s.X["train"])
        if s.frac < 1:                                                                  # fixed random subset, the same for every method
            i = torch.randperm(N, generator=torch.Generator().manual_seed(1234))[:int(s.frac * N)][torch.randint(int(s.frac * N), (B,), generator=g)]
        else: i = torch.randint(N, (B,), generator=g)
        i = i.to(DEVICE); x = to_float(s.X["train"][i])
        st = torch.randint(0, 3201, (B, 1), generator=g).to(DEVICE)                     # shift by up to 100 ms
        x = F.pad(x, (1600, 1600)).gather(1, st + torch.arange(FS, device=DEVICE))
        n = []
        for j in torch.randint(len(s.bg), (B,), generator=g).tolist():
            o = int(torch.randint(len(s.bg[j]) - FS, (1,), generator=g)); n.append(s.bg[j][o:o + FS])
        use = (torch.rand(B, 1, generator=g) < 0.5).float().to(DEVICE)
        noisy = add_noise(x, torch.stack(n).to(DEVICE), 5 + 20 * torch.rand(B, generator=g))
        return use * noisy + (1 - use) * x, s.Y["train"][i]
    def evaluate(s, model, test):
        acc = lambda k, noise=None: 100 * (predict(model, s.X[k], model, noise=noise).argmax(1) == s.Y[k]).float().mean().item()
        out = {"val_acc": acc("val")}; out["val_score"] = out["val_acc"]
        if test:
            out["test_acc"] = acc("test")
            for snr in (10, 0): out[f"test_acc_babble{snr}"] = acc("test", (s.X["train"], snr, torch.Generator().manual_seed(7)))
        return out


def eer_dcf(scores, target, p=0.01):
    t = target[torch.argsort(scores)].double()
    fnr = torch.cumsum(t, 0) / t.sum(); fpr = 1 - torch.cumsum(1 - t, 0) / (1 - t).sum()
    i = torch.argmin((fnr - fpr).abs()); return 50 * (fnr[i] + fpr[i]).item(), ((p * fnr + (1 - p) * fpr).min() / p).clamp(max=1).item()

class Libri:
    """Train on train-clean-100. EER on dev-clean (validation) and test-clean (test). Target trials always cross chapters."""
    margin = 0.2
    def __init__(s):
        s.X, s.spk, s.chap = {}, {}, {}
        for k, split in (("train", "train-clean-100"), ("val", "dev-clean"), ("test", "test-clean")):
            root = fetch(f"https://www.openslr.org/resources/12/{split}.tar.gz", f"LibriSpeech/{split}")
            ps = sorted(root.glob("*/*/*.flac")); s.X[k] = read_clips(ps, 4 * FS).to(DEVICE)
            s.spk[k] = torch.tensor([int(p.parent.parent.name) for p in ps]); s.chap[k] = torch.tensor([int(p.parent.name) for p in ps])
        ids = s.spk["train"].unique(); s.n_cls = len(ids); s.y = torch.searchsorted(ids, s.spk["train"])
        hold = torch.zeros(len(s.y), dtype=torch.bool)                # closed-set ID: hold out one whole chapter per speaker if possible
        for c in range(s.n_cls):
            ch = s.chap["train"][s.y == c].unique()
            if len(ch) > 1: hold |= (s.y == c) & (s.chap["train"] == ch[-1])
        s.tr, s.ho = torch.where(~hold)[0], torch.where(hold)[0]
        print("LibriSpeech speakers", s.n_cls, "train", len(s.tr), "held-out chapters", len(s.ho))
    def sample(s, B, g):
        pick = lambda n: s.tr[torch.randint(len(s.tr), (n,), generator=g)]
        i = pick(B); st = torch.randint(0, 2 * FS, (B, 1), generator=g).to(DEVICE)
        x = to_float(s.X["train"][i.to(DEVICE)].gather(1, st + torch.arange(2 * FS, device=DEVICE)))
        n = to_float(s.X["train"][pick(3 * B).to(DEVICE)][:, :2 * FS]).view(B, 3, -1).sum(1)
        use = (torch.rand(B, 1, generator=g) < 0.5).float().to(DEVICE)
        return use * add_noise(x, n, 8 + 12 * torch.rand(B, generator=g)) + (1 - use) * x, s.y[i].to(DEVICE)
    def verify(s, model, k, noise=None):
        e = F.normalize(predict(model, s.X[k], model.embed, 64, noise)); S = (e @ e.T).cpu()
        same = s.spk[k][:, None] == s.spk[k][None]; cross = s.chap[k][:, None] != s.chap[k][None]
        m = torch.triu(torch.ones_like(same), 1) & (~same | cross)
        s.trials = [int((m & same).sum()), int((m & ~same).sum())]; return eer_dcf(S[m], same[m])
    def evaluate(s, model, test):
        out = {"val_eer": s.verify(model, "val")[0]}; out["val_score"] = -out["val_eer"]
        if test:
            out["test_eer"], out["test_mindcf"] = s.verify(model, "test"); out["target_nontarget_trials"] = s.trials
            for snr in (10, 0): out[f"test_eer_babble{snr}"] = s.verify(model, "test", (s.X["train"], snr, torch.Generator().manual_seed(7)))[0]
            if len(s.ho):
                pred = predict(model, s.X["train"][s.ho.to(DEVICE)], model, 64).argmax(1).cpu()
                out["heldout_id_acc"] = 100 * (pred == s.y[s.ho]).float().mean().item()
        return out

_task = (None, None)
def get_task(name):
    global _task
    if _task[0] != name:
        _task = (None, None); torch.cuda.empty_cache()
        _task = (name, {"toy": Toy, "gsc": GSC, "libri": Libri}[name]())
    return _task[1]

# %% [markdown]
# ## 5. Training loop
# The final model is evaluated; no checkpoint is picked by score. Tuning runs never touch the test set.

# %%
BASE = dict(task="gsc", method="gabor", init="mel", backbone="ecapa", C=P["channels"], K=40, seed=0, steps=P["gsc"],
            lr=2e-3, flr=3e-3, lam=1.8, gamma=1.5, target="saliency", ema=0.9, decay=0.5, test=True)

def key(c): return hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
def load_results(): return [json.loads(l) for l in RESULTS.read_text().splitlines()] if RESULTS.exists() else []
def budget_left(): return (time.time() - T0) / 3600 < TIME_BUDGET_H
DONE = {r["key"]: r for r in load_results()}

def run(stage, **kw):
    c = {**BASE, **kw}; m = METHODS[c["method"]]
    if m is None or m[2] is None: c["flr"] = 0.0                                       # no learnable filters
    if m is None or m[2] != "swgp": c.update(lam=0.0, gamma=0.0, target="-", ema=0.0, decay=0.0)
    k = key(c)
    if k not in DONE:
        if not budget_left(): print("Time budget reached, skipped:", stage, c["method"], c["init"], c["seed"]); return None
        r = {**train(c, k), "key": k, "cfg": c}; DONE[k] = r
        with open(RESULTS, "a") as f: f.write(json.dumps(r) + "\n")
        print(f"{stage:9s}{c['task']:6s}{c['method']:12s}{c['init']:8s} s{c['seed']} " +
              " ".join(f"{a}={b:.2f}" for a, b in r.items() if isinstance(b, float)), flush=True)
    return DONE[k]

def train(c, k):
    task = get_task(c["task"]); task.frac = c.get("frac", 1.0); t0 = time.time(); torch.manual_seed(c["seed"])
    model = Model(c, task.n_cls, task.margin).to(DEVICE); fb = model.fe if c["flr"] > 0 else None
    ids = {id(fb.u), id(fb.logs)} if fb else set()
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    groups = [dict(params=rest, lr=c["lr"], weight_decay=1e-2)]
    if fb: groups += [dict(params=[fb.u], lr=c["flr"], weight_decay=0.0), dict(params=[fb.logs], lr=5 * c["flr"], weight_decay=0.0)]
    opt, S = torch.optim.AdamW(groups), c["steps"]; warm = max(1, S // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, i - warm) / max(1, S - warm))) + 1e-3))
    amp = DEVICE == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pre = SWGP(fb, METHODS[c["method"]][2], c["lam"], c["gamma"], c["target"], c["ema"], c["decay"], total=S) if fb else None
    g = torch.Generator().manual_seed(c["seed"]); traj, f0 = [], (fb.hz()[0].detach().clone() if fb else None)
    B = 64 if c["task"] == "toy" else (P["bs"] // 2 if c["task"] == "libri" else P["bs"])
    for i in range(S):
        if fb and i % max(1, S // 200) == 0: traj.append(fb.hz()[0].detach().cpu().numpy().copy())
        x, y = task.sample(B, g); opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(model(x, y if task.margin else None), y, label_smoothing=0.0 if task.margin else 0.1)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(rest, 5.0)
        if pre: pre.precondition(x)
        scaler.step(opt); scaler.update(); sched.step()
        if fb: fb.project()
    out = {"train_loss": loss.item()}
    if fb:
        f1 = fb.hz()[0].detach(); out.update(mean_shift_hz=(f1 - f0).abs().mean().item(), max_fc=f1.max().item())
        np.savez_compressed(OUT / "traj" / f"{k}.npz", fc=np.array(traj + [f1.cpu().numpy()]), sigma=fb.hz()[1].detach().cpu().numpy(),
                            pdf=np.zeros(1) if pre.pdf is None else pre.pdf.cpu().numpy())
    out.update(task.evaluate(model, c["test"])); out["minutes"] = (time.time() - t0) / 60
    return out

# %% [markdown]
# ## 6. Theory check (Proposition 1)
# Compares derivatives of the corrected closed form for filter energy $E$ and for $\log E$.
# The network uses **log** energy. With one clean resonance, $\partial_{f_c}\log E=-(f_c-f^*)/s^2$ does not vanish:
# it grows with distance, and its curvature is $\Theta(\sigma_f^{-2})$. It vanishes once a noise floor dominates.

# %%
def theory():
    d = torch.linspace(0, 4000, 401, dtype=torch.float64); fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for sig in (100.0, 200.0, 400.0):
        s2 = sig ** 2 / 2 + 10.0 ** 2; norm = math.sqrt(2 * math.pi * s2)
        E = torch.exp(-d ** 2 / (2 * s2)) / norm; dE = E * d / s2
        ax[0].semilogy(d, dE + 1e-30, label=f"$\\sigma_f$={sig:.0f} Hz")
        ax[1].semilogy(d[1:], (d / s2)[1:], label=f"$\\sigma_f$={sig:.0f} Hz")
        ax[1].semilogy(d, dE / (E + 1e-6) + 1e-30, "--", label=f"$\\sigma_f$={sig:.0f} Hz, noise floor")
    ax[0].set_title("|dE/df|: energy"); ax[1].set_title("|d log E/df|: log energy")
    for a in ax: a.set_ylim(1e-16, 1); a.set_xlabel("distance from resonance (Hz)"); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_theory.pdf"); plt.show()
    print("Exponent of curvature against sigma_f, at distance sigma_f from a narrow resonance:")
    for name, fn in (("E", lambda x, v: torch.exp(-x**2 / (2 * v)) / torch.sqrt(2 * math.pi * v)), ("log E", lambda x, v: -x**2 / (2 * v) - 0.5 * torch.log(2 * math.pi * v))):
        h = []
        for sig in (100.0, 400.0):
            x = torch.tensor(sig, dtype=torch.float64, requires_grad=True); v = torch.tensor(sig ** 2 / 2, dtype=torch.float64)
            g = torch.autograd.grad(fn(x, v), x, create_graph=True)[0]; h.append(abs(torch.autograd.grad(g, x)[0].item()))
        print(f"  {name}: {math.log(h[1] / h[0]) / math.log(4):.2f}")
if "theory" in STAGES: theory()

# %% [markdown]
# ## 7. Experiments
# **Tuning:** every learnable method gets four trials per initialisation. Baselines try four filter learning rates; SWGP tries two rates and two values of $\lambda$.

# %%
LEARN = [m for m, v in METHODS.items() if v and v[2]]
INITS = ["lowband", "mel"]
def trials(m):
    if METHODS[m][2] == "swgp": return [dict(flr=a, lam=b) for a in (1e-3, 3e-3) for b in (0.6, 1.8)]
    return [dict(flr=a) for a in (1e-3, 1e-2, 3e-2, 1e-1)]  # high rates included: they free the baseline on the synthetic task

TOY = dict(steps=P["toy"], lr=1e-2, flr=1e-2)
if "toy" in STAGES:                                    # fixed settings, not tuned: an illustration, not a benchmark
    for seed in P["seeds"]:
        for init in INITS:
            for m in ["gabor_fixed", "gabor", "gabor_riem", "gabor_swgp", "sinc", "sinc_swgp"]:
                run("toy", task="toy", method=m, init=init, backbone="stats", C=0, K=8, seed=seed, **TOY)
        # Would a different learning rate free the Euclidean baseline? Does SWGP need the task-driven target?
        for a in (1e-3, 3e-2, 1e-1): run("toy", task="toy", method="gabor", init="lowband", backbone="stats", C=0, K=8, seed=seed, **{**TOY, "flr": a})
        for t in ("mel", "uniform"): run("toy", task="toy", method="gabor_swgp", init="lowband", backbone="stats", C=0, K=8, seed=seed, target=t, **TOY)

if "tune" in STAGES:
    for init in INITS:
        for m in LEARN:
            for t in trials(m): run("tune", method=m, init=init, seed=100, steps=P["tune"], test=False, **t)

n = len(P["seeds"]); timed = [(r["minutes"], r["cfg"]["steps"]) for r in DONE.values() if r["cfg"]["task"] == "gsc" and not r["cfg"]["test"]]
if timed:                                              # rough projection from measured tuning runs (Speech Commands batches, ECAPA)
    sec = 60 * sum(a for a, _ in timed) / sum(b for _, b in timed)
    print(f"{sec:.3f} s/step. Approximate hours if every stage is run from scratch:")
    for name, runs, steps in (("gsc", 17 * n, P["gsc"]), ("libri", 15 * n, P["libri"]), ("ablation", 15 * n, P["gsc"]), ("backbone", 14 * n, P["gsc"])):
        print(f"  {name:9s}{runs:4d} runs {runs * steps * sec / 3600:7.1f} h")

def best(m, init):
    """Best tuning trial by validation score; None if tuning is incomplete."""
    if m not in LEARN: return {}
    rs = [(r["val_score"], i) for i, t in enumerate(trials(m)) for r in DONE.values()
          if not r["cfg"]["test"] and r["cfg"]["method"] == m and r["cfg"]["init"] == init and all(r["cfg"][a] == b for a, b in t.items())]
    return trials(m)[max(rs)[1]] if len(rs) == len(trials(m)) else None

# %%
def grid(stage, methods, **kw):
    for seed in P["seeds"]:
        for m in methods:
            for init in (["mel"] if m == "logmel" else INITS):
                h = best(m, init)
                if h is None: print(f"Skipped {stage} {m}/{init}: tuning is incomplete"); continue
                run(stage, method=m, init=init, seed=seed, **{**h, **kw})

# Limited training: does SWGP help when there are few steps or little data? All runs start in the low band except the mel reference.
ARMS = [("gabor_fixed", "lowband", {}), ("gabor", "lowband", {}), ("gabor_riem", "lowband", {}), ("gabor_swgp", "lowband", {}),
        ("gabor_swgp", "lowband", {"target": "uniform"}), ("gabor_swgp", "lowband", {"target": "mel"}), ("gabor", "mel", {})]
def budget_cfg(m, init, extra, steps, frac): return dict(method=m, init=init, steps=steps, **(best(m, init) or {}), **extra, **({"frac": frac} if frac < 1 else {}))
# Saliency against task-free targets at full length (same runs as in the ablation stage, done first).
if "targets" in STAGES and best("gabor_swgp", "lowband"):
    for seed in P["seeds"]:
        for m, x in [("gabor", {}), ("gabor_swgp", {})] + [("gabor_swgp", {"target": t}) for t in ("uniform", "mel", "no_align", "no_mod")]:
            run("targets", method=m, init="lowband", seed=seed, **{**best(m, "lowband"), **x})

if "gsc" in STAGES: grid("gsc", list(METHODS))
if "gsc_main" in STAGES: grid("gsc", ["logmel", "gabor_fixed", "gabor", "gabor_riem", "gabor_swgp"])   # main table only

if "budget" in STAGES and all(best(m, i) is not None for m, i, _ in ARMS):
    for seed in P["budget_seeds"]:
        for steps, frac in P["budget"]:
            for m, i, x in ARMS: run("budget", seed=seed, **budget_cfg(m, i, x, steps, frac))


# LibriSpeech reuses the filter settings tuned on Speech Commands, for every method.
if "libri" in STAGES:
    grid("libri", ["logmel", "gabor_fixed", "gabor", "gabor_swgp", "sinc", "sinc_swgp", "leaf", "leaf_swgp"], task="libri", steps=P["libri"])

if "ablation" in STAGES:
    h, h0 = best("gabor_swgp", "lowband"), best("gabor", "lowband")
    if h and h0:
        variants = [dict(target=t) for t in ("no_align", "no_mod", "mel", "uniform")] + [dict(gamma=x) for x in (1.0, 2.0)] + \
                   [dict(ema=0.0), dict(decay=0.0)] + [dict(lam=x) for x in (0.2, 0.6, 1.8, 5.0)] + [dict(K=x) for x in (20, 80)]
        for seed in P["seeds"]:
            for v in variants: run("ablation", method="gabor_swgp", init="lowband", seed=seed, **{**h, **v})
            for x in (20, 80): run("ablation", method="gabor", init="lowband", seed=seed, **{**h0, "K": x})

if "backbone" in STAGES:
    for bb, C in (("tdnn", 128), ("ecapa", P["big"])):
        grid("backbone", ["logmel", "gabor_fixed", "gabor", "gabor_swgp"], backbone=bb, C=C)

# %% [markdown]
# ## 8. Self-supervised models: accuracy against size
# Frozen wav2vec 2.0 and HuBERT with a learned layer average and a linear classifier. Latency is one second of audio on one CPU thread.

# %%
SSL_MODELS = ["facebook/wav2vec2-base", "facebook/hubert-base-ls960"]

class SSLProbe(nn.Module):
    def __init__(s, name, n_cls):
        super().__init__(); from transformers import AutoModel
        s.enc = AutoModel.from_pretrained(name).eval().requires_grad_(False)
        s.w = nn.Parameter(torch.zeros(s.enc.config.num_hidden_layers + 1)); s.out = nn.Linear(s.enc.config.hidden_size, n_cls)
    def train(s, mode=True): super().train(mode); s.enc.eval(); return s
    def forward(s, x):
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
        with torch.no_grad(): h = torch.stack(s.enc(x, output_hidden_states=True).hidden_states).float().mean(2)
        with torch.autocast(x.device.type, enabled=False): return s.out((s.w.softmax(0).view(-1, 1, 1) * h).sum(0))

def latency(model):
    model = model.cpu().eval(); n = torch.get_num_threads(); torch.set_num_threads(1); x = torch.randn(1, FS) * 0.1; ts = []
    with torch.no_grad():
        for _ in range(12): t = time.perf_counter(); model(x); ts.append(time.perf_counter() - t)
    torch.set_num_threads(n); return 1000 * float(np.median(ts[2:]))

def ssl_stage():
    f = OUT / "ssl.json"; res = json.loads(f.read_text()) if f.exists() else {}
    task = get_task("gsc"); size = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    for m in ("logmel", "gabor_swgp", "leaf"):
        mod = Model({**BASE, "method": m}, task.n_cls, 0.0); res[m] = dict(params_M=size(mod), cpu_ms=latency(mod))
    for name in SSL_MODELS:
        if name in res: continue
        torch.manual_seed(0); g = torch.Generator().manual_seed(0); mod = SSLProbe(name, task.n_cls).to(DEVICE).train()
        opt = torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad], lr=3e-3)
        for _ in range(P["ssl"]):
            x, y = task.sample(min(64, P["bs"]), g)
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"): z = mod(x)
            loss = F.cross_entropy(z.float(), y); opt.zero_grad(); loss.backward(); opt.step()
        res[name] = dict(**task.evaluate(mod, True), params_M=size(mod), cpu_ms=latency(mod)); f.write_text(json.dumps(res, indent=1))
    f.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
if "ssl" in STAGES and budget_left(): ssl_stage()

# %% [markdown]
# ## 9. Tables and figures
# Everything below is generated from the result file, so every number can be traced to a run. Standard deviations use $n-1$.

# %%
R = [r for r in load_results() if r["cfg"]["test"]]
def is_main(r, task):
    c = r["cfg"]; toy = task == "toy"
    if c["task"] != task or c["backbone"] != ("stats" if toy else "ecapa") or c["K"] != (8 if toy else 40): return False
    if c["steps"] != P[task] or "frac" in c: return False
    if not toy and c["C"] != P["channels"]: return False
    if toy and c["flr"] not in (0.0, TOY["flr"]): return False
    if METHODS[c["method"]] and METHODS[c["method"]][2] == "swgp":
        want = {a: BASE[a] for a in ("gamma", "target", "ema", "decay")}
        if not toy: want.update(best(c["method"], c["init"]) or {})
        return all(c[a] == b for a, b in want.items())
    return True
def collect(task, m, init, metric): return {r["cfg"]["seed"]: r[metric] for r in R if is_main(r, task) and r["cfg"]["method"] == m and r["cfg"]["init"] == init and metric in r}
def ms(v):
    v = list(v.values()) if isinstance(v, dict) else v
    return "--" if not v else f"{np.mean(v):.2f}" + (f" ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else "") + f" (n={len(v)})"

def table(task, metrics):
    lines = ["| method | init | " + " | ".join(metrics) + " |", "|" + "---|" * (len(metrics) + 2)]
    for init in INITS:
        for m in METHODS:
            vals = [ms(collect(task, m, init, k)) for k in metrics]
            if any(v != "--" for v in vals): lines.append(f"| {m} | {init} | " + " | ".join(vals) + " |")
    print(f"\n### {task}\n" + "\n".join(lines)); (OUT / f"table_{task}.md").write_text("\n".join(lines), encoding="utf-8")

table("toy", ["test_acc", "mean_shift_hz", "max_fc"])
table("gsc", ["test_acc", "test_acc_babble10", "test_acc_babble0", "mean_shift_hz"])
table("libri", ["test_eer", "test_mindcf", "test_eer_babble0", "heldout_id_acc", "mean_shift_hz"])

T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}
def paired(task, a, b, init, metric):
    A, B = collect(task, a, init, metric), collect(task, b, init, metric); s = sorted(set(A) & set(B))
    if len(s) not in T95: return
    d = np.array([A[i] - B[i] for i in s])
    print(f"{task:6s}{init:8s}{a} - {b}: {d.mean():+.2f}, 95% CI ± {T95[len(d)] * d.std(ddof=1) / math.sqrt(len(d)):.2f} (n={len(d)}, {metric})")
print("\nPaired differences by seed")
for task, metric in (("gsc", "test_acc"), ("libri", "test_eer")):
    for init in INITS:
        for a, b in (("gabor_swgp", "gabor"), ("gabor_swgp", "gabor_riem"), ("gabor_swgp", "gabor_fixed"), ("sinc_swgp", "sinc"), ("leaf_swgp", "leaf")):
            paired(task, a, b, init, metric)

# %%
def group(title, keep, label):
    rows = {}
    for r in R:
        if keep(r["cfg"]): rows.setdefault(label(r["cfg"]), []).append(r["test_acc"])
    print(f"\n### {title}")
    for k, v in sorted(rows.items()): print(f"{ms(v):24s} {k}")
group("Synthetic task, lowband: learning rate and target", lambda c: c["task"] == "toy" and c["init"] == "lowband" and c["method"] in ("gabor", "gabor_swgp"),
      lambda c: f"{c['method']} flr={c['flr']} target={c['target']}")
small = lambda c: c["task"] == "gsc" and c["steps"] == P["gsc"] and "frac" not in c and c["backbone"] == "ecapa" and c["C"] == P["channels"]
group("Ablations: lowband, Speech Commands test accuracy", lambda c: small(c) and c["init"] == "lowband" and c["method"] in ("gabor", "gabor_swgp"),
      lambda c: c["method"] + " " + ", ".join(f"{a}={c[a]}" for a in ("target", "gamma", "ema", "decay", "lam", "flr", "K")))
group("Other backbones: Speech Commands test accuracy", lambda c: c["task"] == "gsc" and c["steps"] == P["gsc"] and "frac" not in c and not small(c),
      lambda c: f"{c['backbone']}-{c['C']} {c['init']} {c['method']}")

if all(best(m, i) is not None for m, i, _ in ARMS):
    print("\n### Limited training, Speech Commands test accuracy (difference from standard Gabor, paired by seed, 95% CI)")
    for steps, frac in P["budget"]:
        def scores(m, i, x):
            ks = {sd: key({**BASE, **budget_cfg(m, i, x, steps, frac), "seed": sd, **({} if METHODS[m][2] == "swgp" else dict(lam=0.0, gamma=0.0, target="-", ema=0.0, decay=0.0)),
                           **({} if METHODS[m][2] else dict(flr=0.0))}) for sd in P["budget_seeds"]}
            return {sd: DONE[k]["test_acc"] for sd, k in ks.items() if k in DONE}
        base = scores("gabor", "lowband", {}); print(f"-- {steps} steps, {100 * frac:.0f}% of the training data")
        for m, i, x in ARMS:
            v = scores(m, i, x); d = np.array([v[k] - base[k] for k in v if k in base]); n_ = len(d)
            gap = f"{d.mean():+.2f} ± {T95[n_] * d.std(ddof=1) / math.sqrt(n_):.2f}" if n_ in T95 and (m, i) != ("gabor", "lowband") else ""
            print(f"   {m:12s}{i:8s}{x.get('target', ''):8s} {ms(v):24s} {gap}")

def traj_fig(task, methods):
    fig, ax = plt.subplots(2, len(methods), figsize=(3.2 * len(methods), 5.6), sharey=True, squeeze=False)
    for i, init in enumerate(INITS):
        for j, m in enumerate(methods):
            r = next((r for r in R if is_main(r, task) and r["cfg"]["method"] == m and r["cfg"]["init"] == init), None)
            ax[i, j].set_title(f"{m} ({init})", fontsize=9); p = OUT / "traj" / f"{r['key']}.npz" if r else None
            if p and p.exists(): fc = np.load(p)["fc"]; ax[i, j].plot(np.linspace(0, r["cfg"]["steps"], len(fc)), fc, lw=0.8)
        ax[i, 0].set_ylabel("centre frequency (Hz)")
    fig.tight_layout(); fig.savefig(OUT / f"fig_traj_{task}.pdf"); plt.show()
traj_fig("toy", ["gabor", "gabor_riem", "gabor_swgp"]); traj_fig("gsc", ["gabor", "gabor_swgp", "sinc", "sinc_swgp"]); traj_fig("libri", ["gabor", "gabor_swgp"])
shutil.make_archive("swgp_results_" + PRESET, "zip", OUT); print("Saved", OUT)
