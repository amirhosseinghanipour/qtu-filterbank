"""Check Proposition 1 (gradient and curvature of log filter energy with a floor) against autograd.

The filter energy is integrated numerically on a fine grid, so the check does not rely on the closed form.
"""
import math
import torch

A, s_star, eps, f_star = 2.0, 15.0, 1e-3, 1000.0
f = torch.linspace(-3000, 6000, 400001, dtype=torch.float64); df = f[1] - f[0]
S = A / math.sqrt(2 * math.pi * s_star**2) * torch.exp(-(f - f_star)**2 / (2 * s_star**2))
worst = 0.0
for sf in (60.0, 150.0, 400.0):
    for k in (0.5, 1.0, 3.0, 8.0):
        fc = torch.tensor(f_star + k * sf, dtype=torch.float64, requires_grad=True)
        G = torch.exp(-(f - fc)**2 / sf**2) / (math.sqrt(math.pi) * sf)        # power response, variance sf^2/2
        l = torch.log((S * G).sum() * df + eps)
        g1 = torch.autograd.grad(l, fc, create_graph=True)[0]; g2 = torch.autograd.grad(g1, fc)[0]
        d, s2 = k * sf, s_star**2 + sf**2 / 2
        E = A / math.sqrt(2 * math.pi * s2) * math.exp(-d**2 / (2 * s2)); r = E / (E + eps)
        c1, c2 = -(d / s2) * r, (r / s2) * ((d**2 / s2) * (1 - r) - 1)
        rel = max(abs(g1.item() - c1) / max(abs(c1), 1e-300), abs(g2.item() - c2) / max(abs(c2), 1e-300))
        worst = max(worst, rel)
        print(f"sigma_f={sf:5.0f}  d={k:3.1f} sigma_f  gradient {g1.item():+.4e} vs {c1:+.4e}  curvature {g2.item():+.4e} vs {c2:+.4e}")
print(f"largest relative difference: {worst:.1e}")
