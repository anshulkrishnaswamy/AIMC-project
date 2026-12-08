"""Parameter sweep. Writes results/sweep.csv (tidy rows, one per config) and results/summary.md."""
import csv, itertools, os
import numpy as np
from aimc.crossbar import Crossbar, rel_error

SIZES = [16, 32, 64, 128, 256]
BITS = [0, 2, 3, 4, 6]
PROG = [0.0, 0.02, 0.05]
READ = [0.01, 0.05]
TEMPS = [4.0, 77.0, 300.0]
TIMES = [1, 3600, 31536000]
SEEDS = range(3)
rows = []
for n, bits, pn, rn, T, t in itertools.product(SIZES, BITS, PROG, READ, TEMPS, TIMES):
    errs, errc = [], []
    for s in SEEDS:
        rng = np.random.default_rng(100 + s)
        W = rng.normal(0, 1, (n, n)); x = rng.normal(0, 1, (128, n)); ref = x @ W.T
        cb = Crossbar(W, bits=bits, prog_noise=pn, read_noise=rn, temp_k=T, seed=s)
        errs.append(rel_error(cb.mvm(x, t=t), ref))
        errc.append(rel_error(cb.mvm(x, t=t, compensate=True), ref))
    rows.append((n, n, bits, pn, rn, 0.05, T, t, np.mean(errs), np.mean(errc)))
os.makedirs("results", exist_ok=True)
hdr = ["rows", "cols", "bits", "prog_noise", "read_noise", "drift_nu", "temp_k", "t_seconds", "rel_err_raw", "rel_err_drift_comp"]
with open("results/sweep.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(hdr)
    for r in rows: w.writerow([*r[:8], f"{r[8]:.4f}", f"{r[9]:.4f}"])

def sel(**kw):
    out = []
    for r in rows:
        d = dict(zip(hdr, r))
        if all(d[k] == v for k, v in kw.items()): out.append(d)
    return out
L = ["# Sweep summary (NumPy backend, mean of 3 seeds, 128 random input vectors)", "",
     "Error = ||y - y_ideal|| / ||y_ideal||. Full grid in sweep.csv.", "",
     "## Error vs array size (bits=4, prog=0.02, read=0.05, T=300K, t=1s)", "", "| size | rel err |", "|---|---|"]
for n in SIZES: L.append(f"| {n}x{n} | {sel(rows=n,bits=4,prog_noise=0.02,read_noise=0.05,temp_k=300.0,t_seconds=1)[0]['rel_err_raw']:.4f} |")
L += ["", "## Error vs conductance bits (64x64, prog=0.0, read=0.01, T=300K, t=1s)", "", "| bits | rel err |", "|---|---|"]
for b in BITS: L.append(f"| {b or 'analog'} | {sel(rows=64,bits=b,prog_noise=0.0,read_noise=0.01,temp_k=300.0,t_seconds=1)[0]['rel_err_raw']:.4f} |")
L += ["", "## Drift, raw vs compensated (64x64, bits=4, prog=0.02, read=0.01, T=300K)", "", "| t (s) | raw | drift-comp |", "|---|---|---|"]
for t in TIMES:
    d = sel(rows=64,bits=4,prog_noise=0.02,read_noise=0.01,temp_k=300.0,t_seconds=t)[0]; L.append(f"| {t} | {d['rel_err_raw']:.4f} | {d['rel_err_drift_comp']:.4f} |")
L += ["", "## Read noise vs temperature (64x64, bits=6, prog=0.0, read=0.05, t=1s)", "", "| T (K) | rel err |", "|---|---|"]
for T in TEMPS: L.append(f"| {T:g} | {sel(rows=64,bits=6,prog_noise=0.0,read_noise=0.05,temp_k=T,t_seconds=1)[0]['rel_err_raw']:.4f} |")
open("results/summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L)); print(len(rows), "rows")
