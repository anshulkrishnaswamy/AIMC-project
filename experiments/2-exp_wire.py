"""IR-drop / wire resistance sweeps. Writes results/wire_*.csv and results/wire_*.png."""
import csv, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aimc.wire import diff_mvm, seg_resistance, cu_resistivity

SIZES = [8, 16, 32, 64, 128]
RONS = [10, 100, 1e3, 1e4, 1e5]
CASES = {  # name: r_seg (ohm per cell pitch)
    "superconducting wire (R=0)": 0.0,
    "PCB Cu 4 K, RRR 100": seg_resistance(4, 100),
    "PCB Cu 4 K, RRR 10": seg_resistance(4, 10),
    "PCB Cu 77 K, RRR 10": seg_resistance(77, 10),
    "PCB Cu 300 K": seg_resistance(300, 10),
    "on-chip thin film, 1 ohm/cell (assumed)": 1.0,
    "on-chip thin film, 10 ohm/cell (assumed)": 10.0,
}

def err(N, Ron, r, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1, (N, N)); x = rng.normal(0, 1, (32, N))
    a, b = diff_mvm(W, x, Ron, r)
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))

rows = []
for cname, r in CASES.items():
    for Ron in RONS:
        for N in SIZES:
            rows.append([cname, r, Ron, N, N * r / Ron, err(N, Ron, r)])
with open("results/wire_size_sweep.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", "r_seg_ohm", "Ron_ohm", "N", "kappa_N_r_over_Ron", "rel_mvm_error"])
    for r in rows: w.writerow([r[0], f"{r[1]:.6g}", f"{r[2]:g}", r[3], f"{r[4]:.6g}", f"{r[5]:.6g}"])

# temperature sweep for PCB copper
trows = []
for rrr in (10, 100):
    for T in (4, 10, 20, 40, 77, 150, 300):
        r = seg_resistance(T, rrr)
        for Ron in (10, 100):
            trows.append([rrr, T, r, Ron, err(64, Ron, r)])
with open("results/wire_temperature_sweep.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["RRR", "T_K", "r_seg_ohm", "Ron_ohm", "rel_mvm_error_N64"])
    for r in trows: w.writerow([r[0], r[1], f"{r[2]:.6g}", r[3], f"{r[4]:.6g}"])

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, Ron in zip(axs, (10, 1e3, 1e5)):
    for cname in CASES:
        d = [r for r in rows if r[0] == cname and r[2] == Ron]
        ax.plot([r[3] for r in d], [max(r[5], 1e-12) for r in d], "o-", label=cname)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(1e-9, 3)
    ax.set_title(f"device Ron = {Ron:g} ohm"); ax.set_xlabel("array size N (NxN)"); ax.grid(alpha=.3)
axs[0].set_ylabel("relative MVM error from IR drop"); axs[0].legend(fontsize=6.5)
fig.suptitle("IR-drop error vs array size (R=0 points plotted at 1e-12 floor)"); fig.tight_layout(); fig.savefig("results/wire_error_vs_size.png", dpi=150)

fig, ax = plt.subplots(figsize=(5.5, 4))
for rrr, ls in ((10, "o-"), (100, "s--")):
    for Ron in (10, 100):
        d = [r for r in trows if r[0] == rrr and r[3] == Ron]
        ax.plot([r[1] for r in d], [r[4] for r in d], ls, label=f"RRR {rrr}, Ron {Ron} ohm")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("temperature (K)"); ax.set_ylabel("relative MVM error (N=64)")
ax.set_title("PCB copper trace IR drop vs temperature"); ax.legend(fontsize=7); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/wire_error_vs_temperature.png", dpi=150)

# collapse onto kappa = N r / Ron and fit a power law (only points with 1e-6 < err < 0.5)
pts = np.array([(r[4], r[5]) for r in rows if r[4] > 0 and 1e-7 < r[5] < 0.6])
b, a = np.polyfit(np.log(pts[:, 0]), np.log(pts[:, 1]), 1)
res = np.log(pts[:, 1]) - (a + b * np.log(pts[:, 0]))
r2 = 1 - res.var() / np.log(pts[:, 1]).var()
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog(pts[:, 0], pts[:, 1], "o", ms=4, alpha=.6, label="sweep points")
xs = np.logspace(np.log10(pts[:, 0].min()), np.log10(pts[:, 0].max()), 50)
ax.loglog(xs, np.exp(a) * xs ** b, "k-", label=f"fit: err = {np.exp(a):.3g} * kappa^{b:.2f}  (R2 {r2:.3f} in log-log)")
ax.set_xlabel("kappa = N * r_seg / Ron"); ax.set_ylabel("relative MVM error"); ax.legend(fontsize=7); ax.grid(alpha=.3)
ax.set_title("IR-drop error collapses onto one parameter")
fig.tight_layout(); fig.savefig("results/wire_kappa_collapse.png", dpi=150)
open("results/wire_kappa_fit.txt", "w").write(f"err = {np.exp(a):.4g} * kappa^{b:.3f}, R2(log-log)={r2:.4f}, n={len(pts)}\n")
print("fit", np.exp(a), b, r2, len(pts))
for cname, r in CASES.items(): print(f"{cname}: r_seg={r:.4g} ohm")
