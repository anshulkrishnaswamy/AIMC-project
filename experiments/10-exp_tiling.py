"""Tiling / compiler prototype benchmarks: MLP accuracy and layer error vs tile size."""
import csv, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from aimc.tiler import TiledMatrix, compile_matmul
from aimc.crossbar import rel_error

# --- train a small MLP (digits, 8x8) in NumPy -------------------------------------------------
X, y = load_digits(return_X_y=True); X = X / 16.0
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
rng = np.random.default_rng(0)
sizes = [64, 256, 128, 10]
Ws = [rng.normal(0, np.sqrt(2 / a), (b, a)) for a, b in zip(sizes[:-1], sizes[1:])]
bs = [np.zeros(b) for b in sizes[1:]]
def fwd(x, Ws, mats=None):
    h = x
    for i, (W, b) in enumerate(zip(Ws, bs)):
        z = (mats[i](h) if mats else h @ W.T) + b
        h = np.maximum(z, 0) if i < len(Ws) - 1 else z
    return h
lr = 0.05
for ep in range(300):
    idx = rng.permutation(len(Xtr))
    for k in range(0, len(idx), 64):
        xb, yb = Xtr[idx[k:k + 64]], ytr[idx[k:k + 64]]
        hs = [xb]
        for i, (W, b) in enumerate(zip(Ws, bs)):
            z = hs[-1] @ W.T + b; hs.append(np.maximum(z, 0) if i < len(Ws) - 1 else z)
        p = np.exp(hs[-1] - hs[-1].max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        g = p; g[np.arange(len(yb)), yb] -= 1; g /= len(yb)
        for i in reversed(range(len(Ws))):
            gW = g.T @ hs[i]; gb = g.sum(0)
            if i > 0: g = (g @ Ws[i]) * (hs[i] > 0)
            Ws[i] -= lr * gW; bs[i] -= lr * gb
acc_fp = float((fwd(Xte, Ws).argmax(1) == yte).mean())
print("float accuracy", acc_fp)

# --- accuracy vs tile size ---------------------------------------------------------------------
rows = []
settings = {"ideal 8-bit cells, no noise": dict(bits=8, prog_noise=0.0, read_noise=0.0),
            "4-bit cells, prog 0.02, read 0.02": dict(bits=4, prog_noise=0.02, read_noise=0.02),
            "6-bit cells, prog 0.02, read 0.02": dict(bits=6, prog_noise=0.02, read_noise=0.02)}
for sname, kw in settings.items():
    for T in (8, 16, 32, 64, 128, 256):
        for psb in (0, 6):
            accs = []
            for seed in range(3):
                mats, ntiles = [], 0
                # calibrate partial-sum ranges from each layer's own float training activations
                h = Xtr
                for li, W in enumerate(Ws):
                    tm = TiledMatrix(W, T, psum_bits=psb, calib_x=h, seed=seed, **kw)
                    mats.append(tm); ntiles += tm.stats["tiles"]
                    h = h @ W.T + bs[li]
                    if li < len(Ws) - 1: h = np.maximum(h, 0)
                accs.append(float((fwd(Xte, Ws, mats).argmax(1) == yte).mean()))
            rows.append([sname, T, psb, ntiles, float(np.mean(accs)), float(np.std(accs)), acc_fp])
with open("results/tiling_mlp_accuracy.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["setting", "tile_size", "partial_sum_adc_bits_0_means_none", "total_tiles", "accuracy_mean_3_seeds", "accuracy_std", "float_baseline_accuracy"])
    for r in rows: w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.4f}", f"{r[5]:.4f}", f"{r[6]:.4f}"])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, psb in zip(axs, (0, 6)):
    for sname in settings:
        d = [r for r in rows if r[0] == sname and r[2] == psb]
        ax.errorbar([r[1] for r in d], [r[4] for r in d], yerr=[r[5] for r in d], fmt="o-", label=sname)
    ax.axhline(acc_fp, color="k", ls=":", label="float baseline")
    ax.set_xscale("log", base=2); ax.set_xlabel("tile size T (TxT crossbar)"); ax.set_ylabel("test accuracy (digits, 8x8)")
    ax.set_title("no partial-sum quantisation" if psb == 0 else "6-bit partial-sum ADC per tile"); ax.grid(alpha=.3)
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig("results/tiling_mlp_accuracy.png", dpi=150)

# --- compiler stats and layer error vs tile size for a large layer ------------------------------
rows2 = []
M = np.random.default_rng(5).normal(0, 1, (1024, 1024)); xx = np.random.default_rng(6).normal(0, 1, (16, 1024)); ref = xx @ M.T
for T in (16, 32, 64, 128, 256, 512, 1024):
    _, st = compile_matmul(1024, 1024, T)
    errs = []
    for seed in range(2):
        tm = TiledMatrix(M, T, psum_bits=0, seed=seed, bits=4, prog_noise=0.02, read_noise=0.02)
        errs.append(rel_error(tm(xx), ref))
    rows2.append([T, st["tiles"], st["mean_util"], st["digital_adds_per_output"], float(np.mean(errs))])
with open("results/tiling_layer_1024.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["tile_size", "tiles", "mean_utilisation", "digital_adds_per_output", "rel_error_4bit_prog0.02_read0.02"])
    for r in rows2: w.writerow([r[0], r[1], f"{r[2]:.3f}", r[3], f"{r[4]:.5f}"])
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].loglog([r[0] for r in rows2], [r[1] for r in rows2], "o-"); axs[0].set_xlabel("tile size T"); axs[0].set_ylabel("tiles for 1024x1024 layer"); axs[0].grid(alpha=.3, which="both")
axs[1].semilogx([r[0] for r in rows2], [r[4] for r in rows2], "o-"); axs[1].set_xlabel("tile size T"); axs[1].set_ylabel("relative error of 1024x1024 MVM"); axs[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/tiling_layer_1024.png", dpi=150)
print("done")
