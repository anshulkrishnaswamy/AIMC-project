"""JJ-loop abstraction sweeps: error vs loop count K, vs array size, and pulse-count cost."""
import csv, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aimc.jj import jj_error

def mean_err(*a, seeds=range(4)):
    r = [jj_error(*a, seed=s) for s in seeds]
    return float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r]))

rows = []  # N, K, L, b, p_flip, p_loss, bits, loops_total, err, pulses
for L in (2, 3, 4):
    for p_flip in (0.0, 1e-4, 1e-3, 1e-2):
        for K in range(1, 9 if L == 2 else 6):
            N, b, p_loss = 32, 8, 0.0
            e, p = mean_err(N, K, L, b, p_flip, p_loss)
            rows.append([N, K, L, b, p_flip, p_loss, K * np.log2(L), N * N * K, e, p])
for N in (8, 16, 32, 64, 128):
    for p_flip in (0.0, 1e-3):
        e, p = mean_err(N, 4, 2, 8, p_flip, 0.0, seeds=range(3))
        rows.append([N, 4, 2, 8, p_flip, 0.0, 4.0, N * N * 4, e, p])
for p_loss in (1e-3, 1e-2):
    for K in range(1, 9):
        e, p = mean_err(32, K, 2, 8, 0.0, p_loss)
        rows.append([32, K, 2, 8, 0.0, p_loss, float(K), 32 * 32 * K, e, p])
hdr = ["N", "K_loops_per_weight", "L_levels_per_loop", "input_bits", "p_flip", "p_loss", "weight_bits", "total_loops", "rel_mvm_error", "output_pulses_per_line"]
with open("results/jj_sweep.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(hdr)
    for r in rows: w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:g}", f"{r[5]:g}", f"{r[6]:.3f}", r[7], f"{r[8]:.6g}", f"{r[9]:.6g}"])

def sel(**kw):
    out = []
    for r in rows:
        d = dict(zip(["N", "K", "L", "b", "p_flip", "p_loss", "bits", "loops", "err", "pulses"], r))
        if all(d[k] == v for k, v in kw.items()): out.append(d)
    return out

# crossbar reference: error vs bits (NumPy model, no read noise, programming noise 0 and 0.02), N=32
from aimc.crossbar import Crossbar, rel_error
cb = []
for bits in range(1, 9):
    es = []
    for s in range(4):
        rng = np.random.default_rng(s); W = rng.normal(0, 1, (32, 32)); x = rng.normal(0, 1, (48, 32))
        es.append(rel_error(Crossbar(W, bits=bits, prog_noise=0.0, read_noise=0.0, seed=s).mvm(x), x @ W.T))
    cb.append((bits, float(np.mean(es))))

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axs[0]
for p_flip, ls in ((0.0, "o-"), (1e-4, "s-"), (1e-3, "^-"), (1e-2, "v-")):
    d = sel(N=32, L=2, p_flip=p_flip, p_loss=0.0)
    ax.plot([r["K"] for r in d], [max(r["err"], 1e-6) for r in d], ls, label=f"p_flip={p_flip:g}")
ax.plot([c[0] for c in cb], [c[1] for c in cb], "k--", label="crossbar, ideal analog, bits=K")
ax.set_yscale("log"); ax.set_xlabel("loops per weight K (L=2)"); ax.set_ylabel("relative MVM error"); ax.legend(fontsize=7); ax.grid(alpha=.3)
ax.set_title("JJ-loop error vs loop count (N=32, 8-bit input)")
ax = axs[1]
for L in (2, 3, 4):
    d = sel(N=32, L=L, p_flip=0.0, p_loss=0.0)
    ax.plot([r["bits"] for r in d], [max(r["err"], 1e-6) for r in d], "o-", label=f"L={L}")
ax.set_yscale("log"); ax.set_xlabel("weight bits = K log2 L"); ax.set_ylabel("relative MVM error"); ax.legend(); ax.grid(alpha=.3)
ax.set_title("Quantisation only (p_flip=0)")
ax = axs[2]
d = sel(N=32, L=2, p_flip=0.0, p_loss=0.0)
ax.plot([r["K"] for r in d], [r["pulses"] for r in d], "o-", label="mean output pulses per line (measured in sim)")
ax.set_yscale("log"); ax.set_xlabel("loops per weight K (L=2)"); ax.set_ylabel("pulses per MVM per output line")
ax.set_title("Pulse-count readout cost grows exponentially in K"); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("results/jj_error_and_cost_vs_loops.png", dpi=150)

fig, ax = plt.subplots(figsize=(5.5, 4))
for p_flip, ls in ((0.0, "o-"), (1e-3, "s-")):
    d = sorted([r for r in rows if r[1] == 4 and r[2] == 2 and r[4] == p_flip and r[0] in (8, 16, 32, 64, 128) and r[5] == 0.0], key=lambda r: r[0])
    ax.plot([r[0] for r in d], [r[8] for r in d], ls, label=f"p_flip={p_flip:g}")
ax.set_xscale("log", base=2); ax.set_xlabel("array size N"); ax.set_ylabel("relative MVM error"); ax.set_title("JJ-loop error vs size (K=4, L=2)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/jj_error_vs_size.png", dpi=150)
print(len(rows), "rows")
