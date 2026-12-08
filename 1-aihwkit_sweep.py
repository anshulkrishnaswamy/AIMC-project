"""AIHWKIT sweep: relative MVM error vs array size and time since programming, next to the NumPy model.
Writes results/aihwkit_summary.md. Needs requirements-aihwkit.txt."""
import numpy as np
import torch
from aimc.aihwkit_backend import mvm
from aimc.crossbar import Crossbar, rel_error

SIZES = [16, 32, 64, 128, 256]
TIMES = [1, 3600, 86400, 31536000]
L = ["# AIHWKIT vs NumPy model (relative MVM error, mean of 3 seeds, 128 random inputs)", "",
     "AIHWKIT: InferenceRPUConfig + PCMLikeNoiseModel(g_max=25), out_noise 0.01, default drift compensation.",
     "NumPy: 4 bit, prog 0.02, read 0.01, 300 K, with global drift compensation. The two are not calibrated to each other.", "",
     "| size | t (s) | AIHWKIT | NumPy (drift-comp) |", "|---|---|---|---|"]
for n in SIZES:
    for t in TIMES:
        a, b = [], []
        for s in range(3):
            rng = np.random.default_rng(100 + s)
            W = rng.normal(0, 1, (n, n)).astype("float32"); x = rng.normal(0, 1, (128, n)).astype("float32"); ref = x @ W.T
            a.append(rel_error(mvm(W, x, t), ref))
            b.append(rel_error(Crossbar(W, bits=4, prog_noise=0.02, read_noise=0.01, seed=s).mvm(x, t=t, compensate=True), ref))
        L.append(f"| {n}x{n} | {t} | {np.mean(a):.4f} | {np.mean(b):.4f} |")
open("results/aihwkit_summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
