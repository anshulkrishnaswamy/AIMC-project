"""Make figures from results/sweep.csv -> results/*.png"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open("results/sweep.csv"))]
def sel(**kw): return [r for r in rows if all(r[k] == v for k, v in kw.items())]

fig, ax = plt.subplots(figsize=(5, 3.5))
for bits in (2, 4, 6):
    d = sorted(sel(bits=bits, prog_noise=0.02, read_noise=0.05, temp_k=300.0, t_seconds=1), key=lambda r: r["rows"])
    ax.plot([r["rows"] for r in d], [r["rel_err_raw"] for r in d], "o-", label=f"{bits} bit")
ax.set_xscale("log", base=2); ax.set_xlabel("array size N (NxN)"); ax.set_ylabel("relative MVM error")
ax.set_title("Error vs array size (prog 0.02, read 0.05, 300 K)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/error_vs_size.png", dpi=150)

fig, ax = plt.subplots(figsize=(5, 3.5))
for pn in (0.0, 0.02, 0.05):
    d = sorted(sel(rows=64, prog_noise=pn, read_noise=0.01, temp_k=300.0, t_seconds=1), key=lambda r: r["bits"])
    ax.plot([r["bits"] if r["bits"] else 8 for r in d], [r["rel_err_raw"] for r in d], "o-", label=f"prog noise {pn}")
ax.set_yscale("log"); ax.set_xlabel("conductance bits (8 = analog)"); ax.set_ylabel("relative MVM error")
ax.set_title("Error vs conductance resolution (64x64)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/error_vs_bits.png", dpi=150)

fig, ax = plt.subplots(figsize=(5, 3.5))
ts = [1, 3600, 31536000]
for key, lab in (("rel_err_raw", "raw"), ("rel_err_drift_comp", "drift compensated")):
    ax.plot(range(3), [sel(rows=64, bits=4, prog_noise=0.02, read_noise=0.01, temp_k=300.0, t_seconds=t)[0][key] for t in ts], "o-", label=lab)
ax.set_xticks(range(3)); ax.set_xticklabels(["1 s", "1 h", "1 yr"]); ax.set_ylabel("relative MVM error")
ax.set_title("Conductance drift (64x64, 4 bit, nu=0.05)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/error_vs_drift.png", dpi=150)

fig, ax = plt.subplots(figsize=(5, 3.5))
for rn in (0.01, 0.05):
    d = sorted(sel(rows=64, bits=6, prog_noise=0.0, read_noise=rn, t_seconds=1), key=lambda r: r["temp_k"])
    ax.plot([r["temp_k"] for r in d], [r["rel_err_raw"] for r in d], "o-", label=f"read noise {rn} @300K")
ax.set_xscale("log"); ax.set_xlabel("temperature (K)"); ax.set_ylabel("relative MVM error")
ax.set_title("Thermal noise vs temperature (64x64, 6 bit)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/error_vs_temperature.png", dpi=150)
