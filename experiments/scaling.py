"""Scaling-law regressions on the sweep outputs: linear / quadratic / cubic / exponential / power law.
Reads results/*.csv, writes results/scaling_fits.csv and results/scaling_fits.png.
'fit' = in-sample. 'holdout' = fit on the first 60% of points, predict the last 40% (a test of extrapolation).
Extrapolated predictions beyond the data are model guesses, not simulation results."""
import csv, sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def rd(p): return list(csv.DictReader(open(p)))

def datasets():
    D = {}
    w = rd("results/wire_size_sweep.csv")
    for name, case, ron in (("IR drop error vs N (1 ohm/cell, Ron 1k, kappa<=0.13) [sim]", "on-chip thin film, 1 ohm/cell (assumed)", "1000"),
                            ("IR drop error vs N (1 ohm/cell, Ron 100, saturating) [sim]", "on-chip thin film, 1 ohm/cell (assumed)", "100")):
        d = sorted([(float(r["N"]), float(r["rel_mvm_error"])) for r in w if r["case"] == case and r["Ron_ohm"] == ron])
        D[name] = (np.array([x for x, _ in d]), np.array([y for _, y in d]), "N")
    s = rd("results/sweep.csv")
    d = sorted([(float(r["rows"]), float(r["rel_err_raw"])) for r in s if r["bits"] == "4" and r["prog_noise"] == "0.02" and r["read_noise"] == "0.05" and r["temp_k"] == "300.0" and r["t_seconds"] == "1"])
    D["Crossbar digital-noise error vs N (4 bit, prog .02, read .05) [sim, assumed noise]"] = (np.array([x for x, _ in d]), np.array([y for _, y in d]), "N")
    j = rd("results/jj_sweep.csv")
    def jsel(pf, extra=lambda r: True, key="rel_mvm_error"):
        d = sorted([(float(r["K_loops_per_weight"]), float(r[key])) for r in j if r["N"] == "32" and r["L_levels_per_loop"] == "2" and r["input_bits"] == "8" and float(r["p_flip"]) == pf and float(r["p_loss"]) == 0.0])
        return np.array([x for x, _ in d]), np.array([y for _, y in d])
    x, y = jsel(0.0); D["JJ-loop error vs loops K (p_flip=0, quantisation only) [abstract model]"] = (x, y, "K")
    x, y = jsel(1e-3); D["JJ-loop error vs loops K (p_flip=1e-3) [abstract model]"] = (x, y, "K")
    x, y = jsel(0.0, key="output_pulses_per_line"); D["JJ-loop output pulses per line vs K [abstract model]"] = (x, y, "K")
    t = rd("results/tiling_layer_1024.csv")
    D["Tiled 1024x1024 layer error vs log2(tile size) [sim, assumed noise]"] = (np.array([math.log2(float(r["tile_size"])) for r in t]), np.array([float(r["rel_error_4bit_prog0.02_read0.02"]) for r in t]), "log2 T")
    return D

MODELS = ["linear", "quadratic", "cubic", "exponential", "exp+floor", "power law"]
from scipy.optimize import curve_fit
def fit(model, x, y):
    """returns predictor f(xnew) or None"""
    try:
        if model in ("linear", "quadratic", "cubic"):
            deg = {"linear": 1, "quadratic": 2, "cubic": 3}[model]
            if len(x) < deg + 2: return None
            c = np.polyfit(x, y, deg); return lambda z: np.polyval(c, z)
        if model == "exponential":
            if len(x) < 3 or np.any(y <= 0): return None
            b0, a0 = np.polyfit(x, np.log(y), 1)
            p, _ = curve_fit(lambda z, a, b: a * np.exp(b * z), x, y, p0=[np.exp(a0), b0], maxfev=20000)
            return lambda z: p[0] * np.exp(p[1] * np.asarray(z, float))
        if model == "exp+floor":
            if len(x) < 4 or np.any(y <= 0): return None
            b0, a0 = np.polyfit(x, np.log(y), 1)
            p, _ = curve_fit(lambda z, a, b, c: c + a * np.exp(b * z), x, y, p0=[np.exp(a0), b0, 0.0], maxfev=20000)
            return lambda z: p[2] + p[0] * np.exp(p[1] * np.asarray(z, float))
        if model == "power law":
            if len(x) < 3 or np.any(x <= 0) or np.any(y <= 0): return None
            b0, a0 = np.polyfit(np.log(x), np.log(y), 1)
            p, _ = curve_fit(lambda z, a, b: a * np.asarray(z, float) ** b, x, y, p0=[np.exp(a0), b0], maxfev=20000)
            return lambda z: p[0] * np.asarray(z, float) ** p[1]
    except Exception:
        return None

def metrics(y, p):
    ss = ((y - p) ** 2).sum(); sst = ((y - y.mean()) ** 2).sum()
    return 1 - ss / sst if sst > 0 else float("nan"), math.sqrt(ss / len(y)), ss

K_PAR = {"linear": 2, "quadratic": 3, "cubic": 4, "exponential": 2, "exp+floor": 3, "power law": 2}
D = datasets()
rows, curves = [], {}
for name, (x, y, xl) in D.items():
    n = len(x); ntr = max(3, math.ceil(0.6 * n))
    xext = x.max() * 2 if xl in ("N",) else x.max() + (4 if xl == "K" else 2)
    for m in MODELS:
        f = fit(m, x, y)
        if f is None:
            rows.append([name, m, n, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"]); continue
        r2, rmse, rss = metrics(y, f(x))
        aic = n * math.log(max(rss, 1e-300) / n) + 2 * K_PAR[m]
        fh = fit(m, x[:ntr], y[:ntr])
        hold = metrics(y[ntr:], fh(x[ntr:]))[1] if fh is not None and n - ntr >= 1 else float("nan")
        rows.append([name, m, n, f"{r2:.4f}", f"{rmse:.4g}", f"{aic:.2f}", f"{hold:.4g}", f"{float(f(xext)):.4g}", f"{xext:g}"])
        curves[(name, m)] = f
with open("results/scaling_fits.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["dataset", "model", "n_points", "R2_in_sample", "RMSE_in_sample", "AIC_lower_is_better", "RMSE_holdout_last40pct", "EXTRAPOLATED_prediction_at_x", "extrapolated_x"])
    w.writerows(rows)

fig, axs = plt.subplots(3, 3, figsize=(17, 13)); axs = axs.ravel()
for ax, (name, (x, y, xl)) in zip(axs, D.items()):
    xs = np.linspace(x.min(), x.max() * (1.6 if xl == "N" else 1.0) + (3 if xl == "K" else 0) + (1 if xl == "log2 T" else 0), 200)
    ax.plot(x, y, "ko", label="simulated data")
    for m in MODELS:
        f = curves.get((name, m))
        if f is not None:
            yy = np.array(f(xs)); ok = np.isfinite(yy) & (np.abs(yy) < 20 * max(y.max(), 1e-12))
            ax.plot(xs[ok], yy[ok], label=m, lw=1)
    ax.axvspan(x.max(), xs.max(), color="orange", alpha=0.12)
    ax.set_title(name, fontsize=8); ax.set_xlabel(xl + "  (orange = extrapolation, not simulated)", fontsize=8); ax.grid(alpha=.3)
    if y.min() > 0 and y.max() / y.min() > 30:
        ax.set_yscale("log"); ax.set_ylim(y.min() / 3, y.max() * 10)
    else:
        ax.set_ylim(min(0, y.min()), y.max() * 2.5)
axs[0].legend(fontsize=7)
for ax in axs[len(D):]: ax.axis("off")
fig.tight_layout(); fig.savefig("results/scaling_fits.png", dpi=130)
for name in D:
    best = [(float(r[5]), r[1]) for r in rows if r[0] == name and r[5] != "n/a"]
    bh = [(float(r[6]), r[1]) for r in rows if r[0] == name and r[6] not in ("n/a", "nan")]
    print(name[:60], "| best AIC:", min(best)[1] if best else None, "| best holdout:", min(bh)[1] if bh else None)
