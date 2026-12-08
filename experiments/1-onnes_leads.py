"""Onnes-project lead tests on SYNTHETIC data (simulation only, no real sensor data).
 a) tank-health anomaly detector under crossbar weight noise: plain vs noise-aware training vs tiny digital baseline
 b) boil-off / level estimator regression under crossbar noise
 c) 77 K test bench: copper wire resistance and device-conductance temperature dependence
 d) energy / operations estimate (all energy numbers are ASSUMPTIONS, stated in the CSV)
Outputs: results/onnes_*.csv and results/onnes_*.png"""
import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aimc.crossbar import Crossbar
from aimc.wire import diff_mvm, seg_resistance

R = os.path.join(os.path.dirname(__file__), "..", "results")
torch.manual_seed(0); np.random.seed(0)
AMP = float(os.environ.get("AMP", "1"))   # anomaly amplitude scale; AMP<1 makes the task harder (less saturated)
SUF = "" if AMP == 1 else "_hard"

# ---------------------------------------------------------------- synthetic tank sensor data
FS, T = 256, 64            # samples per window
def window(cls, rng):
    t = np.arange(T) / FS
    vib = rng.normal(0, 1.0, T) + 0.5 * np.sin(2 * np.pi * 20 * t * 4)       # pump hum
    pres = 1.0 + rng.normal(0, 0.02, T) + 0.01 * rng.normal()
    temp = 77.0 + rng.normal(0, 0.05, T)
    if cls == 1:   # bearing/pump fault: extra harmonic + impulses
        vib += AMP * (0.9 * np.sin(2 * np.pi * 70 * t * 4 + rng.uniform(0, 6)) + (rng.random(T) < 0.08) * rng.normal(0, 4, T))
    if cls == 2:   # slow leak: pressure droops
        pres -= AMP * np.linspace(0, rng.uniform(0.08, 0.2), T)
    if cls == 3:   # thermal excursion (warm-up / insulation fault)
        temp += AMP * np.linspace(0, rng.uniform(0.4, 1.0), T)
    return vib, pres, temp

def features(vib, pres, temp):
    sp = np.abs(np.fft.rfft(vib)) / T
    bands = [sp[1:6].sum(), sp[6:12].sum(), sp[12:20].sum(), sp[20:33].sum()]
    sl = lambda y: np.polyfit(np.arange(T), y, 1)[0]
    return np.array([vib.std(), np.abs(vib).max(), ((vib - vib.mean()) ** 4).mean() / (vib.var() ** 2 + 1e-9),
                     *bands, pres.mean(), pres.std(), sl(pres) * T, temp.mean() - 77, temp.std(), sl(temp) * T,
                     np.abs(np.diff(vib)).mean(), np.abs(np.diff(pres)).mean() * 10, np.abs(np.diff(temp)).mean() * 10])

def make_set(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    X = np.array([features(*window(c, rng)) for c in y])
    return X, y

Xtr, ytr = make_set(3000, 1); Xte, yte = make_set(800, 2)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
NF = Xtr.shape[1]

# ---------------------------------------------------------------- tiny MLP trained with optional weight-noise injection
def train_mlp(X, y, sizes, noise_rel=0.0, epochs=300, task="cls", seed=0, lr=1e-2):
    g = torch.Generator().manual_seed(seed)
    Ws = [torch.nn.Parameter(torch.randn(o, i, generator=g) * (1 / np.sqrt(i))) for i, o in zip(sizes[:-1], sizes[1:])]
    bs = [torch.nn.Parameter(torch.zeros(o)) for o in sizes[1:]]
    opt = torch.optim.Adam(Ws + bs, lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long if task == "cls" else torch.float32)
    for ep in range(epochs):
        idx = torch.randperm(len(Xt), generator=g)[:512]
        h = Xt[idx]
        for k, (W, b) in enumerate(zip(Ws, bs)):
            Wn = W + noise_rel * W.detach().abs().max() * torch.randn(W.shape, generator=g) if noise_rel else W
            h = h @ Wn.T + b
            if k < len(Ws) - 1: h = torch.relu(h)
        loss = torch.nn.functional.cross_entropy(h, yt[idx]) if task == "cls" else torch.mean((h.squeeze(-1) - yt[idx]) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
    return [w.detach().numpy() for w in Ws], [b.detach().numpy() for b in bs]

def run_ideal(Ws, bs, X):
    h = X
    for k, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W.T + b
        if k < len(Ws) - 1: h = np.maximum(h, 0)
    return h

def run_xbar(Ws, bs, X, bits, prog, read, seed, temp_k=300.0):
    h = X
    for k, (W, b) in enumerate(zip(Ws, bs)):
        h = Crossbar(W, bits=bits, prog_noise=prog, read_noise=read, temp_k=temp_k, seed=seed * 10 + k).mvm(h) + b
        if k < len(Ws) - 1: h = np.maximum(h, 0)
    return h

def run_aihwkit(Ws, bs, X, t):
    from aimc.aihwkit_backend import mvm
    h = X
    for k, (W, b) in enumerate(zip(Ws, bs)):
        h = mvm(W, h, t, read_noise=0.01) + b
        if k < len(Ws) - 1: h = np.maximum(h, 0)
    return h

acc = lambda out, y: float((out.argmax(1) == y).mean())
PROGS = [0.0, 0.02, 0.05, 0.1, 0.2]; SEEDS = range(5); BITS = 4; READ = 0.02

# ---------------------------------------------------------------- (a) anomaly detector
models = {"plain-trained MLP": train_mlp(Xtr, ytr, [NF, 32, 4], 0.0),
          "noise-aware MLP (sigma_train=0.10 of max|W|)": train_mlp(Xtr, ytr, [NF, 32, 4], 0.10)}
rows = []
for name, (Ws, bs) in models.items():
    rows.append([name, "float digital", "", acc(run_ideal(Ws, bs, Xte), yte), 0.0])
    for p in PROGS:
        a = [acc(run_xbar(Ws, bs, Xte, BITS, p, READ, s), yte) for s in SEEDS]
        rows.append([name, f"crossbar {BITS}-bit read={READ}", f"prog={p}", float(np.mean(a)), float(np.std(a))])
    for t, lab in [(1, "1 s"), (3600, "1 h"), (86400, "1 day"), (3.15e7, "1 year")]:
        try:
            rows.append([name, "AIHWKIT PCMLike (0.9.2/1.0.0 default, drift comp.)", f"t={lab}", acc(run_aihwkit(Ws, bs, Xte[:400], t), yte[:400]), 0.0])
        except Exception as e:
            rows.append([name, "AIHWKIT PCMLike", f"t={lab} FAILED: {type(e).__name__}", float("nan"), 0.0])
# tiny digital baseline: logistic regression with int8 weights
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
Wq = np.round(lr.coef_ / np.abs(lr.coef_).max() * 127) / 127 * np.abs(lr.coef_).max()
rows.append(["tiny digital baseline: logistic regression (int8 weights, 64 MACs)", "digital", "", acc(Xte @ Wq.T + lr.intercept_, yte), 0.0])
rule = (Xte[:, 0] > 1) | (Xte[:, 9] < -1) | (np.abs(Xte[:, 9]) > 1) | (np.abs(Xte[:, 11]) > 1)
rows.append(["threshold rule (any feature > 1 sd) as anomaly flag, binary only", "digital", "binary acc", float(((yte > 0) == rule).mean()), 0.0])
with open(f"{R}/onnes_anomaly{SUF}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "deployment", "noise", "accuracy_mean", "accuracy_std"]); w.writerows(rows)

plt.figure(figsize=(7, 4.5))
for name in models:
    r = [x for x in rows if x[0] == name and x[1].startswith("crossbar")]
    plt.errorbar([float(x[2].split("=")[1]) for x in r], [x[3] for x in r], [x[4] for x in r], marker="o", capsize=3, label=name)
plt.axhline(acc(Xte @ Wq.T + lr.intercept_, yte), color="k", ls="--", label="digital logistic regression (int8)")
plt.xlabel("programming noise (fraction of Gmax)"); plt.ylabel("4-class test accuracy"); plt.legend(fontsize=7)
plt.title("Tank anomaly detector on noisy crossbar [SYNTHETIC data, sim]"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(f"{R}/onnes_anomaly_accuracy{SUF}.png", dpi=130); plt.close()

# ---------------------------------------------------------------- (b) level / boil-off regression
rng = np.random.default_rng(5)
def level_data(n):
    L = rng.uniform(0.05, 0.95, n)                    # fill fraction
    dp = 9.81 * 800 * 2.0 * L / 1e4 + rng.normal(0, 0.03, n)              # hydrostatic dP (arb. units, [SIM-ASSUMPTION])
    tp = 77 + 8 * (1 - L) * rng.uniform(0.3, 1, n) + rng.normal(0, 0.1, n)  # probe temperature, gas part warms
    pr = 1.2 + 0.1 * (1 - L) + rng.normal(0, 0.01, n)
    return np.c_[dp, tp, pr], L
Xl, Ll = level_data(3000); Xlt, Llt = level_data(800)
m, s = Xl.mean(0), Xl.std(0); Xl, Xlt = (Xl - m) / s, (Xlt - m) / s
lev = {"plain": train_mlp(Xl, Ll, [3, 16, 16, 1], 0.0, task="reg", epochs=600, lr=5e-3),
       "noise-aware": train_mlp(Xl, Ll, [3, 16, 16, 1], 0.10, task="reg", epochs=600, lr=5e-3)}
rmse = lambda o: float(np.sqrt(np.mean((o.squeeze(-1) - Llt) ** 2)))
rows = []
for name, (Ws, bs) in lev.items():
    rows.append([name, 0.0, "float", rmse(run_ideal(Ws, bs, Xlt)), 0.0])
    for p in PROGS:
        a = [rmse(run_xbar(Ws, bs, Xlt, BITS, p, READ, s_)) for s_ in SEEDS]
        rows.append([name, p, f"crossbar {BITS}-bit", float(np.mean(a)), float(np.std(a))])
rows.append(["sensor noise floor (best possible given inputs, rough)", "", "", float(np.std(Llt - np.poly1d(np.polyfit(Xlt[:, 0], Llt, 1))(Xlt[:, 0]))), 0.0])
with open(f"{R}/onnes_level{SUF}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "prog_noise", "deployment", "rmse_fill_fraction", "rmse_std"]); w.writerows(rows)
plt.figure(figsize=(7, 4.5))
for name in lev:
    r = [x for x in rows if x[0] == name and x[2].startswith("crossbar")]
    plt.errorbar([x[1] for x in r], [x[3] for x in r], [x[4] for x in r], marker="o", capsize=3, label=name)
plt.xlabel("programming noise (fraction of Gmax)"); plt.ylabel("level RMSE (fill fraction)"); plt.yscale("log"); plt.legend(); plt.grid(alpha=.3)
plt.title("Level estimator on noisy crossbar [SYNTHETIC data, sim]"); plt.tight_layout(); plt.savefig(f"{R}/onnes_level_rmse{SUF}.png", dpi=130); plt.close()

# ---------------------------------------------------------------- (c) 77 K bench: wire + device temperature dependence
rng = np.random.default_rng(7)
N = 64; Wm = rng.normal(0, 1, (N, N)); xm = rng.normal(0, 1, (32, N))
kB = 8.617e-5  # eV/K
rows = []
for T_, rrr in [(300, 10), (77, 10), (77, 100), (4, 100)]:
    for Ron in [100, 1e3, 1e4]:
        a, b = diff_mvm(Wm, xm, Ron, seg_resistance(T_, rrr))
        rows.append(["copper wire", f"T={T_}K RRR={rrr}", f"Ron={Ron}", float(np.linalg.norm(a - b) / np.linalg.norm(a))])
# device conductance: thermally activated, G(T) = G300 * exp(-Ea/k (1/T - 1/300)); Ea spread across devices
for Ea0 in [0.0, 0.002, 0.005, 0.01, 0.03]:
    for spread in [0.0, 0.1, 0.3]:
        Ea = np.clip(rng.normal(Ea0, spread * Ea0 + 1e-12, (N, N)), 0, None)
        f = np.exp(-Ea / kB * (1 / 77 - 1 / 300))
        Wc = Wm * f                     # weights programmed at 300 K, read at 77 K, no recalibration
        y0 = xm @ Wm.T; y1 = xm @ Wc.T
        gain = (y1 * y0).sum() / (y1 * y1).sum()     # best single digital gain correction
        rows.append(["device Ea (assumed)", f"Ea0={Ea0*1000:.0f} meV spread={spread}", "no gain fix", float(np.linalg.norm(y1 - y0) / np.linalg.norm(y0))])
        rows.append(["device Ea (assumed)", f"Ea0={Ea0*1000:.0f} meV spread={spread}", "global gain fix", float(np.linalg.norm(gain * y1 - y0) / np.linalg.norm(y0))])
# read noise at 77 K (thermal noise ~ sqrt(T)) for the anomaly detector, plain vs noise-aware
for name, (Ws, bs) in models.items():
    for Tk in [300, 77, 4]:
        a = [acc(run_xbar(Ws, bs, Xte, BITS, 0.05, READ, s_, temp_k=Tk), yte) for s_ in SEEDS]
        rows.append(["anomaly acc, thermal read noise", f"{name} T={Tk}K", "prog=0.05", float(np.mean(a))])
with open(f"{R}/onnes_cold{SUF}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["effect", "case", "setting", "value (rel MVM error, or accuracy)"]); w.writerows(rows)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
wr = [r for r in rows if r[0] == "copper wire"]
for Ron in ["Ron=100", "Ron=1000.0", "Ron=10000.0"]:
    ax[0].plot([r[1] for r in wr if r[2] == Ron], [r[3] for r in wr if r[2] == Ron], marker="o", label=Ron)
ax[0].set_yscale("log"); ax[0].set_ylabel("rel MVM error"); ax[0].set_title("Cu wire IR drop, 64x64 [sim]"); ax[0].legend(); ax[0].tick_params(axis="x", labelsize=7)
dv = [r for r in rows if r[0] == "device Ea (assumed)" and r[2] == "global gain fix"]
ax[1].bar(range(len(dv)), [r[3] for r in dv]); ax[1].set_xticks(range(len(dv))); ax[1].set_xticklabels([r[1].replace(" spread=", "\ns=") for r in dv], rotation=90, fontsize=6)
ax[1].set_ylabel("rel error after global gain fix"); ax[1].set_title("Device conductance T-dependence (assumed Ea) [sim]")
plt.tight_layout(); plt.savefig(f"{R}/onnes_cold_bench{SUF}.png", dpi=130); plt.close()

# ---------------------------------------------------------------- (d) energy / operations estimate (ASSUMPTIONS)
macs_mlp = NF * 32 + 32 * 4
macs_lr = NF * 4
feat_ops = T * int(np.log2(T)) * 4 + T * 12           # FFT + moments, rough op count, digital in ALL cases
E_MAC_MCU = 30e-12     # J per int8 MAC incl. memory fetch on a low-power MCU  [ASSUMPTION, 10-100 pJ plausible]
E_OP_MCU = 30e-12      # J per feature-extraction op
E_MAC_AN = 0.2e-12     # J per analog MAC (array only)                         [ASSUMPTION, 0.01-1 pJ plausible]
E_CONV = 20e-12        # J per ADC or DAC conversion (8 bit)                   [ASSUMPTION]
conv_mlp = (NF + 32) + (32 + 4)
P_SLEEP = 2e-6         # W MCU sleep (typical ~1-5 uW)                         [ASSUMPTION]
rows = []
def add(name, e_inf):
    for rate in (1, 1 / 60):
        rows.append([name, f"{rate:.4g} Hz", e_inf * 1e9, e_inf * rate * 1e9, P_SLEEP * 1e9])
add("MCU: feature extraction only", feat_ops * E_OP_MCU)
add("MCU: features + logistic regression (64 MAC)", feat_ops * E_OP_MCU + macs_lr * E_MAC_MCU)
add("MCU: features + MLP (%d MAC)" % macs_mlp, feat_ops * E_OP_MCU + macs_mlp * E_MAC_MCU)
add("Analog crossbar MLP + digital features + ADC/DAC", feat_ops * E_OP_MCU + macs_mlp * E_MAC_AN + conv_mlp * E_CONV)
with open(f"{R}/onnes_energy{SUF}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", "inference_rate", "energy_per_inference_nJ", "average_power_nW", "assumed_MCU_sleep_power_nW"]); w.writerows(rows)
    w.writerow([]); w.writerow(["ASSUMPTIONS", f"E_MAC_MCU={E_MAC_MCU}", f"E_MAC_analog={E_MAC_AN}", f"E_conv={E_CONV}", f"feature_ops={feat_ops}", f"MACs mlp={macs_mlp} lr={macs_lr}"])
plt.figure(figsize=(8, 4)); r1 = [x for x in rows if x[1] == "1 Hz"]
plt.barh([x[0] for x in r1], [x[2] for x in r1]); plt.xlabel("energy per inference (nJ) [assumed energy constants]"); plt.tick_params(axis="y", labelsize=7)
plt.title("Energy per inference estimate; features dominate [ASSUMPTIONS]"); plt.tight_layout(); plt.savefig(f"{R}/onnes_energy{SUF}.png", dpi=130); plt.close()
print("done")
