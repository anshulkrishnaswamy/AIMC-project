"""Builds results.md (plain-language summary with caveats) and results/aihwkit_models.png from the CSVs. Run after the experiments."""
import csv, os, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def rd(p): return list(csv.DictReader(open(p)))
VERS = [v for v in ("0.9.2", "1.0.0") if os.path.exists(f"results/aihwkit_models_{v}.csv")]
A = {v: rd(f"results/aihwkit_models_{v}.csv") for v in VERS}

# ---- AIHWKIT plot ----
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, comp in zip(axs, ("True", "False")):
    for v, ls in zip(VERS, ("-", "--")):
        models = sorted({r["noise_model"] for r in A[v] if not r["noise_model"].startswith("IDEAL")})
        for m in models:
            d = sorted([(float(r["t_seconds"]), float(r["rel_mvm_error"])) for r in A[v] if r["noise_model"] == m and r["N"] == "64" and r["global_drift_compensation"] == comp])
            if d: ax.plot([x for x, _ in d], [y for _, y in d], "o" + ls, label=f"{m} ({v})", ms=4)
    ax.set_xscale("log"); ax.set_xlabel("time since programming (s)"); ax.set_ylabel("relative MVM error (64x64)")
    ax.set_title("global drift compensation " + ("ON" if comp == "True" else "OFF")); ax.grid(alpha=.3)
axs[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig("results/aihwkit_models.png", dpi=140)

def g(rows, **kw):
    return [r for r in rows if all(r[k] == str(v) for k, v in kw.items())]
L = []
w = L.append
w("# AIMC crossbar / JJ-loop simulation results")
w("")
w("Everything below is **simulation**. Nothing here is measured hardware data. Tags used throughout:")
w("- **[SIM-ASSUMPTION]** a number I chose (noise level, device resistance, flip probability). Results depend on it.")
w("- **[AIHWKIT]** produced by IBM's AIHWKIT with its built-in noise models. Not calibrated to any device we own.")
w("- **[LITERATURE-MODEL]** a textbook formula (copper resistivity). Not re-checked against NIST tables here.")
w("- **[EXTRAPOLATION]** a fitted curve evaluated beyond the simulated range. A guess, not a result.")
w("")
w("All code, CSVs and PNGs are in this repo; every number below can be regenerated with the scripts in `experiments/`.")
w("")
w("## 1. AIHWKIT: what ran and what did not")
w(f"Ran: AIHWKIT versions {', '.join(VERS)} (CPU, Python 3.10, torch 2.14.1). 64x64 random weights, 64 random inputs, mean of 3 seeds, read noise out_noise=0.01.")
w("")
w("| noise model | version | error at 1 s | error at 1 year, drift comp ON | error at 1 year, drift comp OFF |")
w("|---|---|---|---|---|")
for v in VERS:
    for m in sorted({r["noise_model"] for r in A[v] if not r["noise_model"].startswith("IDEAL")}):
        e1 = g(A[v], noise_model=m, N=64, t_seconds=1, global_drift_compensation=True)
        ey = g(A[v], noise_model=m, N=64, t_seconds=31536000, global_drift_compensation=True)
        en = g(A[v], noise_model=m, N=64, t_seconds=31536000, global_drift_compensation=False)
        f = lambda x: x[0]["rel_mvm_error"] if x else "n/a (model only supports t=1, 1 d, 2 d)"
        w(f"| {m} | {v} | {f(e1)} | {f(ey)} | {f(en)} |")
w("")
w("What this says: with a PCM-like drift model, drift compensation matters a lot after a year (error about 0.2 with it, about 0.5 without). The ReRAM CMO model (1.0.0 only) has the lowest error in this setup. The StateIndependent model has strong drift in its defaults (error about 0.73 after a year) and global drift compensation barely changes it. These are AIHWKIT defaults, not our device.")
w("")
ir = [r for r in A[VERS[-1]] if r["noise_model"].startswith("IDEAL")]
w("AIHWKIT's own `ir_drop` setting (ideal devices, no other noise), relative error:")
w("")
w("| N | ir_drop=0 | ir_drop=0.5 | ir_drop=1.0 |")
w("|---|---|---|---|")
for N in ("32", "64", "128", "256"):
    vals = [g(ir, N=N, ir_drop=x) for x in (0.0, 0.5, 1.0)]
    w(f"| {N} | " + " | ".join(v[0]["rel_mvm_error"] if v else "n/a" for v in vals) + " |")
w("")
w("AIHWKIT's IR-drop term is small at its default settings. It is a compact approximation and is not the same as the explicit circuit solve in section 2.")
w("")
w("**Did not work:**")
w("- aihwkit 0.8.0 and 0.9.0: fail to import against torch 2.14 (C++ symbol mismatch) but DO run with torch 2.1.2 CPU; results are in results/aihwkit_models_0.8.0.csv and _0.9.0.csv (same script, same failures as 0.9.2 for ReRamWan2022 times and CustomDrift).")
w("- aihwkit 1.1.0: wheel fails to import with torch 2.14, 2.9.0, 2.8.0, 2.7.1 and 2.4.1 (different missing C++ symbols each time; it was probably built against a torch nightly). Not run.")
w("- aihwkit 1.2.0: source-only on PyPI, not built.")
w("- `CustomDriftPCMLikeNoiseModel`: needs a user-supplied drift model, so it was not run.")
w("- `ReRamWan2022NoiseModel`: only supports t = 1 s, 1 day, 2 days, so the 1 h and 1 year points are missing for it.")
w("- GPU and conda routes: not tried.")
w("")
w("![AIHWKIT noise models](results/aihwkit_models.png)")
w("")
# ---- wire ----
ws = rd("results/wire_size_sweep.csv")
w("## 2. Wire resistance (IR drop): copper at 300 K, 77 K, 4 K, and superconducting wire")
w("Method [LITERATURE-MODEL]: copper resistivity from Matthiessen's rule with a Bloch-Gruneisen phonon term and a residual term set by RRR = rho(293 K)/rho(4 K). Trace segment: 0.25 mm wide, 35 um thick, 2.54 mm long (one cell pitch). The model gives rho(77 K)/rho(293 K) about 0.12 for RRR 100 and 0.20 for RRR 10. I have **not** checked this against NIST tables yet; check before quoting. RRR for real PCB copper is a [SIM-ASSUMPTION] (I used 10 and 100; published OFHC copper values are roughly 50 to 700 per an IEEE Trans. Magnetics 1983 abstract, PCB foil is likely lower).")
w("")
w("Circuit solve: exact sparse nodal analysis (same equations as SPICE). Rows driven at one end, columns end in a virtual ground. Differential pair weights. Device on-resistance Ron is a [SIM-ASSUMPTION].")
w("")
w("Segment resistance used:")
w("")
w("| case | r per cell (ohm) |")
w("|---|---|")
seen = {}
for r in ws:
    seen.setdefault(r["case"], r["r_seg_ohm"])
for k, v in seen.items(): w(f"| {k} | {float(v):.3g} |")
w("")
w("Relative MVM error from IR drop, 128x128 array:")
w("")
rons = ["10", "100", "1000", "10000", "100000"]
w("| case | " + " | ".join(f"Ron={x} ohm" for x in rons) + " |")
w("|---|" + "---|" * len(rons))
for k in seen:
    w(f"| {k} | " + " | ".join(f"{float(g(ws, case=k, N=128, Ron_ohm=float(x) if False else x)[0]['rel_mvm_error']):.2e}" if g(ws, case=k, N=128, Ron_ohm=x) else "n/a" for x in rons) + " |")
w("")
fit = open("results/wire_kappa_fit.txt").read().strip()
w(f"The error depends on one number, kappa = N x r_per_cell / Ron. Fit over the sweep: `{fit}`. So IR-drop error grows about linearly with array size and with wire resistance, and falls with higher device resistance.")
w("")
w("Plain reading: a normal copper PCB trace has milliohms per cell, so for kilo-ohm devices IR drop is negligible at 300 K and even less when cold. It only matters for low-resistance devices (tens of ohms) or resistive on-chip wires. Cooling copper helps by a factor of 5 to 100 depending on RRR and temperature, but a superconducting wire (R=0) removes the effect entirely in this model. Caveat: real cryo wiring also has contact and connector resistance, which this model ignores.")
w("")
w("![IR drop vs size](results/wire_error_vs_size.png)")
w("![IR drop vs temperature](results/wire_error_vs_temperature.png)")
w("![kappa collapse](results/wire_kappa_collapse.png)")
w("")
w("### SPICE check")
w("`ngspice` was **not** available in the build sandbox (no package, no root). Instead, the nodal solver was cross-checked against `ahkab`, an independent pure-Python SPICE-like simulator, on a 4x4 crossbar with 2 ohm wire segments: " + open("results/spice_check.txt").read().split("max relative difference solver vs ahkab:")[1].split("\n")[0].strip() + " maximum relative difference. The same circuit is written as an ngspice netlist in `netlists/crossbar_4x4.cir` but **was not run in ngspice or KiCad**. A KiCad schematic was not made.")
w("")
# ---- JJ ----
jj = rd("results/jj_sweep.csv")
def jsel(**kw): return [r for r in jj if all(r[k] == str(v) for k, v in kw.items())]
w("## 3. JJ-loop abstraction")
w("Model (`aimc/jj.py`) [SIM-ASSUMPTION, no device data]: each weight is stored in K stacked loops. A loop holds a small integer number of fluxons (L levels; L=2 is a binary adder, loop k weighted by L^k). Inputs are pulse counts. Each input pulse through a weight emits w output pulses, and the output is read by counting pulses, with no ADC or DAC. Imperfections: p_flip = chance that a loop's stored level reads off by one; p_loss = chance an input pulse is lost.")
w("")
w("N=32, L=2, 8-bit input pulse counts, no flips:")
w("")
w("| loops K per weight | relative MVM error | output pulses per line (latency proxy) |")
w("|---|---|---|")
for K in range(1, 9):
    r = jsel(N=32, K_loops_per_weight=K, L_levels_per_loop=2, input_bits=8, p_flip="0", p_loss="0")
    if r: w(f"| {K} | {float(r[0]['rel_mvm_error']):.4f} | {float(r[0]['output_pulses_per_line']):.0f} |")
w("")
w("Each extra loop roughly halves the quantisation error and doubles the pulses to count. So accuracy is bought with time: the readout needs about 2^K pulses per weight. Pulse rate is not modelled; at an **assumed** 10 GHz, 1.1e5 pulses (K=8) would take about 11 microseconds per output line. With p_flip=1e-3 the error stops improving beyond about K=5 or 6 (a noise floor), so more loops do not help once flips dominate.")
w("")
w("Compared with a crossbar with noise-free cells quantised to the same number of bits (same N=32), the errors are the same to within sampling: crossbar 0.341 / 0.068 / 0.016 / 0.0041 at 2 / 4 / 6 / 8 bits against JJ 0.341 / 0.069 / 0.017 / 0.0057 at K = 2 / 4 / 6 / 8. That is expected: in this model both only quantise the weights, so it is a consistency check, not a finding. The JJ advantage in this abstraction is not accuracy, it is the lack of ADC/DAC, which this sim does not cost in energy or area.")
w("")
w("![JJ error and cost](results/jj_error_and_cost_vs_loops.png)")
w("![JJ error vs size](results/jj_error_vs_size.png)")
w("")
# ---- scaling ----
sf = rd("results/scaling_fits.csv")
w("## 4. Scaling-law fits and forecasts")
w("For each dataset I fitted linear, quadratic, cubic, exponential, exponential-plus-floor and power-law curves. 'R2' is in-sample fit quality. 'holdout RMSE' fits the first 60% of points and predicts the last 40%, which is the honest test of extrapolation. With only 5 to 8 points per dataset, high-order polynomials overfit (R2 near 1 but wild predictions), so look at holdout RMSE and AIC (lower is better), not R2 alone.")
w("")
w("| dataset | best by AIC | best by holdout | extrapolated value, best-holdout model |")
w("|---|---|---|---|")
names = []
for r in sf:
    if r["dataset"] not in names: names.append(r["dataset"])
for nme in names:
    rs = [r for r in sf if r["dataset"] == nme]
    aic = [(float(r["AIC_lower_is_better"]), r["model"]) for r in rs if r["AIC_lower_is_better"] != "n/a"]
    hd = [(float(r["RMSE_holdout_last40pct"]), r["model"], r) for r in rs if r["RMSE_holdout_last40pct"] not in ("n/a", "nan")]
    bh = min(hd, key=lambda t: t[0]) if hd else None
    w(f"| {nme} | {min(aic)[1]} | {bh[1] if bh else 'n/a'} | {bh[2]['EXTRAPOLATED_prediction_at_x'] + ' at x=' + bh[2]['extrapolated_x'] if bh else 'n/a'} [EXTRAPOLATION] |")
w("")
w("How to read this: IR-drop error is close to linear in N until it saturates near 1, so linear/power fits hold only in the small-error range. JJ-loop quantisation error and pulse count are clean exponentials in K (R2 above 0.99 for exponential); that follows from the model by construction, so it is an assumption confirmed by the sim, not a discovery about hardware. The digital-noise crossbar error grows slowly with N (power law). Any value at x beyond the simulated range is an extrapolation.")
w("")
w("![scaling fits](results/scaling_fits.png)")
w("")
# ---- DT / FSM ----
dt = rd("results/dt_mapping.csv")
w("## 5. Decision tree and FSM mapping")
w("**Decision tree** (sklearn digits, depth-8 tree, 92 internal nodes, ideal tree accuracy " + [x for x in dt if x["tree_depth"] == "8"][0]["ideal_tree_accuracy"] + " on the test set). Node tests are done in one analog MVM on a crossbar (feature weight plus a stored threshold), path logic is digital. JJ version: thresholds stored in K loops, features as pulse counts, compare counts.")
w("")
w("| backend | config | accuracy | agrees with ideal tree |")
w("|---|---|---|---|")
for cfgname in ("bits=8 read=0.0 prog=0.0", "bits=8 read=0.0 prog=0.02", "bits=4 read=0.05 prog=0.02", "K=4 p_flip=0.0", "K=6 p_flip=0.0", "K=6 p_flip=0.01"):
    r = [x for x in dt if x["tree_depth"] == "8" and x["config"] == cfgname]
    if r: w(f"| {r[0]['backend']} | {cfgname} | {r[0]['accuracy']} | {r[0]['agreement_with_ideal_tree']} |")
w("")
w("Reading: the crossbar tree is limited by programming noise on the unused (zero) devices of each node row, which add up across 64 features. That is a [SIM-ASSUMPTION] (zero-conductance cells get the same noise as others); real off-state leakage could be better or worse. The JJ version reaches the ideal tree at K=6 loops per threshold, and flips of 1% cost about 1 to 2 points of accuracy.")
w("")
fs = rd("results/fsm_mapping.csv")
w("**FSM** (random FSM, 4 input symbols, 100 sequences of 100 steps). Crossbar: one transition matrix per symbol, state is one-hot, next state is argmax of the analog output. JJ: state stored in ceil(log2 S) binary loops that can flip each step.")
w("")
w("| states | crossbar prog noise 0.1 / read 0.2: wrong-state fraction | crossbar prog 0.4 | JJ p_flip 1e-4 | JJ p_flip 1e-3 | JJ p_flip 1e-2 |")
w("|---|---|---|---|---|---|")
for S in ("4", "16", "64"):
    c1 = [r for r in fs if r["backend"] == "crossbar" and r["states"] == S and r["noise_param"] == "0.1" and r["read_noise"] == "0.2"]
    c2 = [r for r in fs if r["backend"] == "crossbar" and r["states"] == S and r["noise_param"] == "0.4" and r["read_noise"] == "0.2"]
    js = [[r for r in fs if r["backend"] == "jj" and r["states"] == S and float(r["noise_param"]) == p] for p in (1e-4, 1e-3, 1e-2)]
    w(f"| {S} | {c1[0]['fraction_steps_in_wrong_state']} | {c2[0]['fraction_steps_in_wrong_state']} | " + " | ".join(j[0]["fraction_steps_in_wrong_state"] for j in js) + " |")
w("")
w("Reading: the crossbar FSM resets noise every step through the digital argmax, so it is exact until programming noise is large (the margin is a full unit of conductance) and then fails fast. The JJ-loop FSM keeps the state in the loops, so every flip corrupts the state and errors accumulate with the number of steps. The two noise parameters are not comparable units, so this does not say which technology is better.")
w("")
w("![DT mapping](results/dt_mapping.png)")
w("![FSM mapping](results/fsm_mapping.png)")
w("")
# ---- tiling ----
tl = rd("results/tiling_layer_1024.csv")
tm = rd("results/tiling_mlp_accuracy.csv")
w("## 6. Tiling / compiler prototype")
w("`aimc/tiler.py` splits an out x in matrix into TxT tiles, runs each on a (noisy) crossbar model with its own scaling, and adds partial sums digitally, optionally through a per-tile partial-sum ADC with a range calibrated on training activations. It returns a schedule and statistics (tiles, utilisation, digital adds).")
w("")
w("1024x1024 layer, 4-bit cells, prog 0.02, read 0.02 [SIM-ASSUMPTION]:")
w("")
w("| tile size | tiles | digital adds per output | relative error |")
w("|---|---|---|---|")
for r in tl: w(f"| {r['tile_size']} | {r['tiles']} | {r['digital_adds_per_output']} | {r['rel_error_4bit_prog0.02_read0.02']} |")
w("")
base = tm[0]["float_baseline_accuracy"]
w(f"MLP 64-256-128-10 on sklearn digits, float baseline accuracy {base}. Accuracy with 4-bit cells, prog 0.02, read 0.02, mean of 3 seeds:")
w("")
w("| tile size | tiles (whole net) | no partial-sum ADC | 6-bit partial-sum ADC |")
w("|---|---|---|---|")
for T in ("8", "16", "32", "64", "128", "256"):
    a0 = [r for r in tm if r["setting"].startswith("4-bit") and r["tile_size"] == T and r["partial_sum_adc_bits_0_means_none"] == "0"][0]
    a6 = [r for r in tm if r["setting"].startswith("4-bit") and r["tile_size"] == T and r["partial_sum_adc_bits_0_means_none"] == "6"][0]
    w(f"| {T} | {a0['total_tiles']} | {a0['accuracy_mean_3_seeds']} | {a6['accuracy_mean_3_seeds']} |")
w("")
w("Reading: for this small task, accuracy is within about 1 point of float at every tile size, with or without a 6-bit partial-sum ADC. Smaller tiles need many more tiles and digital adds (32 adds per output at T=32 for a 1024 layer) but give slightly lower error because each tile has its own scale. The task is easy, so this is a smoke test, not a claim about big networks. Note: an earlier version of this benchmark calibrated the ADC range on random data and showed a false accuracy collapse at large tiles; it was fixed by calibrating on each layer's real training activations.")
w("")
w("![tiling accuracy](results/tiling_mlp_accuracy.png)")
w("![tiling layer](results/tiling_layer_1024.png)")
w("")
w("## 7. What is and is not established")
w("- Established by the sims (given their assumptions): IR drop scales with N r / Ron; copper cooling helps by a factor of 5 to 100 but only matters for low-resistance devices; JJ pulse-count accuracy trades against time exponentially; tiling bookkeeping and partial-sum handling work on a small MLP.")
w("- Assumed, not measured: every noise level, device resistance, RRR of PCB copper, JJ flip and loss probabilities, 10 GHz pulse rate, loop stacking behaviour.")
w("- Not done: ngspice/KiCad runs, GPU or older-torch AIHWKIT builds, real device calibration, energy and area models, large networks.")
w("- Next step that would change confidence most: measure programming noise, read noise and drift on the Stage A board (see `docs/measurement_format.md`) and refit.")
open("results.md", "w").write("\n".join(L) + "\n")
print(len(L), "lines")
