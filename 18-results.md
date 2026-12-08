# AIMC crossbar / JJ-loop simulation results

Everything below is **simulation**. Nothing here is measured hardware data. Tags used throughout:
- **[SIM-ASSUMPTION]** a number I chose (noise level, device resistance, flip probability). Results depend on it.
- **[AIHWKIT]** produced by IBM's AIHWKIT with its built-in noise models. Not calibrated to any device we own.
- **[LITERATURE-MODEL]** a textbook formula (copper resistivity). Not re-checked against NIST tables here.
- **[EXTRAPOLATION]** a fitted curve evaluated beyond the simulated range. A guess, not a result.

All code, CSVs and PNGs are in this repo; every number below can be regenerated with the scripts in `experiments/`.

## 1. AIHWKIT: what ran and what did not
Ran: AIHWKIT versions 0.9.2, 1.0.0 (CPU, Python 3.10, torch 2.14.1). 64x64 random weights, 64 random inputs, mean of 3 seeds, read noise out_noise=0.01.

| noise model | version | error at 1 s | error at 1 year, drift comp ON | error at 1 year, drift comp OFF |
|---|---|---|---|---|
| PCMLikeNoiseModel | 0.9.2 | 0.11991 | 0.19598 | 0.51610 |
| ReRamWan2022NoiseModel | 0.9.2 | 0.25509 | n/a (model only supports t=1, 1 d, 2 d) | n/a (model only supports t=1, 1 d, 2 d) |
| StateIndependentNoiseModel | 0.9.2 | 0.16680 | 0.73125 | 0.73704 |
| PCMLikeNoiseModel | 1.0.0 | 0.11994 | 0.19607 | 0.51628 |
| ReRamCMONoiseModel | 1.0.0 | 0.03957 | 0.16623 | 0.16804 |
| ReRamWan2022NoiseModel | 1.0.0 | 0.25524 | n/a (model only supports t=1, 1 d, 2 d) | n/a (model only supports t=1, 1 d, 2 d) |
| StateIndependentNoiseModel | 1.0.0 | 0.16680 | 0.73087 | 0.73704 |

What this says: with a PCM-like drift model, drift compensation matters a lot after a year (error about 0.2 with it, about 0.5 without). The ReRAM CMO model (1.0.0 only) has the lowest error in this setup. The StateIndependent model has strong drift in its defaults (error about 0.73 after a year) and global drift compensation barely changes it. These are AIHWKIT defaults, not our device.

AIHWKIT's own `ir_drop` setting (ideal devices, no other noise), relative error:

| N | ir_drop=0 | ir_drop=0.5 | ir_drop=1.0 |
|---|---|---|---|
| 32 | 0.00000 | 0.00010 | 0.00021 |
| 64 | 0.00000 | 0.00032 | 0.00065 |
| 128 | 0.00000 | 0.00100 | 0.00200 |
| 256 | 0.00000 | 0.00227 | 0.00455 |

AIHWKIT's IR-drop term is small at its default settings. It is a compact approximation and is not the same as the explicit circuit solve in section 2.

**Did not work:**
- aihwkit 0.8.0 and 0.9.0: fail to import against torch 2.14 (C++ symbol mismatch) but DO run with torch 2.1.2 CPU; results are in results/aihwkit_models_0.8.0.csv and _0.9.0.csv (same script, same failures as 0.9.2 for ReRamWan2022 times and CustomDrift).
- aihwkit 1.1.0: wheel fails to import with torch 2.14, 2.9.0, 2.8.0, 2.7.1 and 2.4.1 (different missing C++ symbols each time; it was probably built against a torch nightly). Not run.
- aihwkit 1.2.0: source-only on PyPI, not built.
- `CustomDriftPCMLikeNoiseModel`: needs a user-supplied drift model, so it was not run.
- `ReRamWan2022NoiseModel`: only supports t = 1 s, 1 day, 2 days, so the 1 h and 1 year points are missing for it.
- GPU and conda routes: not tried.

![AIHWKIT noise models](results/aihwkit_models.png)

## 2. Wire resistance (IR drop): copper at 300 K, 77 K, 4 K, and superconducting wire
Method [LITERATURE-MODEL]: copper resistivity from Matthiessen's rule with a Bloch-Gruneisen phonon term and a residual term set by RRR = rho(293 K)/rho(4 K). Trace segment: 0.25 mm wide, 35 um thick, 2.54 mm long (one cell pitch). The model gives rho(77 K)/rho(293 K) about 0.12 for RRR 100 and 0.20 for RRR 10. I have **not** checked this against NIST tables yet; check before quoting. RRR for real PCB copper is a [SIM-ASSUMPTION] (I used 10 and 100; published OFHC copper values are roughly 50 to 700 per an IEEE Trans. Magnetics 1983 abstract, PCB foil is likely lower).

Circuit solve: exact sparse nodal analysis (same equations as SPICE). Rows driven at one end, columns end in a virtual ground. Differential pair weights. Device on-resistance Ron is a [SIM-ASSUMPTION].

Segment resistance used:

| case | r per cell (ohm) |
|---|---|
| superconducting wire (R=0) | 0 |
| PCB Cu 4 K, RRR 100 | 4.88e-05 |
| PCB Cu 4 K, RRR 10 | 0.000488 |
| PCB Cu 77 K, RRR 10 | 0.000976 |
| PCB Cu 300 K | 0.005 |
| on-chip thin film, 1 ohm/cell (assumed) | 1 |
| on-chip thin film, 10 ohm/cell (assumed) | 10 |

Relative MVM error from IR drop, 128x128 array:

| case | Ron=10 ohm | Ron=100 ohm | Ron=1000 ohm | Ron=10000 ohm | Ron=100000 ohm |
|---|---|---|---|---|---|
| superconducting wire (R=0) | 4.83e-16 | 4.85e-16 | 4.76e-16 | 4.83e-16 | 4.74e-16 |
| PCB Cu 4 K, RRR 100 | 5.80e-03 | 5.83e-04 | 5.83e-05 | 5.83e-06 | 5.83e-07 |
| PCB Cu 4 K, RRR 10 | 5.55e-02 | 5.80e-03 | 5.83e-04 | 5.83e-05 | 5.83e-06 |
| PCB Cu 77 K, RRR 10 | 1.06e-01 | 1.16e-02 | 1.17e-03 | 1.17e-04 | 1.17e-05 |
| PCB Cu 300 K | 3.90e-01 | 5.68e-02 | 5.95e-03 | 5.98e-04 | 5.98e-05 |
| on-chip thin film, 1 ohm/cell (assumed) | 9.95e-01 | 9.45e-01 | 5.74e-01 | 1.08e-01 | 1.18e-02 |
| on-chip thin film, 10 ohm/cell (assumed) | 1.00e+00 | 9.95e-01 | 9.45e-01 | 5.74e-01 | 1.08e-01 |

The error depends on one number, kappa = N x r_per_cell / Ron. Fit over the sweep: `err = 2.771 * kappa^0.986, R2(log-log)=0.9760, n=128`. So IR-drop error grows about linearly with array size and with wire resistance, and falls with higher device resistance.

Plain reading: a normal copper PCB trace has milliohms per cell, so for kilo-ohm devices IR drop is negligible at 300 K and even less when cold. It only matters for low-resistance devices (tens of ohms) or resistive on-chip wires. Cooling copper helps by a factor of 5 to 100 depending on RRR and temperature, but a superconducting wire (R=0) removes the effect entirely in this model. Caveat: real cryo wiring also has contact and connector resistance, which this model ignores.

![IR drop vs size](results/wire_error_vs_size.png)
![IR drop vs temperature](results/wire_error_vs_temperature.png)
![kappa collapse](results/wire_kappa_collapse.png)

### SPICE check
`ngspice` was **not** available in the build sandbox (no package, no root). Instead, the nodal solver was cross-checked against `ahkab`, an independent pure-Python SPICE-like simulator, on a 4x4 crossbar with 2 ohm wire segments: 1.053e-15 maximum relative difference. The same circuit is written as an ngspice netlist in `netlists/crossbar_4x4.cir` but **was not run in ngspice or KiCad**. A KiCad schematic was not made.

## 3. JJ-loop abstraction
Model (`aimc/jj.py`) [SIM-ASSUMPTION, no device data]: each weight is stored in K stacked loops. A loop holds a small integer number of fluxons (L levels; L=2 is a binary adder, loop k weighted by L^k). Inputs are pulse counts. Each input pulse through a weight emits w output pulses, and the output is read by counting pulses, with no ADC or DAC. Imperfections: p_flip = chance that a loop's stored level reads off by one; p_loss = chance an input pulse is lost.

N=32, L=2, 8-bit input pulse counts, no flips:

| loops K per weight | relative MVM error | output pulses per line (latency proxy) |
|---|---|---|
| 1 | 0.8820 | 147 |
| 2 | 0.3407 | 1222 |
| 3 | 0.1471 | 2972 |
| 4 | 0.0686 | 6437 |
| 5 | 0.0341 | 13316 |
| 6 | 0.0167 | 27096 |
| 7 | 0.0090 | 54636 |
| 8 | 0.0057 | 109697 |

Each extra loop roughly halves the quantisation error and doubles the pulses to count. So accuracy is bought with time: the readout needs about 2^K pulses per weight. Pulse rate is not modelled; at an **assumed** 10 GHz, 1.1e5 pulses (K=8) would take about 11 microseconds per output line. With p_flip=1e-3 the error stops improving beyond about K=5 or 6 (a noise floor), so more loops do not help once flips dominate.

Compared with a crossbar with noise-free cells quantised to the same number of bits (same N=32), the errors are the same to within sampling: crossbar 0.341 / 0.068 / 0.016 / 0.0041 at 2 / 4 / 6 / 8 bits against JJ 0.341 / 0.069 / 0.017 / 0.0057 at K = 2 / 4 / 6 / 8. That is expected: in this model both only quantise the weights, so it is a consistency check, not a finding. The JJ advantage in this abstraction is not accuracy, it is the lack of ADC/DAC, which this sim does not cost in energy or area.

![JJ error and cost](results/jj_error_and_cost_vs_loops.png)
![JJ error vs size](results/jj_error_vs_size.png)

## 4. Scaling-law fits and forecasts
For each dataset I fitted linear, quadratic, cubic, exponential, exponential-plus-floor and power-law curves. 'R2' is in-sample fit quality. 'holdout RMSE' fits the first 60% of points and predicts the last 40%, which is the honest test of extrapolation. With only 5 to 8 points per dataset, high-order polynomials overfit (R2 near 1 but wild predictions), so look at holdout RMSE and AIC (lower is better), not R2 alone.

| dataset | best by AIC | best by holdout | extrapolated value, best-holdout model |
|---|---|---|---|
| IR drop error vs N (1 ohm/cell, Ron 1k, kappa<=0.13) [sim] | cubic | power law | 1.408 at x=256 [EXTRAPOLATION] |
| IR drop error vs N (1 ohm/cell, Ron 100, saturating) [sim] | cubic | power law | 1.527 at x=256 [EXTRAPOLATION] |
| Crossbar digital-noise error vs N (4 bit, prog .02, read .05) [sim, assumed noise] | power law | power law | 0.1472 at x=512 [EXTRAPOLATION] |
| JJ-loop error vs loops K (p_flip=0, quantisation only) [abstract model] | exp+floor | exponential | 4.389e-05 at x=12 [EXTRAPOLATION] |
| JJ-loop error vs loops K (p_flip=1e-3) [abstract model] | exp+floor | power law | 0.01917 at x=12 [EXTRAPOLATION] |
| JJ-loop output pulses per line vs K [abstract model] | exp+floor | exp+floor | 1.747e+06 at x=12 [EXTRAPOLATION] |
| Tiled 1024x1024 layer error vs log2(tile size) [sim, assumed noise] | quadratic | quadratic | 0.1556 at x=12 [EXTRAPOLATION] |

How to read this: IR-drop error is close to linear in N until it saturates near 1, so linear/power fits hold only in the small-error range. JJ-loop quantisation error and pulse count are clean exponentials in K (R2 above 0.99 for exponential); that follows from the model by construction, so it is an assumption confirmed by the sim, not a discovery about hardware. The digital-noise crossbar error grows slowly with N (power law). Any value at x beyond the simulated range is an extrapolation.

![scaling fits](results/scaling_fits.png)

## 5. Decision tree and FSM mapping
**Decision tree** (sklearn digits, depth-8 tree, 92 internal nodes, ideal tree accuracy 0.8426 on the test set). Node tests are done in one analog MVM on a crossbar (feature weight plus a stored threshold), path logic is digital. JJ version: thresholds stored in K loops, features as pulse counts, compare counts.

| backend | config | accuracy | agrees with ideal tree |
|---|---|---|---|
| crossbar | bits=8 read=0.0 prog=0.0 | 0.8444 | 0.9926 |
| crossbar | bits=8 read=0.0 prog=0.02 | 0.7000 | 0.7667 |
| crossbar | bits=4 read=0.05 prog=0.02 | 0.6235 | 0.6920 |
| jj | K=4 p_flip=0.0 | 0.8204 | 0.9352 |
| jj | K=6 p_flip=0.0 | 0.8426 | 1.0000 |
| jj | K=6 p_flip=0.01 | 0.8343 | 0.9750 |

Reading: the crossbar tree is limited by programming noise on the unused (zero) devices of each node row, which add up across 64 features. That is a [SIM-ASSUMPTION] (zero-conductance cells get the same noise as others); real off-state leakage could be better or worse. The JJ version reaches the ideal tree at K=6 loops per threshold, and flips of 1% cost about 1 to 2 points of accuracy.

**FSM** (random FSM, 4 input symbols, 100 sequences of 100 steps). Crossbar: one transition matrix per symbol, state is one-hot, next state is argmax of the analog output. JJ: state stored in ceil(log2 S) binary loops that can flip each step.

| states | crossbar prog noise 0.1 / read 0.2: wrong-state fraction | crossbar prog 0.4 | JJ p_flip 1e-4 | JJ p_flip 1e-3 | JJ p_flip 1e-2 |
|---|---|---|---|---|---|
| 4 | 0.00000 | 0.26480 | 0.00250 | 0.01320 | 0.09090 |
| 16 | 0.00000 | 0.87410 | 0.00590 | 0.05480 | 0.33180 |
| 64 | 0.00000 | 0.97260 | 0.02810 | 0.18550 | 0.67840 |

Reading: the crossbar FSM resets noise every step through the digital argmax, so it is exact until programming noise is large (the margin is a full unit of conductance) and then fails fast. The JJ-loop FSM keeps the state in the loops, so every flip corrupts the state and errors accumulate with the number of steps. The two noise parameters are not comparable units, so this does not say which technology is better.

![DT mapping](results/dt_mapping.png)
![FSM mapping](results/fsm_mapping.png)

## 6. Tiling / compiler prototype
`aimc/tiler.py` splits an out x in matrix into TxT tiles, runs each on a (noisy) crossbar model with its own scaling, and adds partial sums digitally, optionally through a per-tile partial-sum ADC with a range calibrated on training activations. It returns a schedule and statistics (tiles, utilisation, digital adds).

1024x1024 layer, 4-bit cells, prog 0.02, read 0.02 [SIM-ASSUMPTION]:

| tile size | tiles | digital adds per output | relative error |
|---|---|---|---|
| 16 | 4096 | 63 | 0.09574 |
| 32 | 1024 | 31 | 0.10748 |
| 64 | 256 | 15 | 0.11765 |
| 128 | 64 | 7 | 0.12630 |
| 256 | 16 | 3 | 0.13503 |
| 512 | 4 | 1 | 0.14292 |
| 1024 | 1 | 0 | 0.14710 |

MLP 64-256-128-10 on sklearn digits, float baseline accuracy 0.9722. Accuracy with 4-bit cells, prog 0.02, read 0.02, mean of 3 seeds:

| tile size | tiles (whole net) | no partial-sum ADC | 6-bit partial-sum ADC |
|---|---|---|---|
| 8 | 800 | 0.9716 | 0.9728 |
| 16 | 200 | 0.9716 | 0.9722 |
| 32 | 52 | 0.9728 | 0.9710 |
| 64 | 14 | 0.9716 | 0.9685 |
| 128 | 5 | 0.9704 | 0.9710 |
| 256 | 3 | 0.9759 | 0.9747 |

Reading: for this small task, accuracy is within about 1 point of float at every tile size, with or without a 6-bit partial-sum ADC. Smaller tiles need many more tiles and digital adds (32 adds per output at T=32 for a 1024 layer) but give slightly lower error because each tile has its own scale. The task is easy, so this is a smoke test, not a claim about big networks. Note: an earlier version of this benchmark calibrated the ADC range on random data and showed a false accuracy collapse at large tiles; it was fixed by calibrating on each layer's real training activations.

![tiling accuracy](results/tiling_mlp_accuracy.png)
![tiling layer](results/tiling_layer_1024.png)

## 7. What is and is not established
- Established by the sims (given their assumptions): IR drop scales with N r / Ron; copper cooling helps by a factor of 5 to 100 but only matters for low-resistance devices; JJ pulse-count accuracy trades against time exponentially; tiling bookkeeping and partial-sum handling work on a small MLP.
- Assumed, not measured: every noise level, device resistance, RRR of PCB copper, JJ flip and loss probabilities, 10 GHz pulse rate, loop stacking behaviour.
- Not done: ngspice/KiCad runs, GPU or older-torch AIHWKIT builds, real device calibration, energy and area models, large networks.
- Next step that would change confidence most: measure programming noise, read noise and drift on the Stage A board (see `docs/measurement_format.md`) and refit.
