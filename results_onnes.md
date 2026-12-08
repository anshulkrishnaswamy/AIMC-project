# Onnes project leads: simulation tests on synthetic data

Everything here is **simulation on synthetic data**. No real tank, sensor or crossbar data. Energy numbers use stated assumptions, not measurements. Script: `experiments/onnes_leads.py` (`AMP=0.35` env var gives the harder variant, files with `_hard`). Seeds are fixed.

## 0. AIHWKIT versions
aihwkit 0.8.0 and 0.9.0 run with torch 2.1.2 CPU (they fail with torch 2.14). Same model comparison script, results in `results/aihwkit_models_0.8.0.csv` and `_0.9.0.csv`. PCM-like model, N=128, 1 year: error 0.2127 with drift compensation and 0.5176 without, for 0.8.0, 0.9.0, 0.9.2 and 1.0.0. The versions agree to 3 digits, so version choice does not matter for this noise model. aihwkit 1.1.0 did not import with torch 2.14, 2.9.0, 2.8.0, 2.7.1 or 2.4.1 (a different missing C++ symbol each time). 1.2.0 is source-only and was not built.

## a) Tank health anomaly detector (4 classes: normal, pump fault, slow leak, thermal excursion)
Synthetic vibration, pressure and temperature windows, 16 features, MLP 16-32-4 (640 MACs). Deployed on the NumPy crossbar model (4-bit cells, read noise 0.02) and on AIHWKIT PCM-like noise with drift out to 1 year.

Easy variant (`onnes_anomaly.csv`, `onnes_anomaly_accuracy.png`): every method is at 0.98 until programming noise reaches 0.2 (plain 0.939, noise-aware 0.947). A tiny digital logistic regression (int8 weights, 64 MACs) also gets 0.984. So this task does not need a neural net on analog hardware.

Hard variant (anomalies 0.35x as strong, `onnes_anomaly_hard.csv`, `onnes_anomaly_accuracy_hard.png`): float accuracy about 0.84 (logistic regression 0.835). On the crossbar:

| prog noise | plain-trained | noise-aware (sigma 0.10) |
|---|---|---|
| 0 | 0.830 | 0.838 |
| 0.05 | 0.805 | 0.832 |
| 0.10 | 0.771 | 0.817 |
| 0.20 | 0.714 | 0.758 |

Noise-aware training recovers about 3 to 5 points at moderate noise. AIHWKIT PCM-like noise with drift compensation leaves accuracy unchanged out to 1 year on both models (easy variant; see the CSV). That PCM model's noise level is lower than the crossbar noise swept above.

## b) Level / boil-off estimator (regression, 3 sensors to fill fraction)
`onnes_level.csv`, `onnes_level_rmse.png`. Float RMSE is 0.020 for plain, which is about the input noise floor (0.020). On the crossbar (4-bit): plain 0.030 at zero programming noise, 0.042 / 0.065 / 0.106 / 0.172 at noise 0.02 / 0.05 / 0.10 / 0.20. Noise-aware: 0.038 at zero noise (worse, the float noise-aware net is less accurate: 0.038), then 0.042 / 0.056 / 0.084 / 0.135. So noise-aware training costs accuracy at low noise and wins above about 0.02. Regression is more sensitive to analog noise than the classifier: at programming noise 0.05 the level error (0.056 to 0.065 fill fraction) is 3x the sensor-limited floor. Boil-off rate would need level differences over time, which amplifies this error. Not simulated.

## c) 77 K test bench
`onnes_cold.csv`, `onnes_cold_bench.png`.
- Copper wire (64x64, relative MVM error): at Ron = 1 kohm, 300 K 1.7e-3, 77 K (RRR 10) 3.4e-4, 77 K (RRR 100) 2.0e-4, 4 K (RRR 100) 1.7e-5. Cooling helps wire error by 5x to 100x, and it was already small for kilo-ohm devices. At Ron = 100 ohm, 300 K gives 1.7e-2. The copper model is Bloch-Gruneisen plus an assumed RRR, not checked against NIST tables.
- Device conductance temperature dependence is the larger risk, and it is an **assumption**: I modelled thermally activated conduction G(T) = G300 * exp(-Ea/k (1/T - 1/300)), weights programmed at 300 K and read at 77 K. A uniform activation energy only scales every weight, and one digital gain fix removes it (error 1e-10). A spread in Ea between devices cannot be fixed that way. Error after the gain fix, spread 10%: 2.3% at Ea0 = 2 meV, 5.7% at 5 meV, 11% at 10 meV, 33% at 30 meV. Spread 30%: 6.7%, 17%, 34%, 80%. Real devices at 77 K may behave differently, or freeze out. This needs a measurement before anything is claimed.
- Thermal read noise falls with sqrt(T) in the model, but accuracy of the detector is unchanged between 300 K, 77 K and 4 K because programming noise dominates, not thermal noise.
Implication: program and calibrate the array at the operating temperature, and measure per-device conductance at 77 K.

## d) Does analog beat a microcontroller here? Honest check
`onnes_energy.csv`, `onnes_energy.png`. Assumed constants: 30 pJ per int8 MAC and per feature op on a low-power MCU, 0.2 pJ per analog MAC, 20 pJ per ADC or DAC conversion, 2 uW MCU sleep power. Feature extraction (FFT and statistics, about 2300 ops) is digital in every case.

Per inference: features only 69 nJ, features + logistic regression 71 nJ, features + MLP on MCU 88 nJ, features + MLP on analog 71 nJ (the analog array saves 17 nJ of MAC energy but spends 1.5 nJ on converters). At one inference per second the average power is about 70 to 90 nW, against an assumed 2000 nW of MCU sleep power. **Conclusion for these tasks: no.** Feature extraction and sleep power dominate, a 64-MAC digital model does as well on the easy task and nearly as well on the hard one, and the analog MLP adds noise sensitivity. Analog compute only pays off for much larger models (thousands of MACs per decision) or high inference rates. The energy constants above are assumptions, so treat the size of the gap as indicative only.

## What is not done
No real data, no hardware, no calibration of the noise sizes to a device. The anomaly classes and level physics are made up for illustration. The level model uses an invented sensor relation.
