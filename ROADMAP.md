# Roadmap

1. **Simulation (now).** NumPy crossbar model with bits, programming noise, read noise, drift and temperature. Sweeps and figures in `results/`. Next: calibrate the NumPy model and AIHWKIT to each other, run more sweeps through IBM AIHWKIT (`aimc/aihwkit_backend.py`, first comparison done in `results/aihwkit_summary.md`), add IR drop and device variation, add a small NN accuracy benchmark.
2. **PCB.** Pick a small array (e.g. 8x8 to 16x16) built from discrete or available devices. Define the measurement protocol in `docs/measurement_format.md`. Measure at room temperature first and fit prog_noise, read_noise, drift_nu.
3. **Cryo measurement (Onnes).** Repeat the same protocol on a cryo / superconducting array at several stage temperatures. Compare against the simulation with the same CSV columns, update the model where it disagrees.
4. **Report.** Simulated vs measured error vs size, bits and temperature for grant and funding material.
