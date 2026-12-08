# AIMC-project (private)

Analog in-memory compute (crossbar) simulation, built to be compared with PCB and cryo measurements later. See `ROADMAP.md`.

## What is here
- `aimc/crossbar.py`: crossbar MVM model. Differential conductance pair, conductance quantisation (bits), programming noise, power-law drift, temperature-scaled read noise, optional global drift compensation.
- `sweep.py`: full parameter sweep (1350 configs: size 16..256, bits, programming noise, read noise, temperature, time). Writes `results/sweep.csv` and `results/summary.md`. Seeds are fixed, so runs are reproducible.
- `plot.py`: figures from the sweep CSV.
- `docs/measurement_format.md`: how to log hardware data so it lines up with the sweep.
- `aimc/aihwkit_backend.py`: IBM AIHWKIT backend. **Untested**: written against the AIHWKIT API but never run, because AIHWKIT was not installable in the build sandbox.

## Run
    pip install numpy matplotlib
    python sweep.py     # about 10 s
    python plot.py

Results are in `results/summary.md` with figures `results/error_vs_*.png`.

## Caveats
All numbers come from a simplified NumPy model with assumed noise values, not from hardware or AIHWKIT. Treat them as model predictions to be fitted against measurements.
