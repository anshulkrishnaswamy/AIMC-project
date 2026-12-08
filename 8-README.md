# AIMC-project (private)

Analog in-memory compute (crossbar) simulation, built to be compared with PCB and cryo measurements later. See `ROADMAP.md`.

## What is here
- `aimc/crossbar.py`: crossbar MVM model. Differential conductance pair, conductance quantisation (bits), programming noise, power-law drift, temperature-scaled read noise, optional global drift compensation.
- `sweep.py`: full parameter sweep (1350 configs: size 16..256, bits, programming noise, read noise, temperature, time). Writes `results/sweep.csv` and `results/summary.md`. Seeds are fixed, so runs are reproducible.
- `plot.py`: figures from the sweep CSV.
- `docs/measurement_format.md`: how to log hardware data so it lines up with the sweep.
- `aimc/aihwkit_backend.py`, `aihwkit_sweep.py`: IBM AIHWKIT backend and a sweep comparing it with the NumPy model (`results/aihwkit_summary.md`). Run and verified with aihwkit 0.9.2 + torch 2.14 CPU on Python 3.10. Not calibrated to the NumPy model.
- `docs/pcb_plan.md`: plan for a room-temperature PCB crossbar, to be cooled later (unverified parts).

## Run
    pip install -r requirements.txt
    python sweep.py     # about 10 s
    python plot.py

Optional AIHWKIT run: `pip install -r requirements-aihwkit.txt` then `python aihwkit_sweep.py`.

Results are in `results/summary.md` with figures `results/error_vs_*.png`.

## Caveats
The main sweep comes from a simplified NumPy model with assumed noise values, not from hardware. AIHWKIT results are a second model, not measurements. Treat them as model predictions to be fitted against measurements.
