# Measurement format

To compare hardware data with the simulation, log one row per measurement in the same columns as `results/sweep.csv`:

| column | meaning |
|---|---|
| rows, cols | array size used |
| bits | conductance levels per device as bits (0 = analog / not quantised) |
| prog_noise | std of programming error, fraction of Gmax (measure by write-verify histogram) |
| read_noise | std of repeated-read output noise as fraction of output rms |
| drift_nu | fitted drift exponent, G(t) = G0 (t/t0)^-nu |
| temp_k | stage temperature in kelvin |
| t_seconds | time since programming |
| rel_err_raw | ||y_meas - y_ideal|| / ||y_ideal|| over >=128 random input vectors |
| rel_err_drift_comp | same after dividing by a single global drift factor |

Protocol: draw a random weight matrix W (seed logged), program the differential pair, apply random inputs x, record y, compute y_ideal = x W^T in software. The simulator uses the same definition (`aimc/crossbar.py`, `sweep.py`).
Unknowns to fit from hardware: prog_noise, read_noise at each temperature, drift_nu, and any effects the model lacks (wire resistance / IR drop, device-to-device variation, nonlinearity).
