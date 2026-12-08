"""Run every AIHWKIT inference noise model available in the installed version.
Usage: python experiments/exp_aihwkit_models.py   -> results/aihwkit_models_<version>.csv (and *_failures.txt)"""
import csv, sys, os, traceback
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch, aihwkit
import aihwkit.inference as I
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import InferenceRPUConfig

ver = aihwkit.__version__
MODELS = [n for n in ("PCMLikeNoiseModel", "ReRamCMONoiseModel", "ReRamWan2022NoiseModel", "StateIndependentNoiseModel") if hasattr(I, n)]
TIMES = [1, 3600, 86400, 31536000]
rows, fails = [], []

def run(model_name, N, t, comp, out_noise, ir_drop, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(100 + seed)
    W = rng.normal(0, 1, (N, N)).astype("float32"); x = rng.normal(0, 1, (64, N)).astype("float32"); ref = x @ W.T
    cfg = InferenceRPUConfig()
    if model_name == "IDEAL_DEVICE":  # no programming/read/drift noise, no converters: isolates the IR-drop setting
        cfg.noise_model = I.StateIndependentNoiseModel(g_max=25.0, prog_noise_scale=0.0, read_noise_scale=0.0, drift_scale=0.0)
        cfg.forward.inp_res = -1; cfg.forward.out_res = -1
    elif model_name:
        cfg.noise_model = getattr(I, model_name)()
    cfg.drift_compensation = I.GlobalDriftCompensation() if (comp and model_name != "IDEAL_DEVICE") else None
    cfg.forward.out_noise = out_noise
    cfg.forward.ir_drop = ir_drop
    layer = AnalogLinear(N, N, bias=False, rpu_config=cfg)
    layer.set_weights(torch.tensor(W)); layer.eval()
    layer.program_analog_weights(); layer.drift_analog_weights(t)
    y = layer(torch.tensor(x)).detach().numpy()
    return float(np.linalg.norm(y - ref) / np.linalg.norm(ref))

for m in MODELS:
    for N in (32, 64, 128):
        for t in TIMES:
            for comp in (True, False):
                try:
                    e = float(np.mean([run(m, N, t, comp, 0.01, 0.0, s) for s in range(3)]))
                    rows.append([ver, m, N, t, comp, 0.01, 0.0, e])
                except Exception as ex:
                    fails.append(f"{m} N={N} t={t} comp={comp}: {type(ex).__name__}: {str(ex)[:150]}")
# IR drop setting of the AIHWKIT forward pass with an ideal (noise-free) device model, t=1
for ir in (0.0, 0.5, 1.0):
    for N in (32, 64, 128, 256):
        try:
            e = float(np.mean([run("IDEAL_DEVICE", N, 1, True, 0.0, ir, s) for s in range(2)]))
            rows.append([ver, "IDEAL_DEVICE (ir_drop test, no device noise)", N, 1, True, 0.0, ir, e])
        except Exception as ex:
            fails.append(f"ir_drop={ir} N={N}: {type(ex).__name__}: {str(ex)[:150]}")
with open(f"results/aihwkit_models_{ver}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["aihwkit_version", "noise_model", "N", "t_seconds", "global_drift_compensation", "out_noise", "ir_drop", "rel_mvm_error"])
    for r in rows: w.writerow([*r[:7], f"{r[7]:.5f}"])
open(f"results/aihwkit_models_{ver}_failures.txt", "w").write("\n".join(sorted(set(fails))) + "\n")
print(ver, len(rows), "rows,", len(set(fails)), "distinct failures")
