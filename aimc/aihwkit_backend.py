"""IBM AIHWKIT backend (inference): PCM-like programming noise + drift, output read noise.
Tested: ran with aihwkit 0.9.2 + torch 2.14 (CPU), Python 3.10, Linux x86_64 (see requirements-aihwkit.txt).
Not calibrated to the NumPy model: AIHWKIT's PCM noise model has its own noise levels and
default drift compensation, so numbers are comparable in trend, not in absolute value."""
import numpy as np
import torch
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import InferenceRPUConfig
from aihwkit.inference import PCMLikeNoiseModel


def mvm(W, x, t, read_noise=0.01, g_max=25.0):
    cfg = InferenceRPUConfig()
    cfg.noise_model = PCMLikeNoiseModel(g_max=g_max)
    cfg.forward.out_noise = read_noise
    layer = AnalogLinear(W.shape[1], W.shape[0], bias=False, rpu_config=cfg)
    layer.set_weights(torch.tensor(W, dtype=torch.float32))
    layer.eval()
    layer.program_analog_weights()
    layer.drift_analog_weights(t)
    return layer(torch.tensor(x, dtype=torch.float32)).detach().numpy()
