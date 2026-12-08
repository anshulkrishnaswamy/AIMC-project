"""AIHWKIT backend. UNTESTED: written against the AIHWKIT API but never run (not installed in the build sandbox)."""
import numpy as np
import torch
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import InferenceRPUConfig


def mvm(W, x, t, read_noise):
    cfg = InferenceRPUConfig()
    cfg.forward.out_noise = read_noise
    layer = AnalogLinear(W.shape[1], W.shape[0], bias=False, rpu_config=cfg)
    layer.set_weights(torch.tensor(W, dtype=torch.float32))
    layer.eval()
    layer.program_analog_weights()
    layer.drift_analog_weights(t)
    return layer(torch.tensor(x, dtype=torch.float32)).detach().numpy()
