import numpy as np

try:
    import torch
    from aihwkit.nn import AnalogLinear
    from aihwkit.simulator.configs import InferenceRPUConfig
    HAVE_AIHWKIT = True
excep
