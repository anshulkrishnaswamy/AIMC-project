"""NumPy model of an analog crossbar MVM. Parameters map to things measurable on a PCB / cryo array."""
import numpy as np


class Crossbar:
    """Differential pair: W = sc
