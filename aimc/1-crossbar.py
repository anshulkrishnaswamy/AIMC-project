"""NumPy model of an analog crossbar MVM. Parameters map to things measurable on a PCB / cryo array."""
import numpy as np

K_B = 8.617e-5  # eV/K


class Crossbar:
    """Differential pair: W = scale * (G+ - G-), G in [0,1].
    bits: conductance levels per device (2**bits, 0 = ideal analog).
    prog_noise: std of programming error (fraction of Gmax).
    read_noise: std of per-read output noise (fraction of output rms).
    nu: drift exponent, G(t) = G0 * (t/t0)^-nu.
    temp_k: temperature; thermal noise std scales as sqrt(temp_k/300) * read_noise.
    """
    def __init__(self, W, bits=0, prog_noise=0.02, read_noise=0.01, nu=0.05, temp_k=300.0, seed=0):
        self.rng = np.random.default_rng(seed)
        self.scale = np.abs(W).max()
        Wn = W / self.scale
        gp, gm = np.clip(Wn, 0, 1), np.clip(-Wn, 0, 1)
        if bits:
            lv = 2 ** bits - 1
            gp, gm = np.round(gp * lv) / lv, np.round(gm * lv) / lv
        self.gp = np.clip(gp + self.rng.normal(0, prog_noise, gp.shape), 0, 1)
        self.gm = np.clip(gm + self.rng.normal(0, prog_noise, gm.shape), 0, 1)
        self.read_noise, self.nu, self.temp_k = read_noise, nu, temp_k

    def mvm(self, x, t=1.0, t0=1.0, compensate=False):
        d = (max(t, t0) / t0) ** (-self.nu)
        W = (self.gp - self.gm) * d * self.scale
        y = x @ W.T
        if compensate:
            y = y / d  # global drift compensation
        sigma = self.read_noise * np.sqrt(self.temp_k / 300.0) * np.sqrt(np.mean(y ** 2))
        return y + self.rng.normal(0, sigma, y.shape)


def rel_error(y, ref):
    return float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
