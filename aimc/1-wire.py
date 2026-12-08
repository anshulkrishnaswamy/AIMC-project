"""Wire resistance (IR drop) in a resistive crossbar, plus copper / superconductor wire models.

Circuit: rows driven by ideal voltage sources at the left end, columns end in a virtual ground
(transimpedance amplifier input) at the bottom. Every row/column segment between neighbouring
cells has resistance r_seg (ohm). Device (i,j) has conductance G[i,j] between row node (i,j)
and column node (i,j). Solved exactly with sparse nodal analysis (the same equations SPICE solves).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import quad

THETA_D_CU = 343.0  # Debye temperature of copper (K), literature value, not re-verified here
RHO_CU_293 = 1.68e-8  # ohm m, annealed copper at ~293 K (textbook value, not re-verified here)


def _bg_integral(x):
    f = lambda t: t ** 5 / ((np.exp(t) - 1.0) * (1.0 - np.exp(-t)))
    return quad(f, 0.0, x)[0]


def cu_resistivity(T, rrr=100.0, theta=THETA_D_CU, rho293=RHO_CU_293):
    """Copper resistivity (ohm m) at temperature T (K): Matthiessen's rule,
    rho = rho_res + rho_phonon(T), phonon part from the Bloch-Gruneisen form.
    rrr = rho(293 K)/rho(4 K) sets the residual (impurity) term. MODEL, not measured data:
    check against NIST tables before relying on 77 K / 4 K values."""
    g = lambda t: (t / theta) ** 5 * _bg_integral(theta / t) if t > 0 else 0.0
    A = (rho293 - rho293 / rrr) / g(293.0)  # fix so that rho(293) = rho293 exactly, rho(0) = rho293/rrr
    return rho293 / rrr + A * g(max(T, 1e-3))


def seg_resistance(T=300.0, rrr=10.0, length=2.54e-3, width=0.25e-3, thick=35e-6):
    """Resistance of one trace segment (ohm). Defaults: 0.25 mm wide, 1 oz (35 um) copper, 2.54 mm pitch."""
    return cu_resistivity(T, rrr) * length / (width * thick)


class WireCrossbar:
    def __init__(self, G, r_seg):
        self.G = np.asarray(G, float)
        self.r = float(r_seg)
        n, m = self.G.shape  # n rows (inputs), m columns (outputs)
        self.n, self.m = n, m
        if self.r <= 0:
            self.lu = None
            return
        gw = 1.0 / self.r
        idx_r = lambda i, j: i * m + j
        idx_c = lambda i, j: n * m + i * m + j
        N = 2 * n * m
        rows, cols, vals = [], [], []
        def add(a, b, g):
            rows.extend([a, a, b, b]); cols.extend([a, b, b, a]); vals.extend([g, -g, g, -g])
        def diag(a, g):
            rows.append(a); cols.append(a); vals.append(g)
        for i in range(n):
            for j in range(m):
                add(idx_r(i, j), idx_c(i, j), self.G[i, j])          # device
                if j == 0: diag(idx_r(i, j), gw)                      # segment from source
                else: add(idx_r(i, j), idx_r(i, j - 1), gw)           # row wire
                if i == n - 1: diag(idx_c(i, j), gw)                  # segment to virtual ground
                else: add(idx_c(i, j), idx_c(i + 1, j), gw)           # column wire
        A = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
        self.lu = spla.splu(A)
        self.gw = gw

    def currents(self, V):
        """V: (batch, n) row voltages -> (batch, m) column currents into virtual ground."""
        V = np.atleast_2d(V)
        if self.lu is None:
            return V @ self.G
        b = np.zeros((2 * self.n * self.m, V.shape[0]))
        b[0:self.n * self.m:self.m, :] = self.gw * V.T  # source injects into first node of each row
        sol = self.lu.solve(b)
        last = sol[self.n * self.m + (self.n - 1) * self.m: 2 * self.n * self.m, :]  # col nodes of last row
        return (self.gw * last).T


def diff_mvm(W, x, Ron, r_seg, Roff_ratio=0.0):
    """Differential pair MVM with wire resistance. W (m,n) weights, x (batch,n). Returns (y_ideal, y_wire).
    Conductance g in [0,1] maps to G = Gmax*g, Gmax = 1/Ron."""
    scale = np.abs(W).max()
    Wn = W / scale
    Gmax = 1.0 / Ron
    gp, gm = np.clip(Wn, 0, 1) * Gmax, np.clip(-Wn, 0, 1) * Gmax
    ideal = x @ W.T
    ip = WireCrossbar(gp.T, r_seg).currents(x)
    im = WireCrossbar(gm.T, r_seg).currents(x)
    y = (ip - im) / Gmax * scale
    return ideal, y
