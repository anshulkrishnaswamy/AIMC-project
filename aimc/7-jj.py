"""Abstract Josephson-junction (JJ) loop array model. ALL PARAMETERS ARE ASSUMPTIONS, nothing here is device data.

Each weight is stored in K stacked superconducting loops. Loop k holds n_k fluxons (an integer 0..L-1) and has
significance L**k (binary-style adder when L=2), so a weight is the integer sum_k n_k * L**k, with a sign.
Input value x is a pulse count c in 0..P (P = 2**b - 1). Each input pulse through a weight emits w output pulses
(the stacked loops add their weighted pulse trains). The output is read by counting pulses: no ADC, no DAC.
Imperfections modelled:
  p_flip : per read, probability that a loop's stored fluxon number is off by +-1 (state read / thermal-like error)
  p_loss : per input pulse, probability that the pulse is lost or miscounted
"""
import numpy as np


def jj_mvm(W, x, K=4, L=2, b=4, p_flip=0.0, p_loss=0.0, rng=None):
    """W (m,n) real weights, x (batch,n) real inputs. Returns (y_hat, pulses_per_output_mean)."""
    rng = np.random.default_rng() if rng is None else rng
    m, n = W.shape
    wmax, xmax = np.abs(W).max(), np.abs(x).max()
    Q = L ** K - 1
    P = 2 ** b - 1
    q = np.rint(np.abs(W) / wmax * Q).astype(np.int64)             # integer weight level
    sw = np.sign(W)
    c = np.rint(np.abs(x) / xmax * P).astype(np.int64)             # pulse counts
    sx = np.sign(x)
    digits = np.stack([(q // L ** k) % L for k in range(K)], axis=0)  # (K,m,n)
    batch = x.shape[0]
    if p_flip > 0:
        d = np.broadcast_to(digits[:, None], (K, batch, m, n)).copy()
        flip = rng.random(d.shape) < p_flip
        step = np.where(rng.random(d.shape) < 0.5, 1, -1)
        d = np.clip(d + flip * step, 0, L - 1)
        wq = sum(d[k] * L ** k for k in range(K))                  # (batch,m,n)
    else:
        wq = np.broadcast_to(q[None], (batch, m, n))
    if p_loss > 0:
        c = rng.binomial(c, 1.0 - p_loss)
    contrib = wq * c[:, None, :] * (sw[None] * sx[:, None, :])     # signed pulse counts
    counts = contrib.sum(axis=2)                                   # (batch,m) net counter value
    pulses = (wq * c[:, None, :]).sum(axis=2).mean()               # output pulses emitted per output line
    y = counts * (wmax / Q) * (xmax / P)
    return y, float(pulses)


def jj_error(N, K, L, b, p_flip, p_loss, seed=0, batch=48):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1, (N, N)); x = rng.normal(0, 1, (batch, N))
    y, pulses = jj_mvm(W, x, K, L, b, p_flip, p_loss, rng)
    ref = x @ W.T
    return float(np.linalg.norm(y - ref) / np.linalg.norm(ref)), pulses
