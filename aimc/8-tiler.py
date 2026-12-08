"""Tiling prototype: map a big matrix-vector product onto small analog crossbar tiles with digital partial sums."""
import math
import numpy as np
from aimc.crossbar import Crossbar


def compile_matmul(out_dim, in_dim, T):
    """Return the tile schedule: list of dicts with row block rb, column block cb and index ranges.
    Output rows are split into blocks of T, input columns into blocks of T. Partial sums for the same
    row block are added digitally."""
    sched = []
    nrb, ncb = math.ceil(out_dim / T), math.ceil(in_dim / T)
    for rb in range(nrb):
        for cb in range(ncb):
            r0, r1 = rb * T, min((rb + 1) * T, out_dim)
            c0, c1 = cb * T, min((cb + 1) * T, in_dim)
            sched.append(dict(rb=rb, cb=cb, r0=r0, r1=r1, c0=c0, c1=c1, util=((r1 - r0) * (c1 - c0)) / (T * T)))
    stats = dict(tiles=len(sched), row_blocks=nrb, col_blocks=ncb,
                 mean_util=float(np.mean([s["util"] for s in sched])),
                 digital_adds_per_output=(ncb - 1))
    return sched, stats


def _quant(y, bits, scale):
    if not bits:
        return y
    lv = 2 ** (bits - 1) - 1
    return np.clip(np.rint(y / scale * lv), -lv, lv) / lv * scale


class TiledMatrix:
    """Program matrix M (out,in) onto tiles once; run many inputs. xbar kwargs go to Crossbar (bits, noise...)."""
    def __init__(self, M, T, psum_bits=0, calib_x=None, seed=0, **xbar_kw):
        self.M, self.T, self.psum_bits = M, T, psum_bits
        self.sched, self.stats = compile_matmul(M.shape[0], M.shape[1], T)
        self.tiles = [Crossbar(M[s["r0"]:s["r1"], s["c0"]:s["c1"]], seed=seed * 100003 + i, **xbar_kw)
                      for i, s in enumerate(self.sched)]
        self.scales = []
        for s in self.sched:  # digital calibration of the partial-sum range from ideal partial sums
            if psum_bits and calib_x is not None:
                part = calib_x[:, s["c0"]:s["c1"]] @ M[s["r0"]:s["r1"], s["c0"]:s["c1"]].T
                self.scales.append(float(np.abs(part).max()) + 1e-12)
            else:
                self.scales.append(1.0)

    def __call__(self, x, **mvm_kw):
        y = np.zeros((x.shape[0], self.M.shape[0]))
        for s, tile, sc in zip(self.sched, self.tiles, self.scales):
            part = tile.mvm(x[:, s["c0"]:s["c1"]], **mvm_kw)
            y[:, s["r0"]:s["r1"]] += _quant(part, self.psum_bits, sc)
        return y
