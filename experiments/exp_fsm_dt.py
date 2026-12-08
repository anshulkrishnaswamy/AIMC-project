"""Decision-tree and FSM mapping benchmarks: analog crossbar vs abstract JJ-loop model. All noise levels are assumptions."""
import csv, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from aimc.crossbar import Crossbar

# ================= decision tree =================
X, y = load_digits(return_X_y=True); X = X / 16.0
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)

def tree_arrays(clf):
    t = clf.tree_
    return t.feature.copy(), t.threshold.copy(), t.children_left.copy(), t.children_right.copy(), t.value[:, 0, :].argmax(1)

def run_tree(feat, thr, left, right, leaf_cls, decisions):
    """decisions: (samples, nodes) boolean 'go right'. Walk the tree digitally (path logic is digital)."""
    n = decisions.shape[0]
    node = np.zeros(n, dtype=int)
    for _ in range(64):
        internal = left[node] != -1
        if not internal.any(): break
        go = decisions[np.arange(n), node]
        nxt = np.where(go, right[node], left[node])
        node = np.where(internal, nxt, node)
    return leaf_cls[node]

def crossbar_decisions(feat, thr, x, bits, prog, read, seed):
    nn = len(feat); nf = x.shape[1]
    A = np.zeros((nn, nf + 1))
    for i in range(nn):
        if left_[i] != -1:
            A[i, feat[i]] = 1.0; A[i, nf] = -thr[i]
    xa = np.hstack([x, np.ones((x.shape[0], 1))])
    cb = Crossbar(A, bits=bits, prog_noise=prog, read_noise=read, seed=seed)
    return cb.mvm(xa) > 0

def jj_decisions(feat, thr, x, K, p_flip, p_loss, seed):
    rng = np.random.default_rng(seed)
    Q = 2 ** K - 1
    nn = len(feat)
    q = np.clip(np.rint(np.clip(thr, 0, 1) * Q), 0, Q).astype(int)
    out = np.zeros((x.shape[0], nn), dtype=bool)
    for s in range(x.shape[0]):
        d = np.stack([(q >> k) & 1 for k in range(K)])
        flip = rng.random(d.shape) < p_flip
        qq = ((d ^ flip) * (2 ** np.arange(K))[:, None]).sum(0)
        c = np.rint(x[s, np.where(feat >= 0, feat, 0)] * Q).astype(int)
        if p_loss > 0: c = rng.binomial(c, 1 - p_loss)
        out[s] = c > qq
    return out

rows = []
for depth in (4, 6, 8, 12):
    clf = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xtr, ytr)
    feat, thr, left_, right_, leaf = tree_arrays(clf)
    ideal_pred = clf.predict(Xte)
    acc_ideal = float((ideal_pred == yte).mean())
    nn_int = int((left_ != -1).sum())
    for bits in (3, 4, 6, 8):
        for read in (0.0, 0.05, 0.2):
            for prog in (0.0, 0.02, 0.05):
                a, ag = [], []
                for seed in range(3):
                    p = run_tree(feat, thr, left_, right_, leaf, crossbar_decisions(feat, thr, Xte, bits, prog, read, seed))
                    a.append((p == yte).mean()); ag.append((p == ideal_pred).mean())
                rows.append(["crossbar", depth, nn_int, f"bits={bits} read={read} prog={prog}", bits, read, prog, float(np.mean(a)), float(np.mean(ag)), acc_ideal])
    for K in (2, 3, 4, 6, 8):
        for p_flip in (0.0, 1e-3, 1e-2):
            a, ag = [], []
            for seed in range(2):
                p = run_tree(feat, thr, left_, right_, leaf, jj_decisions(feat, thr, Xte, K, p_flip, 0.0, seed))
                a.append((p == yte).mean()); ag.append((p == ideal_pred).mean())
            rows.append(["jj", depth, nn_int, f"K={K} p_flip={p_flip}", K, p_flip, 0.0, float(np.mean(a)), float(np.mean(ag)), acc_ideal])
with open("results/dt_mapping.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["backend", "tree_depth", "internal_nodes", "config", "bits_or_K", "read_noise_or_p_flip", "prog_noise", "accuracy", "agreement_with_ideal_tree", "ideal_tree_accuracy"])
    for r in rows: w.writerow([r[0], r[1], r[2], r[3], r[4], r[5], r[6], f"{r[7]:.4f}", f"{r[8]:.4f}", f"{r[9]:.4f}"])

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axs[0]
for read in (0.0, 0.05, 0.2):
    d = [r for r in rows if r[0] == "crossbar" and r[1] == 8 and r[5] == read and r[6] == 0.02]
    ax.plot([r[4] for r in d], [r[7] for r in d], "o-", label=f"read noise {read}")
ax.axhline(rows[0][9] if False else [r for r in rows if r[1] == 8][0][9], color="k", ls=":", label="ideal tree")
ax.set_xlabel("threshold bits"); ax.set_ylabel("test accuracy"); ax.set_title("Crossbar tree: depth 8, prog noise 0.02"); ax.legend(fontsize=7); ax.grid(alpha=.3)
ax = axs[1]
for p_flip in (0.0, 1e-3, 1e-2):
    d = [r for r in rows if r[0] == "jj" and r[1] == 8 and r[5] == p_flip]
    ax.plot([r[4] for r in d], [r[7] for r in d], "o-", label=f"p_flip {p_flip:g}")
ax.axhline([r for r in rows if r[1] == 8][0][9], color="k", ls=":", label="ideal tree")
ax.set_xlabel("loops per threshold K"); ax.set_title("JJ-loop tree: depth 8"); ax.legend(fontsize=7); ax.grid(alpha=.3)
ax = axs[2]
for depth in (4, 6, 8, 12):
    d = [r for r in rows if r[0] == "crossbar" and r[1] == depth and r[4] == 6 and r[5] == 0.05 and r[6] == 0.02]
    ax.bar(str(depth), d[0][7]); 
ax.set_title("Crossbar tree accuracy vs depth (6 bit, read .05, prog .02)"); ax.set_xlabel("tree depth"); ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig("results/dt_mapping.png", dpi=150)

# ================= FSM =================
def make_fsm(S, A, rng): return rng.integers(0, S, (S, A))  # next[state, symbol]

def run_fsm_crossbar(nxt, seqs, prog, read, seed):
    S, A = nxt.shape
    mats = []
    for a in range(A):
        M = np.zeros((S, S)); M[nxt[:, a], np.arange(S)] = 1.0
        mats.append(Crossbar(M, bits=1, prog_noise=prog, read_noise=read, seed=seed * 7 + a))
    n, Tn = seqs.shape
    st_ideal = np.zeros(n, dtype=int); st = np.zeros(n, dtype=int)
    wrong_steps = 0; first_div = np.full(n, Tn)
    for t in range(Tn):
        a_t = seqs[:, t]
        st_ideal = nxt[st_ideal, a_t]
        new = np.empty(n, dtype=int)
        for a in range(A):
            idx = np.where(a_t == a)[0]
            if len(idx) == 0: continue
            onehot = np.zeros((len(idx), S)); onehot[np.arange(len(idx)), st[idx]] = 1.0
            new[idx] = mats[a].mvm(onehot).argmax(1)
        st = new
        bad = st != st_ideal
        wrong_steps += bad.sum()
        first_div = np.where(bad & (first_div == Tn), t, first_div)
    return wrong_steps / (n * Tn), float(np.mean(first_div))

def run_fsm_jj(nxt, seqs, p_flip, p_loss, seed):
    S, A = nxt.shape
    K = int(np.ceil(np.log2(S)))
    rng = np.random.default_rng(seed)
    n, Tn = seqs.shape
    st_ideal = np.zeros(n, dtype=int); st = np.zeros(n, dtype=int)
    wrong = 0; first_div = np.full(n, Tn)
    for t in range(Tn):
        a_t = seqs[:, t]
        st_ideal = nxt[st_ideal, a_t]
        prev = st
        st = nxt[st % S, a_t]
        flips = (rng.random((n, K)) < p_flip)
        st = st ^ (flips * (2 ** np.arange(K))).sum(1)  # state held as K binary fluxon loops, each may flip
        skip = rng.random(n) < p_loss                      # lost input pulse: state does not advance
        st = np.where(skip, prev, st)
        bad = (st % S) != st_ideal
        wrong += bad.sum(); first_div = np.where(bad & (first_div == Tn), t, first_div)
    return wrong / (n * Tn), float(np.mean(first_div))

frows = []
for S in (4, 8, 16, 32, 64):
    rng = np.random.default_rng(S)
    nxt = make_fsm(S, 4, rng); seqs = rng.integers(0, 4, (100, 100))
    for prog in (0.0, 0.05, 0.1, 0.2, 0.4):
        for read in (0.0, 0.2):
            e, fd = run_fsm_crossbar(nxt, seqs, prog, read, 1)
            frows.append(["crossbar", S, f"prog={prog} read={read}", prog, read, e, fd])
    for p_flip in (0.0, 1e-4, 1e-3, 1e-2):
        e, fd = run_fsm_jj(nxt, seqs, p_flip, 0.0, 1)
        frows.append(["jj", S, f"p_flip={p_flip}", p_flip, 0.0, e, fd])
with open("results/fsm_mapping.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["backend", "states", "config", "noise_param", "read_noise", "fraction_steps_in_wrong_state", "mean_first_divergence_step_of_100"])
    for r in frows: w.writerow([r[0], r[1], r[2], r[3], r[4], f"{r[5]:.5f}", f"{r[6]:.1f}"])
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for S in (4, 16, 64):
    d = [r for r in frows if r[0] == "crossbar" and r[1] == S and r[4] == 0.2]
    axs[0].plot([r[3] for r in d], [r[5] for r in d], "o-", label=f"{S} states")
axs[0].set_xlabel("programming noise (fraction of Gmax)"); axs[0].set_ylabel("fraction of steps in wrong state"); axs[0].set_title("FSM on crossbar (read noise 0.2)"); axs[0].legend(); axs[0].grid(alpha=.3)
for S in (4, 16, 64):
    d = [r for r in frows if r[0] == "jj" and r[1] == S and r[3] > 0]
    axs[1].loglog([r[3] for r in d], [max(r[5], 1e-5) for r in d], "o-", label=f"{S} states")
axs[1].set_xlabel("p_flip per loop per step"); axs[1].set_title("FSM on abstract JJ loops"); axs[1].legend(); axs[1].grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig("results/fsm_mapping.png", dpi=150)
print("done")
