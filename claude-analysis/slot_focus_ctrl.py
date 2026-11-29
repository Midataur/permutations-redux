"""Control for section 3.28, question 1: at the output position of slot k, per-slot linear probes for which letters touch
point k and which are hops of k's chain (own slot), against the same probes for slot k+1 (another slot).  If the residual
stream only held a summary of the whole word, the two would be decoded equally well.
Ridge as in slot_focus.py (60% fit, 20% penalty, 20% score), pooled AUC.
Usage: python slot_focus_ctrl.py MODEL [N_WORDS] -> slot_focus/MODEL_ctrl.json"""
import sys, json
import numpy as np
import slot_focus_common as C
from permdata import trajectories
from elem_tools import trajectories_elem

NAME = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else (2000 if NAME == "elem" else 3000)
m, W, P, hops, TOK, OUT = C.setup(NAME, NW)
G, L = m.max_group, len(m.layers)
if NAME == "elem":
    hop = trajectories_elem(W, hopmask=True)["hopmask"]
    touch = np.stack([(W > 0) & ((W - 1 == k) | (W == k)) for k in range(G)], 1)
else:
    hop = trajectories(W, 25)["hopmask"]; a, b = W // 25, W % 25
    touch = np.stack([(a != b) & ((a == k) | (b == k)) for k in range(G)], 1)
H = C.hidden(m, TOK, OUT)
ntr, nva = int(0.6 * NW), int(0.8 * NW)
LAMS = [1e-3, 1e-2, 1e-1, 1, 10, 100]


def auc(score, y):
    y = y.astype(bool); pos, neg = score[y], score[~y]
    r = np.argsort(np.argsort(np.concatenate([pos, neg])))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


res = {t: np.zeros((L + 1, G)) for t in ("touch_own", "touch_next", "hop_own", "hop_next")}
for l in range(L + 1):
    for k in range(G):
        Xf = H[l, :, k]; mu = Xf[:ntr].mean(0); sd = Xf[:ntr].std(0) + 1e-6
        Z = np.concatenate([(Xf - mu) / sd, np.ones((NW, 1), np.float32)], 1); A = Z[:ntr]; ev, V = np.linalg.eigh(A.T @ A)
        j = (k + 1) % G
        for nm, Y in (("touch_own", touch[:, k]), ("touch_next", touch[:, j]), ("hop_own", hop[:, k]), ("hop_next", hop[:, j])):
            Y = Y.astype(np.float32); VtAtY = V.T @ (A.T @ Y[:ntr]); best = None
            for lam in LAMS:
                Wt = V @ (VtAtY / (ev + lam * ntr)[:, None]); err = ((Z[ntr:nva] @ Wt - Y[ntr:nva]) ** 2).sum()
                if best is None or err < best[0]:
                    best = (err, Wt)
            res[nm][l, k] = auc((Z[nva:] @ best[1]).ravel(), Y[nva:].ravel())
    print(NAME, l, {nm: round(float(v[l].mean()), 3) for nm, v in res.items()}, flush=True)
json.dump({nm: v.mean(1).tolist() for nm, v in res.items()}, open(f"slot_focus/{NAME}_ctrl.json", "w"), indent=1)
