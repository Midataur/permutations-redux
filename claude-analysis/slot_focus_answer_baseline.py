"""Baseline for section 3.28, question 2: how well p_{k+d} can be guessed from what the output position of slot k is
entitled to know without looking at other chains: k, its own answer p_k, and the earlier answers p_0..p_{k-1} (in the input).
Same MLP probe and split as slot_focus_mlp.py.  Usage: python slot_focus_answer_baseline.py MODEL N -> slot_focus/MODEL_ansbase.json"""
import sys, json
import numpy as np
from sklearn.neural_network import MLPClassifier
import slot_focus_common as C
NAME = sys.argv[1]; NW = int(sys.argv[2])
m, W, P, hops, TOK, OUT = C.setup(NAME, NW)
G = m.max_group; ntr = int(0.8 * NW); E = np.eye(G, dtype=np.float32)
res = {}
for d in (1, 3, 8):
    ks = np.arange(G - d)
    used = np.zeros((NW, len(ks), G), np.float32)
    for i, k in enumerate(ks):
        for j in range(k):
            used[np.arange(NW), i, P[:, j]] = 1
    Xa = np.concatenate([np.broadcast_to(E[ks], (NW, len(ks), G)), E[P[:, ks]], used], 2)
    Y = P[:, ks + d]; sel = hops[ntr:, ks + d] >= 2
    clf = MLPClassifier(hidden_layer_sizes=(512,), max_iter=60, early_stopping=True, random_state=0)
    clf.fit(Xa[:ntr].reshape(-1, Xa.shape[2]), Y[:ntr].ravel())
    pr = clf.predict(Xa[ntr:].reshape(-1, Xa.shape[2])).reshape(NW - ntr, -1)
    res[f"d={d}"] = float((pr == Y[ntr:])[sel].mean()); print(NAME, d, res[f"d={d}"], flush=True)
json.dump(res, open(f"slot_focus/{NAME}_ansbase.json", "w"), indent=1)
