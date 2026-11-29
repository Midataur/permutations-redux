"""Nonlinear check for section 3.28, question 2: an MLP probe (one hidden layer of 512) at the output position of slot k,
pooled over k (input: residual stream + one-hot k), for the answer p_{k+d}, d = 0 (own answer, positive control), +1, +3, +8
(later slots, not yet in the input), on slots whose chain has 2 or more hops.  Train on 80% of the words, score on 20%.
Usage: python slot_focus_mlp.py MODEL [N_WORDS] -> slot_focus/MODEL_mlp.json"""
import sys, json
import numpy as np
from sklearn.neural_network import MLPClassifier
import slot_focus_common as C

NAME = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
m, W, P, hops, TOK, OUT = C.setup(NAME, NW)
G, L = m.max_group, len(m.layers)
H = C.hidden(m, TOK, OUT)                                # (L+1, NW, G, D)
ntr = int(0.8 * NW)
res = {}
for l in sorted(set([2, 3, L - 1, L])):
    for d in (0, 1, 3, 8):
        ks = np.arange(G - d)
        Xa = np.concatenate([H[l][:, ks], np.broadcast_to(np.eye(G, dtype=np.float32)[ks], (NW, len(ks), G))], 2)
        Y, Hp = P[:, ks + d], hops[:, ks + d]
        Xtr, Ytr = Xa[:ntr].reshape(-1, Xa.shape[2]), Y[:ntr].ravel()
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = MLPClassifier(hidden_layer_sizes=(512,), max_iter=60, early_stopping=True, random_state=0)
        clf.fit((Xtr - mu) / sd, Ytr)
        pr = clf.predict((Xa[ntr:].reshape(-1, Xa.shape[2]) - mu) / sd).reshape(NW - ntr, -1)
        sel = Hp[ntr:] >= 2
        res[f"layer {l}, d={d}"] = dict(acc_2plus_hops=float((pr == Y[ntr:])[sel].mean()), acc_all=float((pr == Y[ntr:]).mean()))
        print(NAME, l, d, res[f"layer {l}, d={d}"], flush=True)
json.dump(res, open(f"slot_focus/{NAME}_mlp.json", "w"), indent=1)
