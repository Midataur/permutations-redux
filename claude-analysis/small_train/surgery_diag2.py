"""Where do block 4 head 4 and block 5 head 1 look on one-hop slots with the hop letter in positions 0-9, right vs wrong?"""
import sys, numpy as np, torch
sys.path.insert(0, ".."); from permdata import trajectories
from surgery_common import *
S = word_sets(); X, P, W = S["tune"]
sd = load("runs/final3_d128.pt")
ats, lgs = [], []
for i in range(0, len(X), 500):
    lg, at = forward(sd, X[i:i + 500], attn=True); lgs.append(lg); ats.append(torch.stack(at, 1))
A = torch.cat(ats).numpy(); pr = torch.cat(lgs).argmax(-1).numpy() - NT; ok = pr == P
tr = trajectories(W, 25); hm, H = tr["hopmask"], tr["hops"]
a, b = W // N, W % N; real = a != b
pos = np.where(hm.any(2), np.argmax(hm, 2), -1)
wi, ki = np.nonzero((H == 1) & (pos <= 9) & (pos >= 0)); ti = pos[wi, ki]; okk = ok[wi, ki]
ans = P[wi, ki]
def cats(l, h):
    out = {"hop letter": [], "other letters touching the slot": [], "letters touching the answer (not hop)": [], "other letters": [],
           "earlier outputs": [], "own position": [], "letters right of the hop": []}
    for n in range(len(wi)):
        w_, k_, t_ = wi[n], ki[n], ti[n]; att = A[w_, l, h, k_]
        tk = real[w_] & ((a[w_] == k_) | (b[w_] == k_)); ta = real[w_] & ((a[w_] == ans[n]) | (b[w_] == ans[n]))
        m_hop = np.zeros(NL, bool); m_hop[t_] = True
        out["hop letter"].append(att[t_])
        out["other letters touching the slot"].append(att[:NL][tk & ~m_hop].sum())
        out["letters touching the answer (not hop)"].append(att[:NL][ta & ~m_hop].sum())
        out["other letters"].append(att[:NL][~tk & ~ta].sum())
        out["earlier outputs"].append(att[NL:NL + k_].sum()); out["own position"].append(att[NL + k_])
        out["letters right of the hop"].append(att[t_ + 1:NL].sum())
    return {k: (round(float(np.mean(np.array(v)[okk])), 3), round(float(np.mean(np.array(v)[~okk])), 3)) for k, v in out.items()}
print("one-hop slots, hop letter in positions 0-9:", len(wi), "of which wrong:", int((~okk).sum()))
for l, h in ((3, 3), (3, 0), (4, 0)):
    print(f"block {l+1} head {h+1} (right slots, wrong slots):", cats(l, h))
# what does the model answer on these wrong slots?
pw = pr[wi, ki][~okk]; kw = ki[~okk]
print("wrong answers equal to the slot itself:", int((pw == kw).sum()), "of", len(pw))
