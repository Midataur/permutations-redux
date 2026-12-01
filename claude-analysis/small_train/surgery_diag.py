"""Diagnosis: attention from the output position of a one-hop slot to its hop letter, by the letter's position, per head."""
import sys, numpy as np, torch
sys.path.insert(0, ".."); from permdata import trajectories
from surgery_common import *
S = word_sets(); X, P, W = S["tune"]
sd = load("runs/final3_d128.pt")
logits, ats = [], []
for i in range(0, len(X), 500):
    lg, at = forward(sd, X[i:i + 500], attn=True); logits.append(lg); ats.append(torch.stack(at, 1))   # (b, L, H, 25 out, 50)
A = torch.cat(ats).numpy(); pr = torch.cat(logits).argmax(-1).numpy() - NT; ok = pr == P
tr = trajectories(W, 25); hm, H = tr["hopmask"], tr["hops"]
a, b = W // N, W % N; real = a != b
L_, Hh = A.shape[1], A.shape[2]
bins = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24)]
one = H == 1
pos = np.where(hm.any(2), np.argmax(hm, 2), -1)
print("error % of one-hop slots by hop-letter position:", [round(float((~ok)[one & (pos >= lo) & (pos <= hi)].mean() * 100), 3) for lo, hi in bins])
# attention to the hop letter: (word, slot) pairs
wi, ki = np.nonzero(one); ti = pos[wi, ki]
att_hop = A[wi, :, :, ki, ti]                                   # (n, L, H)
touch = real[:, None, :] & ((a[:, None, :] == np.arange(N)[None, :, None]) | (b[:, None, :] == np.arange(N)[None, :, None]))
for l in range(L_):
    row = []
    for h in range(Hh):
        row.append([round(float(att_hop[(ti >= lo) & (ti <= hi), l, h].mean()), 3) for lo, hi in bins])
    print(f"layer {l+1}: attention to the hop letter by position bin, per head:", row)
# the best head per layer: right vs wrong slots, left positions
print("\nleft positions (0-9), mean attention to hop letter, right vs wrong slots, per layer and head:")
left = ti <= 9; okk = ok[wi, ki]
for l in range(L_):
    print(f"layer {l+1}:", [(round(float(att_hop[left & okk, l, h].mean()), 3), round(float(att_hop[left & ~okk, l, h].mean()), 3)) for h in range(Hh)])
# position embeddings: norms by position, and similarity of neighbouring positions
pe = sd["pos.weight"][:25].numpy()
print("\nposition-embedding norm by position:", np.round(np.linalg.norm(pe, axis=1), 2))
cs = [float(pe[t] @ pe[t + 1] / np.linalg.norm(pe[t]) / np.linalg.norm(pe[t + 1])) for t in range(24)]
print("cosine of neighbouring letter positions:", np.round(cs, 2))
