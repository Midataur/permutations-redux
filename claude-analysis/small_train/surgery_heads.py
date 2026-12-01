"""Per-head attention sharpness on top of the all-six weight average: coordinate search over the 20 heads, scaling each head's
attention logits (equivalently its query weights) by alpha; keep a change only if it gains >= 5 tuning words of 5,000.
Then check on a second fresh set of 5,000 words (seed 4048) and save the edited weights."""
import json, numpy as np, torch
from surgery_common import *
S = word_sets(); X, P, W = S["tune"]
W2 = np.random.default_rng(4048).integers(0, NT, (5000, NL)); X2, P2 = tokens(W2)
CK = ["runs/final2_d128.pt", "runs/r2_d128.pt", "runs/final3_d128.pt", "runs/r3_d128.pt", "runs/final3b_d128.pt", "runs/r3b_d128.pt"]
sds = [load(c) for c in CK]; soup = {n: sum(s[n] for s in sds) / len(sds) for n in sds[0]}
torch.save({"model": soup}, "runs/soup6_d128.pt")
qs = torch.ones(5, 4)
base = word_acc(soup, X, P, qscale=qs)[1]; print("soup, tuning words:", base, flush=True)
log = []
for sweep in range(2):
    changed = False
    for l in range(5):
        for h in range(4):
            best_a, best = qs[l, h].item(), base
            for f in (0.7, 0.85, 1.15, 1.3, 1.6):
                q2 = qs.clone(); q2[l, h] = qs[l, h] * f
                acc = word_acc(soup, X, P, qscale=q2)[1]
                if acc >= best + 0.001:
                    best_a, best = qs[l, h].item() * f, acc
            if best > base:
                qs[l, h] = best_a; base = best; changed = True
                log.append(dict(sweep=sweep, block=l + 1, head=h + 1, scale=best_a, tuning_acc=best)); print(log[-1], flush=True)
    if not changed:
        break
print("scales:\n", qs.numpy().round(3))
r = dict(scales=qs.tolist(), log=log,
         tune_soup=word_acc(soup, X, P)[1], tune_soup_scaled=word_acc(soup, X, P, qscale=qs)[1],
         check_soup=word_acc(soup, X2, P2)[1], check_soup_scaled=word_acc(soup, X2, P2, qscale=qs)[1],
         check_r3=word_acc(load("runs/final3_d128.pt"), X2, P2)[1])
print({k: v for k, v in r.items() if k not in ("log", "scales")})
json.dump(r, open("runs/surgery_heads.json", "w"), indent=1)
