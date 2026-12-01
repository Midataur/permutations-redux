"""Weight averaging ("model soup") of checkpoints from the same lineage: small2 (best and last), the r3 fine-tune (best and last),
the r3b fine-tune (best and last).  Chosen on the tuning words only."""
import itertools, json, torch
from surgery_common import *
S = word_sets(); X, P, W = S["tune"]
CK = {"s2best": "runs/final2_d128.pt", "s2last": "runs/r2_d128.pt", "r3best": "runs/final3_d128.pt", "r3last": "runs/r3_d128.pt",
      "r3bbest": "runs/final3b_d128.pt", "r3blast": "runs/r3b_d128.pt"}
SD = {k: load(v) for k, v in CK.items()}
res = {}
for k in SD:
    res[k] = word_acc(SD[k], X, P)[1]; print(k, round(res[k], 4), flush=True)
for r in (2, 3, 4, 6):
    for combo in itertools.combinations(SD, r):
        avg = {n: sum(SD[c][n] for c in combo) / r for n in SD[combo[0]]}
        res["+".join(combo)] = word_acc(avg, X, P)[1]
    best = max((k for k in res if k.count("+") == r - 1), key=res.get); print(r, "best", best, round(res[best], 4), flush=True)
json.dump(res, open("runs/surgery_soup.json", "w"), indent=1)
top = sorted(res.items(), key=lambda kv: -kv[1])[:8]; print(top)
