"""Bake the per-head attention scales into the query weights of the all-six weight average, check it equals the scaled forward
pass, evaluate on the final 20,000 words and the test file (teacher-forced and free-running), save as runs/final_surgery_d128.pt."""
import json, sys, numpy as np, torch
sys.path.insert(0, ".."); from permdata import trajectories
from surgery_common import *
soup = torch.load("runs/soup6_d128.pt")["model"]; qs = torch.tensor(json.load(open("runs/surgery_heads.json"))["scales"])
sd = {k: v.clone() for k, v in soup.items()}; D = sd["tok.weight"].shape[1]; hd = D // 4
for l in range(5):
    for h in range(4):
        sd[f"blocks.{l}.qkv.weight"][h * hd:(h + 1) * hd] *= qs[l, h]          # query rows of head h
S = word_sets()
X, P, W = S["tune"]; assert abs(word_acc(sd, X, P)[1] - word_acc(soup, X, P, qscale=qs)[1]) < 1e-9
res = {}
for nm in ("final", "testfile"):
    X, P, W = S[nm]; sa, wa, ok = word_acc(sd, X, P); res[nm] = dict(slots=sa, words=wa, wrong_words=int((~ok.all(1)).sum()))
    if nm == "final":
        tr = trajectories(W, 25); hm, H = tr["hopmask"], tr["hops"]; pos = np.where(hm.any(2), np.argmax(hm, 2), -1)
        res["one_hop_error_pct_by_position"] = {f"{lo}-{hi}": round(float((~ok)[(H == 1) & (pos >= lo) & (pos <= hi)].mean() * 100), 3)
                                                 for lo, hi in ((0, 4), (5, 9), (10, 14), (15, 19), (20, 24))}
        res["error_pct_by_hops"] = {str(L): round(float((~ok)[H == L].mean() * 100), 3) for L in range(1, 6)}
# free-running with force_valid on the test file
X, P, W = S["testfile"]; B = len(W); x = torch.cat([torch.from_numpy(W), torch.full((B, 1), START)], 1); used = torch.zeros(B, N, dtype=torch.bool); out = []
for k in range(N):
    xx = torch.cat([x, torch.zeros(B, T - x.shape[1], dtype=torch.long)], 1)      # pad; the mask keeps later positions unseen
    lg = forward(sd, xx)[:, k, NT:NT + N].masked_fill(used, float("-inf")); nxt = lg.argmax(-1); used[torch.arange(B), nxt] = True; out.append(nxt)
    x = torch.cat([x, (nxt + NT)[:, None]], 1)
res["testfile_free_running_words"] = float((torch.stack(out, 1).numpy() == P).all(1).mean())
print(json.dumps(res, indent=1))
ck = torch.load("runs/final3_d128.pt")
torch.save(dict(model=sd, config=ck["config"], step=ck["step"], words=ck["words"], curve=ck.get("curve", []),
                edits=dict(weight_average_of=["final2", "r2 last", "final3", "r3 last", "final3b", "r3b last"], query_scales=qs.tolist())),
           "runs/final_surgery_d128.pt")
json.dump(res, open("runs/final_surgery_d128_final_eval.json", "w"), indent=1)
