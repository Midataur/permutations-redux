"""What kind of slots and words does small2-d128 get wrong?  20,000 fresh S_25 words (the final-evaluation words, seed 777),
teacher-forced.  For every slot: its chain (hops, points, reversals), letters that touch its point or its answer without being
on the chain, where its hop letters sit; for every wrong slot, what the wrong answer is.
Usage: python error_patterns.py -> runs/error_patterns.json"""
import sys, json, numpy as np, torch
sys.argv = [sys.argv[0], "errp", "--minutes", "0", "--d", "128", "--layers", "5", "--heads", "4", "--threads", "2"]
exec(open("train.py").read().split("log = dict(")[0])
sys.path.insert(0, ".."); from permdata import trajectories, pointer_path
import os; ck = torch.load(os.environ.get("CKPT", "runs/final2_d128.pt")); model.load_state_dict(ck["model"]); model.eval()
NWd = 20000
W = np.random.default_rng(777).integers(0, NT, (NWd, NL)); X, Y = batch_tokens(W); P = perms_of(W)
with torch.no_grad():
    lg = torch.cat([model(X[i:i + 1000]) for i in range(0, NWd, 1000)])
pr = lg.argmax(-1).numpy() - NT; ok = pr == P
prob = torch.softmax(lg, -1).numpy()
tr = trajectories(W, 25); H, S_, hm = tr["hops"], tr["distinct"], tr["hopmask"]
a, b = W // N, W % N; real = a != b


def omit_answers(w, k):
    """answers of slot k if one letter of the word were deleted, for each letter that changes the answer"""
    out = {}
    for t in range(NL):
        w2 = np.delete(w, t)
        x = k
        for u in range(len(w2) - 1, -1, -1):
            p_, q_ = w2[u] // N, w2[u] % N
            if p_ != q_ and x in (p_, q_):
                x = q_ if x == p_ else p_
        out[t] = x
    return out


rows = []
for i in range(NWd):
    for k in range(N):
        path = pointer_path(W[i], k)
        rev = sum(1 for j in range(2, len(path)) if path[j] == path[j - 2])        # back-and-forth hops
        touch_k = real[i] & ((a[i] == k) | (b[i] == k))
        hops_at = np.nonzero(hm[i, k])[0]
        offchain_k = int((touch_k & ~hm[i, k]).sum())                                # letters touching k that are not hops
        ans = P[i, k]; touch_ans = real[i] & ((a[i] == ans) | (b[i] == ans))
        rows.append(dict(i=i, k=k, ok=bool(ok[i, k]), L=int(H[i, k]), s=int(S_[i, k]), rev=rev, offchain_k=offchain_k,
                         touch_ans=int(touch_ans.sum()), first_hop_pos=int(hops_at.max()) if len(hops_at) else -1,
                         last_hop_pos=int(hops_at.min()) if len(hops_at) else -1, p_true=float(prob[i, k, NT + ans])))
ok_arr = np.array([r["ok"] for r in rows]); err = ~ok_arr
print("slots wrong", int(err.sum()), "words wrong", int((~ok.all(1)).sum()), "of", NWd)
res = {"slots_wrong": int(err.sum()), "words_wrong": int((~ok.all(1)).sum())}
# errors per wrong word
epw = (~ok).sum(1); res["wrong_slots_per_wrong_word"] = {int(c): int((epw == c).sum()) for c in range(1, epw.max() + 1)}
print("wrong slots per wrong word", res["wrong_slots_per_wrong_word"])


def rate(key, vals):
    out = {}
    for v in vals:
        sel = np.array([(r[key] == v) if not isinstance(v, tuple) else (v[0] <= r[key] <= v[1]) for r in rows])
        if sel.sum() >= 200:
            out[str(v)] = dict(n=int(sel.sum()), error_rate=float(err[sel].mean()))
    return out


res["by_hops"] = rate("L", [0, 1, 2, 3, 4, 5, (6, 30)])
res["by_points"] = rate("s", [1, 2, 3, 4, 5, (6, 30)])
res["by_reversals"] = rate("rev", [0, 1, (2, 30)])
res["by_offchain_letters_touching_slot"] = rate("offchain_k", [0, 1, 2, 3, (4, 30)])
res["by_slot"] = rate("k", list(range(N)))
for nm in ("by_hops", "by_reversals", "by_offchain_letters_touching_slot"):
    print(nm, {k_: (v["n"], round(v["error_rate"] * 100, 3)) for k_, v in res[nm].items()})
print("by_slot", {k_: round(v["error_rate"] * 100, 2) for k_, v in res["by_slot"].items()})
# within one-hop slots: off-chain letters touching k, and where the hop letter sits
one = np.array([r["L"] == 1 for r in rows])
for nm, key, vals in (("one_hop_by_offchain", "offchain_k", [0, 1, 2, (3, 30)]), ("one_hop_by_hop_position", "first_hop_pos", [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24)])):
    d = {}
    for v in vals:
        sel = one & np.array([(r[key] == v) if not isinstance(v, tuple) else (v[0] <= r[key] <= v[1]) for r in rows])
        if sel.sum() >= 200:
            d[str(v)] = dict(n=int(sel.sum()), error_rate=float(err[sel].mean()))
    res[nm] = d; print(nm, {k_: (v["n"], round(v["error_rate"] * 100, 3)) for k_, v in d.items()})
# kinds of wrong answers
kinds = dict(start_point=0, earlier_point_on_chain=0, one_letter_skipped=0, already_used_answer=0, other=0)
skipped_where = []
used_also = 0
for r in rows:
    if r["ok"]:
        continue
    i, k = r["i"], r["k"]; p_ = pr[i, k]; path = pointer_path(W[i], k)
    used = p_ in set(P[i, :k])
    used_also += used
    om = omit_answers(W[i], k)
    if p_ == k:
        kinds["start_point"] += 1
    elif p_ in path[:-1]:
        kinds["earlier_point_on_chain"] += 1
    elif p_ in om.values():
        kinds["one_letter_skipped"] += 1
        ts = [t for t, x in om.items() if x == p_]
        skipped_where.append(dict(on_chain=any(hm[i, k, t] for t in ts)))
    elif used:
        kinds["already_used_answer"] += 1
    else:
        kinds["other"] += 1
res["wrong_answer_kinds"] = kinds; res["wrong_answer_is_an_earlier_answer"] = int(used_also)
res["skipped_letter_on_chain"] = float(np.mean([s["on_chain"] for s in skipped_where])) if skipped_where else None
print("wrong answer kinds", kinds, "| repeats an earlier answer:", int(used_also), "| skipped letter is a hop:", res["skipped_letter_on_chain"])
# confidence of the true answer on wrong slots
pt = np.array([r["p_true"] for r in rows])[err]
res["p_true_on_wrong_slots_quartiles"] = np.percentile(pt, [25, 50, 75]).tolist()
print("probability of the true answer on wrong slots, quartiles", np.round(res["p_true_on_wrong_slots_quartiles"], 3))
json.dump(res, open(os.environ.get("OUT", "runs/error_patterns.json"), "w"), indent=1)
json.dump([dict(word=W[r["i"]].tolist(), slot=r["k"], true=int(P[r["i"], r["k"]]), predicted=int(pr[r["i"], r["k"]]),
                path=pointer_path(W[r["i"]], r["k"])) for r in rows if not r["ok"]][:300], open(os.environ.get("OUT", "runs/error_patterns.json").replace("patterns", "examples"), "w"))
