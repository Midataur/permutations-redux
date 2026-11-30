"""Follow-up for the 'other' wrong answers of small2-d128, and the effect of where the hop letters sit."""
import sys, json, numpy as np, torch
sys.argv = [sys.argv[0], "errp", "--minutes", "0", "--d", "128", "--layers", "5", "--heads", "4", "--threads", "2"]
exec(open("train.py").read().split("log = dict(")[0])
sys.path.insert(0, ".."); from permdata import trajectories, pointer_path
ck = torch.load("runs/final2_d128.pt"); model.load_state_dict(ck["model"]); model.eval()
NWd = 20000
W = np.random.default_rng(777).integers(0, NT, (NWd, NL)); X, Y = batch_tokens(W); P = perms_of(W)
with torch.no_grad():
    pr = torch.cat([model(X[i:i + 1000]).argmax(-1) for i in range(0, NWd, 1000)]).numpy() - NT
ok = pr == P; tr = trajectories(W, 25); hm, H = tr["hopmask"], tr["hops"]
a, b = W // N, W % N; real = a != b


def chase(w, k, order):
    x = k
    for t in order:
        p_, q_ = w[t] // N, w[t] % N
        if p_ != q_ and x in (p_, q_):
            x = q_ if x == p_ else p_
    return x


kinds = {}
ex = []
for i, k in zip(*np.nonzero(~ok)):
    w = W[i]; p_ = pr[i, k]; path = pointer_path(w, k); ans = P[i, k]
    if p_ == k or p_ in path[:-1]:
        kd = "start or earlier point on the chain"
    else:
        kd = None
        # the same letters in another reading order
        if chase(w, k, range(NL)) == p_:
            kd = "word read left to right (wrong direction)"
        else:
            for t in range(NL):                       # one letter moved to another place in the order
                for u in range(NL):
                    if t == u:
                        continue
                    order = [x for x in range(NL - 1, -1, -1) if x != t]; order.insert(order.index(u) if u in order else 0, t)
                    if chase(w, k, order) == p_:
                        kd = "one letter taken out of order"; break
                if kd:
                    break
        if kd is None:
            pts = set(path)
            if any(real[i, t] and {a[i, t], b[i, t]} & pts and p_ in (a[i, t], b[i, t]) for t in range(NL)):
                kd = "a point sharing a letter with the chain"
            else:
                kd = "unrelated to the chain"
    kinds[kd] = kinds.get(kd, 0) + 1
    if len(ex) < 12:
        ex.append(dict(slot=int(k), path=path, predicted=int(p_), kind=kd,
                       letters=[(int(t), int(a[i, t]), int(b[i, t])) for t in range(NL) if real[i, t] and ({a[i, t], b[i, t]} & set(path) or p_ in (a[i, t], b[i, t]))]))
print(json.dumps(kinds, indent=1))
for e in ex[:8]:
    print(e)
# error rate by position of the leftmost (last) hop letter, all moved slots, and by hops
res = {"kinds": kinds, "by_last_hop_position": {}}
last = np.where(hm.any(2), np.argmax(hm, 2), -1)          # leftmost hop letter
first = np.where(hm.any(2), 24 - np.argmax(hm[:, :, ::-1], 2), -1)
for lo, hi in ((0, 4), (5, 9), (10, 14), (15, 19), (20, 24)):
    m = (last >= lo) & (last <= hi) & (H >= 1)
    res["by_last_hop_position"][f"{lo}-{hi}"] = dict(n=int(m.sum()), error_pct=float((~ok)[m].mean() * 100))
print("all moved slots, error % by position of the leftmost hop letter:", {k_: round(v["error_pct"], 3) for k_, v in res["by_last_hop_position"].items()})
for L in (1, 2, 3):
    d = {}
    for lo, hi in ((0, 4), (5, 9), (10, 14), (15, 19), (20, 24)):
        m = (last >= lo) & (last <= hi) & (H == L)
        if m.sum() > 500:
            d[f"{lo}-{hi}"] = round(float((~ok)[m].mean() * 100), 3)
    res[f"hops{L}_by_last_hop_position"] = d; print(f"hops {L}: error % by leftmost hop letter position", d)
# the same for torn-bigger-13 has no errors; check the training distribution: is a leftmost hop at 0-9 rarer there?
rng = np.random.default_rng(3); Wt = train_words(rng, 20000); trt = trajectories(Wt, 25, check=False); lt = np.where(trt["hopmask"].any(2), np.argmax(trt["hopmask"], 2), -1)
for L in (1, 2):
    m = trt["hops"] == L
    res[f"train_share_hops{L}_leftmost_in_0_9"] = float(((lt <= 9) & (lt >= 0))[m].mean())
    mt = H == L
    res[f"test_share_hops{L}_leftmost_in_0_9"] = float(((last <= 9) & (last >= 0))[mt].mean())
print({k_: round(v, 3) for k_, v in res.items() if k_.startswith(("train_share", "test_share"))})
json.dump(res, open("runs/error_patterns2.json", "w"), indent=1)
