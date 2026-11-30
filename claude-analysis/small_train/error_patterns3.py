import sys, json, numpy as np, torch
sys.argv = [sys.argv[0], "errp", "--minutes", "0", "--d", "128", "--layers", "5", "--heads", "4", "--threads", "2"]
exec(open("train.py").read().split("log = dict(")[0])
sys.path.insert(0, ".."); from permdata import pointer_path
ck = torch.load("runs/final2_d128.pt"); model.load_state_dict(ck["model"]); model.eval()
W = np.random.default_rng(777).integers(0, NT, (20000, NL)); X, Y = batch_tokens(W); P = perms_of(W)
with torch.no_grad():
    lg = torch.cat([model(X[i:i + 1000]) for i in range(0, 20000, 1000)])
pr = lg.argmax(-1).numpy() - NT; ok = pr == P
a, b = W // N, W % N; real = a != b
unrel_unused, unrel, unused_frac, letter_count, letter_count_base = 0, 0, [], [], []
for i, k in zip(*np.nonzero(~ok)):
    path = pointer_path(W[i], k); p_ = pr[i, k]
    if p_ == k or p_ in path:
        continue
    pts = set(path)
    if any(real[i, t] and {a[i, t], b[i, t]} & pts and p_ in (a[i, t], b[i, t]) for t in range(NL)):
        continue
    unrel += 1; unrel_unused += p_ not in set(P[i, :k]); unused_frac.append((N - k) / N)
    letter_count.append(int((real[i] & ((a[i] == p_) | (b[i] == p_))).sum()))
    rem = [v for v in range(N) if v not in set(P[i, :k]) and v != P[i, k]]
    letter_count_base.append(np.mean([(real[i] & ((a[i] == v) | (b[i] == v))).sum() for v in rem]) if rem else 0)
print(f"'unrelated' wrong answers: {unrel}; not yet used: {unrel_unused} ({unrel_unused/unrel:.3f}); a random value is unused with probability {np.mean(unused_frac):.3f}")
print(f"letters touching the predicted value: mean {np.mean(letter_count):.2f}, against {np.mean(letter_count_base):.2f} for the other unused values")
