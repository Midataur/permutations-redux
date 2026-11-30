"""Slot accuracy of a checkpoint by hops of the slot's chain, on 5,000 fresh S_25 words (teacher-forced)."""
import sys, numpy as np, torch
ck_path = sys.argv[-1]; sys.argv = [sys.argv[0], "errh", "--minutes", "0"] + sys.argv[1:-1]
exec(open("train.py").read().split("log = dict(")[0])
sys.path.insert(0, ".."); from permdata import trajectories
ck = torch.load(ck_path); model.load_state_dict(ck["model"]); model.eval()
W = np.random.default_rng(4242).integers(0, NT, (5000, NL)); X, Y = batch_tokens(W)
with torch.no_grad():
    pr = torch.cat([model(X[i:i + 500]).argmax(-1) for i in range(0, 5000, 500)])
ok = (pr == Y).numpy(); tr = trajectories(W, 25); h = tr["hops"]; s = tr["distinct"]
print("words", ok.all(1).mean(), "slots", ok.mean())
for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 8), (9, 30)):
    m = (h >= lo) & (h <= hi); print(f"hops {lo}-{hi}: share {m.mean():.3f} acc {ok[m].mean():.4f} errors {int((~ok[m]).sum())}")
for k in (0, 5, 12, 20, 24):
    print(f"slot {k}: acc {ok[:, k].mean():.4f}")
