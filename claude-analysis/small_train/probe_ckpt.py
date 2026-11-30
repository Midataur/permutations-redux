"""Accuracy of a checkpoint on words with exactly k real letters (the rest identity tokens), training support of 10 points."""
import sys, numpy as np, torch
sys.argv = [sys.argv[0], "probe", "--minutes", "0"] + sys.argv[1:]
ck_path = sys.argv[-1]; sys.argv = sys.argv[:-1]
src = open("train.py").read().split("log = dict(")[0]
exec(src)
ck = torch.load(ck_path); model.load_state_dict(ck["model"]); model.eval()
r = np.random.default_rng(5)
for k in (1, 2, 3, 5, 10, 25):
    W = train_words(r, 1000); S = W // N; keep = np.argsort(r.random((1000, NL)), 1) < k
    W = np.where(keep, W, N * S + S); X, Y = batch_tokens(W)
    with torch.no_grad():
        pr = model(X).argmax(-1)
    moved = (Y - NT) != torch.arange(N)
    print(f"k={k}: slots {float((pr == Y).float().mean()):.3f}, moved slots {float((pr == Y)[moved].float().mean()):.3f}")
