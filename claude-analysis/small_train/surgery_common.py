"""Shared tools for direct weight edits of the small models (section on weight surgery, 1 December 2026).
Loads a small_train checkpoint into a plain dict of tensors and runs the forward pass by hand, so that edits (query scales,
position-embedding changes, weight averages) are explicit.  Word sets:
  tuning words   - 5,000 fresh S_25 words, seed 2024 (used to choose edits)
  final words    - 20,000 fresh S_25 words, seed 777 (the final evaluation used for every model; never used to choose)
  test file      - the real 2,000-word torn_bigger test file (never used to choose)
"""
import numpy as np, torch
torch.set_num_threads(2)
N, NL = 25, 25; NT = N * N; START = NT + N + 1; V = START + 1; T = NL + N


def perms_of(W):
    B = len(W); perm = np.tile(np.arange(N), (B, 1)); r = np.arange(B)
    for t in range(W.shape[1]):
        a, b = W[:, t] // N, W[:, t] % N
        pa, pb = perm[r, a].copy(), perm[r, b].copy(); perm[r, a] = pb; perm[r, b] = pa
    return perm


def tokens(W):
    P = perms_of(W)
    return torch.from_numpy(np.concatenate([W, np.full((len(W), 1), START), P[:, :-1] + NT], 1)), P


def load(path):
    ck = torch.load(path)
    return {k: v.clone().float() for k, v in ck["model"].items()}


MASK = torch.zeros(T, T); MASK[:NL, :NL] = 1; MASK[NL:, :NL] = 1; MASK[NL:, NL:] = torch.tril(torch.ones(N, N))


def ln(x, w, b):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b)


@torch.no_grad()
def forward(sd, X, heads=4, qscale=None, attn=False):
    """qscale: optional (L, heads) tensor multiplying each head's attention logits (equivalent to scaling its query weights)."""
    L = sum(1 for k in sd if k.endswith(".qkv.weight")); D = sd["tok.weight"].shape[1]; hd = D // heads
    h = sd["tok.weight"][X] + sd["pos.weight"][:X.shape[1]]
    ats = []
    for i in range(L):
        p = f"blocks.{i}."
        a = ln(h, sd[p + "ln1.weight"], sd[p + "ln1.bias"])
        q, k, v = (a @ sd[p + "qkv.weight"].T).split(D, -1)
        B = X.shape[0]
        q, k, v = (z.view(B, T, heads, hd).transpose(1, 2) for z in (q, k, v))
        s = (q @ k.transpose(-2, -1)) * D ** -0.5
        if qscale is not None:
            s = s * qscale[i].view(1, heads, 1, 1)
        w = s.masked_fill(MASK == 0, float("-inf")).softmax(-1)
        if attn:
            ats.append(w[:, :, NL:, :])
        h = h + ((w @ v).transpose(1, 2).reshape(B, T, D) @ sd[p + "proj.weight"].T + sd[p + "proj.bias"])
        f = ln(h, sd[p + "ln2.weight"], sd[p + "ln2.bias"])
        h = h + (torch.relu(f @ sd[p + "ff.0.weight"].T + sd[p + "ff.0.bias"]) @ sd[p + "ff.2.weight"].T + sd[p + "ff.2.bias"])
    logits = ln(h, sd["lnf.weight"], sd["lnf.bias"])[:, NL:] @ sd["head.weight"].T
    return (logits, ats) if attn else logits


@torch.no_grad()
def word_acc(sd, X, P, bs=1000, **kw):
    pr = torch.cat([forward(sd, X[i:i + bs], **kw).argmax(-1) for i in range(0, len(X), bs)]).numpy() - NT
    ok = pr == P
    return float(ok.mean()), float(ok.all(1).mean()), ok


def word_sets():
    Wt = np.random.default_rng(2024).integers(0, NT, (5000, NL)); Wf = np.random.default_rng(777).integers(0, NT, (20000, NL))
    Wx = np.loadtxt("/home/claude/data_peek/test_data.csv", delimiter=",", dtype=np.int64)
    return dict(tune=tokens(Wt) + (Wt,), final=tokens(Wf) + (Wf,), testfile=tokens(Wx) + (Wx,))
