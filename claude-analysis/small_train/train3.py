"""
Third attempt (1 December 2026): fine-tune the second attempt's best model (runs/final2_d128.pt) on a mix of original words and
words that target its weakness (short chains whose letters sit in the left half of the word).
Targeted words: the same 10-point support; k ~ U{1..15} real letters, the rest identity tokens (a,a) on the support, with the
real letters placed by position weights that fall linearly from 3 (position 0) to 1 (position 24), so that they sit more
often on the left.  Batch: --target share targeted words, the rest original words.  Fresh AdamW state, learning rate from
--lr with the plateau decay of train2.py (no curriculum phase, no batch change: batch 256 throughout).
Usage: python train3.py NAME --init runs/final2_d128.pt [--target 0.5] [--lr 3e-4] [--minutes 240]

Original description of train2.py follows.
Second attempt (30 November 2026): the recipe of train.py with an automatic schedule.

Model: scaling-generator/transformer.py's architecture (as in train.py), width 128, 5 blocks, 4 heads.
Data: the torn-bigger-13 training distribution (a random 10 of the 25 points, 25 letters uniform over the 100 tokens on
them), fresh at every step, with a curriculum of "easy" words (k real letters, the rest identity tokens on the same points):
  * steps 0 .. GROW: easy words only, k ~ U{1..kmax}, kmax rising linearly from 1 to 25;
  * GROW .. MIX_END: a share of easy words (k ~ U{1..25}) falling linearly from MIX0 to 0; the rest original words;
  * then original words only.
Batch: 64, raised to BIG once accuracy on the training distribution reaches 0.9.
Learning rate: 1e-3 after 500 warm-up steps; divided by 10**0.5 when the training-distribution accuracy (4,000 words) has
not improved by MIN_DELTA for PATIENCE evaluations, but not before step MIX_END; stop after the step below 3e-5 has run out
of patience too, or at the time limit.
Evaluation every 64,000 training words: slot accuracy on 4,000 training-distribution words, and word accuracy on 2,000 fresh
S_25 selection words (seed 12345, independent of the final test sets); the checkpoint with the best selection accuracy is
kept as NAME_best.pt.
Usage: python train2.py NAME [--minutes 330] [--threads 2]
"""
import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=5)
ap.add_argument("--heads", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--warmup", type=int, default=500)
ap.add_argument("--minutes", type=float, default=330); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--grow", type=int, default=20000); ap.add_argument("--mix0", type=float, default=0.5)
ap.add_argument("--mix_end", type=int, default=50000); ap.add_argument("--big", type=int, default=256)
ap.add_argument("--patience", type=int, default=8); ap.add_argument("--min_delta", type=float, default=0.0005)
ap.add_argument("--lr_min", type=float, default=3e-5); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", default=None); ap.add_argument("--init", default=None); ap.add_argument("--target", type=float, default=0.5); ap.add_argument("--skew", type=float, default=3.0); ap.add_argument("--plateau_on", default="val")   # val: training-distribution slots; sel: selection words
args = ap.parse_args()
torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
N, M_PTS, NL = 25, 10, 25
NT = N * N; START = NT + N + 1; V = START + 1; T = NL + N
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f"{HERE}/runs", exist_ok=True)


def perms_of(W):
    B = len(W); perm = np.tile(np.arange(N), (B, 1)); r = np.arange(B)
    for t in range(W.shape[1]):
        a, b = W[:, t] // N, W[:, t] % N
        pa, pb = perm[r, a].copy(), perm[r, b].copy(); perm[r, a] = pb; perm[r, b] = pa
    return perm


def train_words(rng, B):
    S = np.argsort(rng.random((B, N)), 1)[:, :M_PTS]; idx = rng.integers(0, M_PTS, (B, NL, 2)); r = np.arange(B)[:, None]
    return N * S[r, idx[..., 0]] + S[r, idx[..., 1]]


def easy_words(rng, B, kmax):
    W = train_words(rng, B); S = W // N
    k = rng.integers(1, kmax + 1, B); keep = np.argsort(rng.random((B, NL)), 1) < k[:, None]
    return np.where(keep, W, N * S + S)


POSW = np.linspace(args.skew, 1, NL); POSW /= POSW.sum()


def targeted_words(rng, B):
    W = train_words(rng, B); S = W // N
    k = rng.integers(1, 16, B)
    keys = rng.random((B, NL)) ** (1 / (POSW * NL))          # weighted sampling without replacement (Efraimidis-Spirakis)
    keep = np.argsort(-keys, 1).argsort(1) < k[:, None]
    return np.where(keep, W, N * S + S)


def batch_tokens(W):
    P = perms_of(W)
    return torch.from_numpy(np.concatenate([W, np.full((len(W), 1), START), P[:, :-1] + NT], 1)), torch.from_numpy(P + NT)


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d, bias=False); s.proj = nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))

    def forward(s, x, mask):
        B, T_, D = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(D, 2)
        q, k, v = (z.view(B, T_, s.h, D // s.h).transpose(1, 2) for z in (q, k, v))
        att = ((q @ k.transpose(-2, -1)) * D ** -0.5).masked_fill(mask == 0, float("-inf")).softmax(-1)
        x = x + s.proj((att @ v).transpose(1, 2).reshape(B, T_, D))
        return x + s.ff(s.ln2(x))


class Model(nn.Module):
    def __init__(s, d, L, h):
        super().__init__()
        s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)]); s.lnf = nn.LayerNorm(d); s.head = nn.Linear(d, V, bias=False)
        m = torch.zeros(T, T); m[:NL, :NL] = 1; m[NL:, :NL] = 1; m[NL:, NL:] = torch.tril(torch.ones(N, N))
        s.register_buffer("mask", m)

    def forward(s, x):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1]))
        for b in s.blocks:
            h = b(h, s.mask)
        return s.head(s.lnf(h))[:, NL:]


model = Model(args.d, args.layers, args.heads)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
rng = np.random.default_rng(args.seed); erng = np.random.default_rng(12345)
EX, EY = batch_tokens(erng.integers(0, NT, (2000, NL)))          # selection set: fresh S_25 words (same words as train.py)
VX, VY = batch_tokens(train_words(erng, 4000))                     # training distribution


@torch.no_grad()
def acc(X, Y):
    model.eval(); pr = torch.cat([model(X[i:i + 500]).argmax(-1) for i in range(0, len(X), 500)]); model.train()
    ok = pr == Y; return float(ok.float().mean()), float(ok.all(1).float().mean())


S = dict(step=0, words=0, lr=args.lr, batch=args.big, best_val=0.0, since_best=0, best_sel=-1.0, done=False, curve=[])
if args.init:
    model.load_state_dict(torch.load(args.init)["model"])
if args.resume:
    ck = torch.load(args.resume); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); S = ck["state"]


def save(path):
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), state=S, config=vars(args), step=S["step"],
                    words=S["words"], curve=S["curve"]), path)


print(f"{args.name}: {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters", flush=True)
t0 = time.time(); next_eval = (S["words"] // 64000 + 1) * 64000
while time.time() - t0 < args.minutes * 60 and not S["done"]:
    st = S["step"]
    lr = S["lr"] * min(1.0, (st + 1) / (args.warmup if not args.init else 50))
    for g in opt.param_groups:
        g["lr"] = lr
    B = S["batch"]
    W = train_words(rng, B); e = rng.random(B) < args.target
    if e.any():
        W[e] = targeted_words(rng, int(e.sum()))
    x, y = batch_tokens(W)
    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    S["step"] += 1; S["words"] += B
    if S["words"] >= next_eval:
        next_eval += 64000
        va, _ = acc(VX, VY); sa, wa = acc(EX, EY)
        note = ""
        metric, delta = (va, args.min_delta) if args.plateau_on == "val" else (wa, 0.002)
        if metric > S["best_val"] + delta:
            S["best_val"], S["since_best"] = metric, 0
        else:
            S["since_best"] += 1
        if S["since_best"] >= args.patience:
            if S["lr"] <= args.lr_min * 1.01:
                S["done"] = True; note += " stop (no improvement at the lowest learning rate)"
            else:
                S["lr"] /= 10 ** 0.5; S["since_best"] = 0; note += f" lr->{S['lr']:.1e}"
        if wa > S["best_sel"]:
            S["best_sel"] = wa; save(f"{HERE}/runs/{args.name}_best.pt"); note += " (best)"
        S["curve"].append(dict(step=S["step"], words=S["words"], minutes=(time.time() - t0) / 60, loss=float(loss.detach()),
                               lr=S["lr"], batch=B, val_slot_acc=va, slot_acc=sa, word_acc=wa))
        print(f"step {S['step']} words {S['words']/1e6:.2f}M loss {float(loss):.4f} lr {S['lr']:.1e} batch {B} "
              f"val(train dist) {va:.4f} test slot {sa:.4f} word {wa:.4f}{note}", flush=True)
        json.dump(dict(config=vars(args), state={k: v for k, v in S.items() if k != "curve"}, curve=S["curve"]),
                  open(f"{HERE}/runs/{args.name}.json", "w"), indent=1)
        save(f"{HERE}/runs/{args.name}.pt")
save(f"{HERE}/runs/{args.name}.pt"); print("finished", {k: v for k, v in S.items() if k != "curve"}, flush=True)
