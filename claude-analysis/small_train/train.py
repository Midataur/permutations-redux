"""
Train a small copy of torn-bigger-13 on CPU (section 3.29).

Architecture: scaling-generator/transformer.py exactly (pre-LayerNorm blocks, ReLU MLP of width 4*d, final LayerNorm, lm_head
without bias, learned position embeddings, attention logits scaled by d**-0.5 as in the repo, no dropout), with the masked
problem's mask (letters attend to each other; START and outputs attend to all letters and causally to earlier outputs).
Data: the torn-bigger-13 training distribution, generated fresh: a random 10 of the 25 points, then 25 letters uniform over
the 100 tokens on those points (identity tokens included); checked against the real training file (10.0% identity tokens,
9.95 points touched on average).  Every word is new, so this equals the 8M-word file for runs that see fewer than 8M words.
Loss: cross-entropy over the whole vocabulary at the 25 output positions, teacher forcing, as in training.py.
Evaluation: teacher-forced slot and word accuracy on 2,000 fresh S_25 words (25 letters uniform over the 625 tokens).

Usage: python train.py NAME --d 128 --layers 5 --heads 4 --lr 1e-3 --batch 256 --wd 0.05 --warmup 500 --minutes 60
       [--schedule const|cosine] [--threads 1] [--eval_every 500] [--max_words N] [--curriculum STEPS]
Writes small_train/runs/NAME.json (config, curve) and NAME.pt (weights).
"""
import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=5)
ap.add_argument("--heads", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--warmup", type=int, default=500); ap.add_argument("--minutes", type=float, default=60)
ap.add_argument("--schedule", default="const"); ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--max_words", type=float, default=float("inf"))
ap.add_argument("--curriculum", type=int, default=0)
ap.add_argument("--easy_only", type=int, default=0)
ap.add_argument("--grow", type=int, default=0)
ap.add_argument("--paced", type=float, default=0)
ap.add_argument("--mix", type=float, default=0)
ap.add_argument("--mix_until", type=int, default=10**12)   # stop mixing curriculum words at this step
ap.add_argument("--lr_steps", default="")   # e.g. "70000:3e-4,90000:1e-4": learning rate from that step on   # after the curriculum: this share of each batch stays curriculum words with k ~ U{1..25}   # paced curriculum: raise kmax by one when moved slots of k = kmax words are >= PACED right (checked every eval)   # growing curriculum: k ~ U{1..kmax}, kmax rising from 1 to 25 over GROW steps, then the original words   # diagnostic: train only on words with k ~ U{1..K} real letters
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--resume", default=None)
args = ap.parse_args()
torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
N, M_PTS, NL = 25, 10, 25                       # points, training support, letters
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


def easy_words(rng, B, kmax=None):
    """Curriculum words: the same 10-point support, but only k ~ U{1..25} letters are real transpositions; the others are
    identity tokens (a,a) with a in the support (identity tokens already make up 10% of the real training letters)."""
    W = train_words(rng, B); S = W // N
    k = rng.integers(1, (kmax or args.easy_only or NL) + 1, B); keep = np.argsort(rng.random((B, NL)), 1) < k[:, None]
    ident = N * S + S                                   # (a,a) for a point a of the word's support
    return np.where(keep, W, ident)


def batch_tokens(W):
    P = perms_of(W)
    x = np.concatenate([W, np.full((len(W), 1), START), P[:, :-1] + NT], 1)
    return torch.from_numpy(x), torch.from_numpy(P + NT)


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
        att = (q @ k.transpose(-2, -1)) * D ** -0.5                   # the repo scales by n_embed**-0.5
        att = att.masked_fill(mask == 0, float("-inf")).softmax(-1)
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
            h = b(h, s.mask[:x.shape[1], :x.shape[1]])
        return s.head(s.lnf(h))[:, NL:]


model = Model(args.d, args.layers, args.heads)
nparam = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
rng = np.random.default_rng(args.seed); erng = np.random.default_rng(12345)
EW = erng.integers(0, NT, (2000, NL)); EX, EY = batch_tokens(EW)
VX, VY = batch_tokens(train_words(erng, 2000))   # validation on the training distribution, like the repo's val accuracy


@torch.no_grad()
def evaluate(X=None, Y=None):
    X, Y = (EX, EY) if X is None else (X, Y)
    model.eval(); pr = torch.cat([model(X[i:i + 500]).argmax(-1) for i in range(0, 2000, 500)]); model.train()
    ok = pr == Y
    return float(ok.float().mean()), float(ok.all(1).float().mean())


@torch.no_grad()
def moved_acc_at(k, n=500):
    """moved-slot accuracy on words with exactly k real letters"""
    W = train_words(erng, n); S = W // N; keep = np.argsort(erng.random((n, NL)), 1) < k
    X, Y = batch_tokens(np.where(keep, W, N * S + S)); model.eval(); pr = model(X).argmax(-1); model.train()
    mv = (Y - NT) != torch.arange(N)
    return float((pr == Y)[mv].float().mean())


kmax = 1
log = dict(config=vars(args), params=nparam, curve=[])
step, words, t0 = 0, 0, time.time()
if args.resume:
    ck = torch.load(args.resume); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    step, words = ck["step"], ck["words"]; log["curve"] = ck["curve"]
print(f"{args.name}: {nparam/1e6:.2f}M parameters", flush=True)
budget = args.minutes * 60
while time.time() - t0 < budget and words < args.max_words:
    frac = min(1.0, (time.time() - t0) / budget)
    lr = args.lr * min(1.0, (step + 1) / args.warmup)
    for item in filter(None, args.lr_steps.split(",")):
        s_, v_ = item.split(":")
        if step >= int(s_):
            lr = float(v_)
    if args.schedule == "cosine":
        lr *= 0.5 * (1 + math.cos(math.pi * frac))
    for g in opt.param_groups:
        g["lr"] = lr
    W = train_words(rng, args.batch)
    if args.easy_only:
        W = easy_words(rng, args.batch)
    elif args.paced and kmax < NL:
        W = easy_words(rng, args.batch, kmax=kmax)
    elif args.mix and (args.paced or step >= args.grow) and step < args.mix_until:
        W = train_words(rng, args.batch); e = rng.random(args.batch) < args.mix
        W[e] = easy_words(rng, int(e.sum()), kmax=NL)
    elif args.grow and step < args.grow:
        W = easy_words(rng, args.batch, kmax=1 + int((NL - 1) * step / args.grow))
    elif args.curriculum and step < args.curriculum:      # share of easy words falls linearly from 1 to 0 over the curriculum
        easy = rng.random(args.batch) < 1 - step / args.curriculum
        W[easy] = easy_words(rng, int(easy.sum()))
    x, y = batch_tokens(W)
    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    step += 1; words += args.batch
    if step % args.eval_every == 0:
        sa, wa = evaluate(); va, _ = evaluate(VX, VY)
        if args.paced and kmax < NL:
            ma = moved_acc_at(kmax)
            while ma >= args.paced and kmax < NL:
                kmax += 1; ma = moved_acc_at(kmax) if kmax < NL else 1.0
            print(f"  kmax {kmax} (moved-slot accuracy at kmax {ma:.3f})", flush=True)
        log["curve"].append(dict(step=step, words=words, minutes=(time.time() - t0) / 60, loss=float(loss.detach()), lr=lr, slot_acc=sa, word_acc=wa, val_slot_acc=va, kmax=kmax))
        print(f"step {step} words {words/1e6:.2f}M {(time.time()-t0)/60:.1f}min loss {float(loss):.4f} val(train dist) {va:.4f} test slot {sa:.4f} word {wa:.4f}", flush=True)
        json.dump(log, open(f"{HERE}/runs/{args.name}.json", "w"), indent=1)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, words=words, curve=log["curve"], config=vars(args)),
                   f"{HERE}/runs/{args.name}.pt")
sa, wa = evaluate()
log["final"] = dict(step=step, words=words, minutes=(time.time() - t0) / 60, slot_acc=sa, word_acc=wa)
print("final", log["final"], flush=True)
json.dump(log, open(f"{HERE}/runs/{args.name}.json", "w"), indent=1)
torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, words=words, curve=log["curve"], config=vars(args)),
           f"{HERE}/runs/{args.name}.pt")
