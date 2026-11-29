"""
Does an output position focus on its own slot's chain?  (Max's questions, 29 Nov 2026; section 3.28.)

At the output position of slot k (START for k = 0, then the position fed p_{k-1}) the model predicts p_k.
1. Which slot: (a) attention from the output position of slot k to the letters that touch point k, to the hop letters of
   k's chain, to its first hop letter (the rightmost letter touching k; the pointer reads the word right to left) and to
   its last hop letter, against what uniform attention would give; (b) per-slot linear probes, at every layer, for which
   letters touch k and which letters are hops of k's chain (pooled AUC).  (Decoding k itself is trivial from layer 0,
   because the position embedding is in the residual stream.)
2. Other slots: per-slot linear probes at the output position of slot k for the answer p_j of every slot j, grouped as
   own (j = k), fed (j = k-1, the token at this position), earlier (j < k-1, fed at earlier positions) and later
   (j > k, not yet in the input), split by the number of hops of j's chain.  Baselines: chance, the identity guess, and
   a linear readout from the whole word (one-hot letters).
3. Causal: at the output position of slot k, replace the position embedding of k by that of another slot k' (only for
   this query position), either at the input or added to the residual stream before block l (the position embedding is
   additive in the residual stream), and record whether the model then predicts p_{k'}, p_k or something else.

Probes: ridge regression (one-hot targets, argmax for classes), fitted on 60% of the words, penalty chosen on 20%,
scored on the last 20%.
Usage: python slot_focus.py MODEL [N_WORDS]   MODEL in general, elem, g_m10, g_plant10, g_plant10_b8 -> slot_focus/MODEL.json
"""
import sys, os, json, time
import numpy as np
import np_transformer
from np_transformer import NPTransformer, layer_norm, softmax
from permdata import apply_words, trajectories
from elem_tools import apply_words_elem, trajectories_elem

_orig = np_transformer.load_safetensors
np_transformer.load_safetensors = lambda p: ({k.replace("_orig_mod.", ""): v for k, v in _orig(p)[0].items()}, _orig(p)[1])
X = "analysis-20261126-121524/_unzipped/hpc-run-20261126-121524-extras"
SPECS = {"general": ("../scaling-generator/trained-models/torn-bigger-13/model.safetensors", 5),
         "g_m10": (f"{X}/g_m10/ckpt/step_00200000.safetensors", 5),
         "g_plant10": (f"{X}/g_plant10/ckpt/step_00200000.safetensors", 5),
         "g_plant10_b8": (f"{X}/g_plant10_b8/ckpt/step_00200000.safetensors", 8),
         "elem": ("../scaling-generator/trained-models/elem-partitioned-long-boosted-1/model.safetensors", 5)}
NAME = sys.argv[1]
NW = int(sys.argv[2]) if len(sys.argv) > 2 else (2000 if NAME == "elem" else 3000)
path, nb = SPECS[NAME]
ELEM = NAME == "elem"
rng = np.random.default_rng(29)
if ELEM:
    m = NPTransformer(path, 16, 120, n_blocks=nb, num_trans=16)
    W = np.loadtxt("/home/claude/elem_data/test_data.csv", delimiter=",", dtype=np.int64, max_rows=NW)
    P = apply_words_elem(W); tr = trajectories_elem(W, check=True, hopmask=True)
    touch = np.stack([(W > 0) & ((W - 1 == k) | (W == k)) for k in range(16)], 1)      # (B,G,T): letter touches point k
else:
    m = NPTransformer(path, 25, 25, n_blocks=nb)
    W = rng.integers(0, 625, size=(NW, 25)); P = apply_words(W, 25); tr = trajectories(W, 25)
    a, b = W // 25, W % 25
    touch = np.stack([(a != b) & ((a == k) | (b == k)) for k in range(25)], 1)
G, TI, L, D = m.max_group, m.input_len, nb, m.D
hop = tr["hopmask"]; nhops = tr["hops"]
TOK = np.concatenate([W, np.full((NW, 1), m.START), P[:, :-1] + m.num_trans], 1)
OUT = TI + np.arange(G)                         # output position of slot k
# first hop = rightmost hop letter, last hop = leftmost hop letter (pointer reads right to left)
Tidx = np.arange(TI)
first = np.where(hop.any(2), np.where(hop, Tidx, -1).max(2), -1)
last = np.where(hop.any(2), np.where(hop, Tidx, TI).min(2), -1)
P_ans = P
touch_ans = np.stack([touch[np.arange(NW), P[:, k]] for k in range(G)], 1)            # letters touching the answer p_k


def forward(tokens, swap=None, hidden=False, attn=False):
    """swap = (k_idx (B,), kp_idx (B,), layer l): at output position of slot k use slot k' 's position embedding,
    at the input (l = 0) or added to the residual stream before block l (l >= 1)."""
    B, T = tokens.shape
    x = m.E[tokens] + m.P[:T][None]
    rows = np.arange(B)
    if swap is not None:
        k, kp, lsw = swap
        delta = m.P[OUT[kp]] - m.P[OUT[k]]
    M = m.mask(T)
    hs, ats = [x[:, OUT].astype(np.float32)] if hidden else None, [] if attn else None
    for i, ly in enumerate(m.layers):
        if swap is not None and lsw == i:
            x[rows, OUT[k]] += delta
        a_ = layer_norm(x, ly["ln1w"], ly["ln1b"])
        q = (a_ @ ly["Wq"].T).reshape(B, T, m.n_head, m.hd).transpose(0, 2, 1, 3)
        kk = (a_ @ ly["Wk"].T).reshape(B, T, m.n_head, m.hd).transpose(0, 2, 1, 3)
        v = (a_ @ ly["Wv"].T).reshape(B, T, m.n_head, m.hd).transpose(0, 2, 1, 3)
        s = np.where(M[None, None] == 0, -np.inf, (q @ kk.transpose(0, 1, 3, 2)) * m.scale)
        w = softmax(s)
        if attn:
            ats.append(w[:, :, OUT, :].astype(np.float32))
        x = x + ((w @ v).transpose(0, 2, 1, 3).reshape(B, T, D) @ ly["Wo"].T + ly["bo"])
        f = layer_norm(x, ly["ln2w"], ly["ln2b"])
        x = x + (np.maximum(f @ ly["W1"].T + ly["b1"], 0) @ ly["W2"].T + ly["b2"])
        if hidden:
            hs.append(x[:, OUT].astype(np.float32))
    if swap is not None and lsw == len(m.layers):
        x[rows, OUT[k]] += delta
    logits = layer_norm(x, m.lnfw, m.lnfb)[:, OUT] @ m.Wlm.T
    return logits, (np.stack(hs, 0) if hidden else None), ats


t0 = time.time()
out = dict(model=NAME, n_words=NW, layers=L)
# ---------------------------------------------------------------- pass 1: hidden states and attention
H = np.zeros((L + 1, NW, G, D), np.float32)
SETS = dict(touch_slot=touch, hop_letters=hop, touch_answer=touch_ans,
            first_hop=(Tidx[None, None] == first[:, :, None]), last_hop=(Tidx[None, None] == last[:, :, None]))
mass = {s: np.zeros((L, m.n_head, G)) for s in SETS}; mass["earlier_outputs"] = np.zeros((L, m.n_head, G))
cnt = {s: np.zeros(G) for s in SETS}
uni = {s: np.zeros(G) for s in SETS}
pred = []
bs = 50 if ELEM else 100
for s0 in range(0, NW, bs):
    sl = slice(s0, s0 + bs)
    lg, h, ats = forward(TOK[sl], hidden=True, attn=True)
    H[:, sl] = h; pred.append(lg.argmax(-1) - m.num_trans)
    nattend = TI + np.arange(G) + 1                      # positions an output position can see
    for sname, S in SETS.items():
        Sb = S[sl].astype(np.float32)                     # (b,G,TI)
        has = Sb.sum(2) > 0                               # slots for which the set is non-empty
        for l in range(L):
            mass[sname][l] += np.einsum("bhgt,bgt->hg", ats[l][:, :, :, :TI], Sb)
        cnt[sname] += has.sum(0); uni[sname] += (Sb.sum(2) / nattend).sum(0)
    for l in range(L):
        mass["earlier_outputs"][l] += ats[l][:, :, :, TI:].sum(-1).sum(0)
pred = np.concatenate(pred)
out["slot_accuracy"] = float((pred == P).mean())
print(NAME, "slot accuracy", out["slot_accuracy"], f"{time.time()-t0:.0f}s", flush=True)
att = {}
for sname in SETS:
    # mean over words (all words, including those where the set is empty) and over slots with a non-empty set
    att[sname] = dict(mean_by_layer_head=(mass[sname].sum(2) / NW / G).tolist(),
                      uniform=float(uni[sname].sum() / NW / G), frac_slots_nonempty=float(cnt[sname].sum() / NW / G))
att["earlier_outputs"] = dict(mean_by_layer_head=(mass["earlier_outputs"].sum(2) / NW / G).tolist(),
                              uniform=float(np.mean(np.arange(G) / (TI + np.arange(G) + 1))))
out["attention"] = att
for sname in att:
    mm = np.array(att[sname]["mean_by_layer_head"])
    print(f"  attention to {sname:16s} uniform {att[sname]['uniform']:.3f}  mean over heads by layer {np.round(mm.mean(1), 3)}  best head {np.round(mm.max(1), 3)}", flush=True)

# ---------------------------------------------------------------- pass 2: probes
ntr, nva = int(0.6 * NW), int(0.8 * NW)
LAMS = [1e-3, 1e-2, 1e-1, 1, 10, 100]


def auc(score, y):
    y = y.astype(bool); pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = np.argsort(np.argsort(np.concatenate([pos, neg])))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


def ridge_fit_all(Xf, Ys):
    """Xf (N,F) features; Ys dict name -> (N,C) targets.  Returns dict name -> predictions on the test words with
    the penalty chosen on the validation words (by squared error)."""
    mu = Xf[:ntr].mean(0); sd = Xf[:ntr].std(0) + 1e-6
    Z = (Xf - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1), np.float32)], 1)
    A = Z[:ntr]; ev, V = np.linalg.eigh(A.T @ A)
    res = {}
    for nm, Y in Ys.items():
        AtY = A.T @ Y[:ntr]; VtAtY = V.T @ AtY
        best = None
        for lam in LAMS:
            Wt = V @ (VtAtY / (ev + lam * ntr)[:, None])
            err = ((Z[ntr:nva] @ Wt - Y[ntr:nva]) ** 2).sum()
            if best is None or err < best[0]:
                best = (err, Wt)
        res[nm] = Z[nva:] @ best[1]
    return res


te = slice(nva, NW)
probe = dict(touch_auc=np.zeros((L + 1, G)), hop_auc=np.zeros((L + 1, G)), ans=np.zeros((L + 1, G, G)))
CORR = np.zeros((L + 1, NW - nva, G, G), bool)      # correctness of the probe at output k for slot j, per test word
for l in range(L + 1):
    for k in range(G):
        Ys = dict(touch=touch[:, k].astype(np.float32), hop=hop[:, k].astype(np.float32),
                  ans=np.eye(G, dtype=np.float32)[P].reshape(NW, G * G))
        r = ridge_fit_all(H[l, :, k], Ys)
        probe["touch_auc"][l, k] = auc(r["touch"].ravel(), touch[te, k].ravel())
        probe["hop_auc"][l, k] = auc(r["hop"].ravel(), hop[te, k].ravel())
        CORR[l, :, k] = r["ans"].reshape(-1, G, G).argmax(-1) == P[te]
        probe["ans"][l, k] = CORR[l, :, k].mean(0)
    print(f"  probes layer {l}: touch AUC {np.nanmean(probe['touch_auc'][l]):.3f}  hop AUC {np.nanmean(probe['hop_auc'][l]):.3f}  "
          f"own answer {np.mean(np.diag(probe['ans'][l])):.3f}  {time.time()-t0:.0f}s", flush=True)
# other slots' answers, by group and by hops of slot j's chain, accuracy per test word
J, K = np.meshgrid(np.arange(G), np.arange(G))          # K[k, j] = k, J[k, j] = j
groups = dict(own=J == K, fed=J == K - 1, earlier=J < K - 1, later=J > K)
hb = np.minimum(nhops[te], 2)                              # (n_te, G): hops of slot j, 0 / 1 / 2+


ans_groups = {}
for l in range(L + 1):
    C = CORR[l]
    for g, msk in groups.items():
        d = ans_groups.setdefault(g, {"all": [], "hops0": [], "hops1": [], "hops2+": []})
        d["all"].append(float(C[:, msk].mean()))
        for h, nm in ((0, "hops0"), (1, "hops1"), (2, "hops2+")):
            sel = (hb[:, None, :] == h) & msk[None]
            d[nm].append(float(C[np.broadcast_to(sel, C.shape)].mean()) if sel.any() else None)
    print(f"  layer {l} answers: " + "  ".join(f"{g} {ans_groups[g]['all'][-1]:.3f} (2+ hops {ans_groups[g]['hops2+'][-1]:.3f})" for g in groups), flush=True)
# baselines: identity guess, and a linear readout of each p_j from the one-hot word
base = dict(identity_by_hops={nm: float((P[te] == np.arange(G))[hb == h].mean()) for h, nm in ((0, "hops0"), (1, "hops1"), (2, "hops2+"))})
V_ = 17 if ELEM else 625
oh = np.zeros((NW, TI * V_), np.float32); oh[np.arange(NW)[:, None], np.arange(TI)[None] * V_ + W] = 1
# dual ridge (kernel) on the one-hot word
Kmat = oh @ oh.T; Y = np.eye(G, dtype=np.float32)[P]
best = None
for lam in [0.1, 1, 10, 100]:
    alpha = np.linalg.solve(Kmat[:ntr, :ntr] + lam * np.eye(ntr), Y[:ntr].reshape(ntr, -1))
    pv = (Kmat[ntr:nva, :ntr] @ alpha).reshape(-1, G, G).argmax(-1)
    accv = (pv == P[ntr:nva]).mean()
    if best is None or accv > best[0]:
        best = (accv, lam, alpha)
pw = (Kmat[nva:, :ntr] @ best[2]).reshape(-1, G, G).argmax(-1)
base["linear_from_word_by_hops"] = {nm: float((pw == P[te])[hb == h].mean()) for h, nm in ((0, "hops0"), (1, "hops1"), (2, "hops2+"))}
base["linear_from_word_all"] = float((pw == P[te]).mean())
base["hop_share"] = {nm: float((hb == h).mean()) for h, nm in ((0, "hops0"), (1, "hops1"), (2, "hops2+"))}
print("  baselines", base, flush=True)
out["probes"] = dict(touch_auc=probe["touch_auc"].tolist(), hop_auc=probe["hop_auc"].tolist(),
                     touch_auc_mean=np.nanmean(probe["touch_auc"], 1).tolist(), hop_auc_mean=np.nanmean(probe["hop_auc"], 1).tolist(),
                     answers=ans_groups, answer_matrix_last_layer=probe["ans"][L].tolist(), baselines=base)
del H

# ---------------------------------------------------------------- pass 3: position swaps
NS = min(NW, 1500)
kk = rng.integers(0, G, NS); kp = (kk + rng.integers(1, G, NS)) % G
sw = {}
for lsw in range(L + 1):           # the position difference is added to the residual stream before block lsw+1 (0: at the input; L: after the last block)
    res = []
    for s0 in range(0, NS, bs):
        sl = slice(s0, s0 + bs); B = len(TOK[sl])
        lg, _, _ = forward(TOK[sl], swap=(kk[sl], kp[sl], lsw))
        res.append(lg[np.arange(B), kk[sl]].argmax(-1) - m.num_trans)
    pr = np.concatenate(res); tgt, org = P[np.arange(NS), kp], P[np.arange(NS), kk]
    later = kp > kk
    d = {}
    for nm, sel in (("all", np.ones(NS, bool)), ("to_later_slot", later), ("to_earlier_slot", ~later),
                    ("to_later_slot_moved_target", later & (tgt != kp))):
        d[nm] = dict(n=int(sel.sum()), new_slot_answer=float((pr == tgt)[sel].mean()), own_answer=float((pr == org)[sel].mean()),
                     new_slot_point=float((pr == kp)[sel].mean()))
    sw["input" if lsw == 0 else f"before_block_{lsw + 1}" if lsw < L else "after_last_block"] = d
    print(f"  swap at {lsw}: later {d['to_later_slot']['new_slot_answer']:.3f} new / {d['to_later_slot']['own_answer']:.3f} own;"
          f" earlier {d['to_earlier_slot']['new_slot_answer']:.3f} / {d['to_earlier_slot']['own_answer']:.3f}  {time.time()-t0:.0f}s", flush=True)
out["swap"] = sw
os.makedirs("slot_focus", exist_ok=True)
json.dump(out, open(f"slot_focus/{NAME}.json", "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
