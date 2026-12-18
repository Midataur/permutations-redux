"""Importable version of the train2.py data generator and transformer."""

import numpy as np
import torch
from torch import nn


N, M_PTS, NL = 25, 10, 25
NT = N * N
START = NT + N + 1
V = START + 1
T = NL + N


def perms_of(W):
    """Return the permutation of all N points for each row of tokens."""
    B = len(W)
    perm = np.tile(np.arange(N, dtype=np.int64), (B, 1))
    rows = np.arange(B)
    for t in range(W.shape[1]):
        a, b = W[:, t] // N, W[:, t] % N
        perm[rows, a], perm[rows, b] = perm[rows, b], perm[rows, a]
    return perm


def train_words(rng, B):
    """Sample 25 letters on a uniformly chosen set of 10 points per word."""
    support = np.argsort(rng.random((B, N)), axis=1)[:, :M_PTS]
    indices = rng.integers(0, M_PTS, (B, NL, 2))
    rows = np.arange(B)[:, None]
    return N * support[rows, indices[..., 0]] + support[rows, indices[..., 1]]


def easy_words(rng, B, kmax):
    """Retain 1 to kmax sampled letters and replace the rest by identities."""
    W = train_words(rng, B)
    a = W // N
    k = rng.integers(1, kmax + 1, B)
    keep = np.argsort(rng.random((B, NL)), axis=1) < k[:, None]
    return np.where(keep, W, N * a + a)


def sample_words(rng, batch_size, step, grow=20000, mix_end=36000):
    """Sample one batch at a zero-based step of the train2.py curriculum."""
    if step < grow:
        kmax = 1 + int((NL - 1) * step / grow)
        return easy_words(rng, batch_size, kmax)

    W = train_words(rng, batch_size)
    share = 0.5 * (1 - (step - grow) / (mix_end - grow)) if step < mix_end else 0.0
    # train2.py consumes the mixture draws even after the curriculum ends.
    easy = rng.random(batch_size) < share
    if easy.any():
        W[easy] = easy_words(rng, int(easy.sum()), NL)
    return W


def batch_tokens(W):
    """Build CPU tensors of teacher-forced inputs and offset output targets."""
    P = perms_of(W)
    start = np.full((len(W), 1), START, dtype=np.int64)
    x = np.concatenate([W, start, P[:, :-1] + NT], axis=1)
    return torch.from_numpy(x), torch.from_numpy(P + NT)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        B, length, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
        q, k, v = (z.view(B, length, self.h, d // self.h).transpose(1, 2)
                   for z in (q, k, v))
        # The original experiment scales by the full embedding width.
        scores = (q @ k.transpose(-2, -1)) * d ** -0.5
        att = scores.masked_fill(mask == 0, float("-inf")).softmax(dim=-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, length, d))
        return x + self.ff(self.ln2(x))


class Model(nn.Module):
    """Five-block default model with train2.py state-dict names and mask."""

    def __init__(self, d=128, layers=5, heads=4):
        super().__init__()
        if heads <= 0 or d % heads:
            raise ValueError("The embedding width must be divisible by the head count")
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        # All positions see the entire word. START and the outputs are causal.
        mask = torch.zeros(T, T)
        mask[:, :NL] = 1
        mask[NL:, NL:] = torch.tril(torch.ones(N, N))
        self.register_buffer("mask", mask)

    def forward(self, x):
        """Predict at START and every supplied output position, up to 25 slots."""
        length = x.shape[1]
        if not NL < length <= T:
            raise ValueError(f"Expected {NL + 1} to {T} tokens per input")
        h = self.tok(x) + self.pos(torch.arange(length, device=x.device))
        mask = self.mask[:length, :length]
        for block in self.blocks:
            h = block(h, mask)
        return self.head(self.lnf(h[:, NL:]))
