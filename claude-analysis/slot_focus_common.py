"""Model loading, words and hidden states at the output positions, shared by slot_focus_mlp.py (section 3.28)."""
import numpy as np
import np_transformer
from np_transformer import NPTransformer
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


def setup(name, nw, seed=29):
    path, nb = SPECS[name]
    if name == "elem":
        m = NPTransformer(path, 16, 120, n_blocks=nb, num_trans=16)
        W = np.loadtxt("/home/claude/elem_data/test_data.csv", delimiter=",", dtype=np.int64, max_rows=nw)
        P = apply_words_elem(W); hops = trajectories_elem(W)["hops"]
    else:
        m = NPTransformer(path, 25, 25, n_blocks=nb)
        W = np.random.default_rng(seed).integers(0, 625, size=(nw, 25)); P = apply_words(W, 25); hops = trajectories(W, 25)["hops"]
    TOK = np.concatenate([W, np.full((len(W), 1), m.START), P[:, :-1] + m.num_trans], 1)
    OUT = m.input_len + np.arange(m.max_group)
    return m, W, P, hops, TOK, OUT


def hidden(m, TOK, OUT, bs=100):
    hs = []
    for s in range(0, len(TOK), bs):
        _, h = m.forward(TOK[s:s + bs], return_hidden=True)
        hs.append(np.stack([x[:, OUT] for x in h], 0).astype(np.float32))
    return np.concatenate(hs, 1)
