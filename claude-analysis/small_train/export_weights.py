"""Export a small_train checkpoint to model.safetensors with the parameter names of scaling-generator/transformer.py
(per-head query/key/value, sa.proj, ffwd.net.0/2, ln1/ln2, final LayerNorm as blocks.{L}, lm_head, the mask buffer per head),
so it loads into the repo's Transformer (n_embed=d, n_head, n_blocks, MASKED_MODEL=True, LEGACY_ARCHITECTURE=False, vocab 652)
and into np_transformer.NPTransformer.  Usage: python export_weights.py CKPT OUTDIR"""
import sys, json, torch
from safetensors.torch import save_file
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
out = sys.argv[2]; cfg = ck["config"]; sd = ck["model"]
state = ck if "curve" in ck else ck["state"]
d, L, H = cfg.get("d", cfg.get("width")), cfg["layers"], cfg["heads"]; hs = d // H
T = 50; m = torch.zeros(T, T); m[:25, :25] = 1; m[25:, :25] = 1; m[25:, 25:] = torch.tril(torch.ones(25, 25))
o = {"token_embedding_table.weight": sd["tok.weight"], "position_embedding.weight": sd["pos.weight"], "lm_head.weight": sd["head.weight"],
     f"blocks.{L}.weight": sd["lnf.weight"], f"blocks.{L}.bias": sd["lnf.bias"]}
for i in range(L):
    p = f"blocks.{i}."; q, k, v = sd[f"blocks.{i}.qkv.weight"].split(d, 0)
    for h in range(H):
        for nm, Wm in (("query", q), ("key", k), ("value", v)):
            o[p + f"sa.heads.{h}.{nm}.weight"] = Wm[h * hs:(h + 1) * hs]
        o[p + f"sa.heads.{h}.tril"] = m.clone()
    o[p + "sa.proj.weight"], o[p + "sa.proj.bias"] = sd[f"blocks.{i}.proj.weight"], sd[f"blocks.{i}.proj.bias"]
    for a, b in (("ln1", "ln1"), ("ln2", "ln2")):
        o[p + f"{b}.weight"], o[p + f"{b}.bias"] = sd[f"blocks.{i}.{a}.weight"], sd[f"blocks.{i}.{a}.bias"]
    o[p + "ffwd.net.0.weight"], o[p + "ffwd.net.0.bias"] = sd[f"blocks.{i}.ff.0.weight"], sd[f"blocks.{i}.ff.0.bias"]
    o[p + "ffwd.net.2.weight"], o[p + "ffwd.net.2.bias"] = sd[f"blocks.{i}.ff.2.weight"], sd[f"blocks.{i}.ff.2.bias"]
import os; os.makedirs(out, exist_ok=True)
save_file({k: v.float().clone().contiguous() for k, v in o.items()}, f"{out}/model.safetensors")
json.dump(dict(n_embed=d, n_head=H, n_blocks=L, vocab_size=652, context_length=50, max_group_size=25, input_length=25,
               masked_model=True, legacy_architecture=False, dropout=0.0, train_steps=state["step"], train_words=state["words"],
               training=cfg, curve=state["curve"]), open(f"{out}/config.json", "w"), indent=1)
print("wrote", out, len(o), "tensors")
