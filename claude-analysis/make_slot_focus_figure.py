"""Figure for section 3.28: attention to the slot's letters, probes for own and later answers, and position swaps."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

MODELS = [("general", "torn-bigger-13", "#1f5fa8", "o"), ("g_m10", "g_m10", "#c2571a", "s"), ("g_plant10", "g_plant10", "#3a8a3a", "^"),
          ("g_plant10_b8", "g_plant10_b8 (8 blocks)", "#7a4fa0", "D"), ("elem", "elementary", "#555555", "v")]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
for key, lab, col, mk in MODELS:
    d = json.load(open(f"slot_focus/{key}.json")); L = d["layers"]
    a = d["attention"]["touch_slot"]; best = np.array(a["mean_by_layer_head"]).max(1) / a["uniform"]
    axs[0].plot(np.arange(1, L + 1), best, "-" + mk, color=col, lw=1.8, ms=5, label=lab)
    ans = d["probes"]["answers"]; hk = "hops2+"
    axs[1].plot(np.arange(L + 1), ans["own"][hk], "-" + mk, color=col, lw=1.8, ms=5)
    axs[1].plot(np.arange(L + 1), ans["later"][hk], ":" + mk, color=col, lw=1.2, ms=3.5, alpha=.8)
    sw = d["swap"]; ks = list(sw.keys())
    axs[2].plot(np.arange(1, len(ks) + 1), [sw[k]["to_later_slot"]["new_slot_answer"] for k in ks], "-" + mk, color=col, lw=1.8, ms=5)
axs[0].axhline(1, color="#999999", lw=.8, ls="--")
axs[0].set_xlabel("block", fontsize=8); axs[0].set_ylabel("attention to letters touching the slot,\nbest head / uniform", fontsize=8)
axs[0].set_title("1. Attention from the output position\nto the letters that touch its slot", fontsize=9)
axs[1].set_xlabel("layer (0 = embeddings)", fontsize=8); axs[1].set_ylabel("linear probe accuracy (chains of 2+ hops)", fontsize=8)
axs[1].set_title("2. Own answer (solid) and answers\nof later slots (dotted)", fontsize=9)
axs[2].set_xlabel("block before which the slot is swapped (last point: after the final block)", fontsize=7.5)
axs[2].set_ylabel("predicts the new slot's answer", fontsize=8)
axs[2].set_title("3. Swap the slot (to a later slot):\nwhen is the choice of slot fixed?", fontsize=9)
for ax in axs:
    ax.tick_params(labelsize=7); ax.grid(color="#e5e5e5", lw=.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig("fig_slot_focus.png", dpi=200)
