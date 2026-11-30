"""Loss and accuracy curves of the small CPU-trained models (no-curriculum baseline, small-d64, small-d128)."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RUNS = [("p1_d64L4_lr1e-3_b64", "no curriculum (width 64, 4 blocks)", "#8a8a8a"),
        ("p4h_fork121k_lr3e-5", "small-d64 (width 64, 5 blocks)", "#1f5fa8"),
        ("q1_d128L5", "small-d128 (width 128, 5 blocks)", "#c2571a"),
        ("r2_d128", "second attempt: small2-d128 (width 128, automatic schedule)", "#2e7d32")]
fig, axs = plt.subplots(3, 1, figsize=(9, 9.5), sharex=True)
for f, lab, col in RUNS:
    c = json.load(open(f"runs/{f}.json"))["curve"]
    st = np.array([x["words"] for x in c]) / 1e6
    loss = np.array([x["loss"] for x in c])
    sm = np.convolve(loss, np.ones(3) / 3, mode="same"); sm[0], sm[-1] = loss[0], loss[-1]
    axs[0].plot(st, loss, color=col, lw=0.6, alpha=0.35)
    axs[0].plot(st, sm, color=col, lw=2, label=lab)
    va = [(s, x.get("val_slot_acc")) for s, x in zip(st, c) if x.get("val_slot_acc") is not None]
    axs[1].plot([v[0] for v in va], [v[1] for v in va], color=col, lw=2)
    axs[2].plot(st, [x["word_acc"] for x in c], color=col, lw=2)
    # learning-rate changes after the start
    lrs = [x["lr"] for x in c]
    for i in range(1, len(c)):
        if c[i - 1]["words"] > 64000 and abs(np.log(lrs[i] / lrs[i - 1])) > 0.5:
            x0 = st[i - 1]                       # the change happened just after the previous evaluation
            for ax in axs:
                ax.axvline(x0, color=col, lw=0.9, ls=":")
            txt = f"lr {lrs[i]:.0e}".replace("e-0", "e-") + (" (raised)" if lrs[i] > lrs[i - 1] else "")
            axs[2].annotate(txt, (x0, 0.02), rotation=90, fontsize=6.5, color=col,
                            xytext=(2, 0), textcoords="offset points", va="bottom")
for ax in axs:
    ax.axvspan(0, 1.28, color="#f1e6c8", alpha=0.6, lw=0)
    ax.tick_params(labelsize=8); ax.grid(color="#e8e8e8", lw=.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].text(0.64, 1.15, "growing\ncurriculum", ha="center", fontsize=7, color="#7a6a3a")
axs[0].set_yscale("log"); axs[0].set_ylim(1e-3, 2)
axs[0].set_ylabel("training loss (one batch per evaluation;\nthick: mean of 3)", fontsize=8)
axs[0].legend(fontsize=8, frameon=False, loc="lower left")
axs[1].axhline(0.717, color="#999999", lw=0.8, ls="--"); axs[1].text(8.3, 0.725, "plateau 0.717", fontsize=7, color="#777777", ha="right")
axs[1].set_ylabel("slots right, training\ndistribution (2,000 words)", fontsize=8); axs[1].set_ylim(0.5, 1.01)
axs[2].axhline(1.0, color="#999999", lw=0.8, ls="--"); axs[2].text(8.3, 0.95, "torn-bigger-13: 100%", fontsize=7, color="#777777", ha="right")
axs[2].set_ylabel("words right, $S_{25}$ selection words\n(2,000, teacher-forced)", fontsize=8); axs[2].set_ylim(0, 1.05)
axs[2].set_xlabel("training words (millions); the second attempt switched from batch 64 to 256 at 1.86M words", fontsize=8)
axs[0].set_title("Small models trained on CPU: loss and accuracy (dotted lines: learning-rate changes)", fontsize=10)
plt.tight_layout(); plt.savefig("fig_loss_curves.png", dpi=200)
