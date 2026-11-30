# Small models trained on CPU (30 November 2026)

Aim: a setup that matches `torn-bigger-13` and is small enough to train in Claude's sandbox (2 CPU cores, no GPU, 7 GB memory).
**Not reached:** the best model gets 76% of words right, against `torn-bigger-13`'s 100%.

## Weights (`weights/`)

Both models use the parameter names of `scaling-generator/transformer.py`:
- `n_head=4`, `n_blocks=5`, `MASKED_MODEL=True`, `LEGACY_ARCHITECTURE=False`, vocabulary 652, context 50.
- They load into the repo's `Transformer`, and into `np_transformer.NPTransformer(path, 25, 25, n_head=4, n_blocks=5)`.
- `config.json` holds the training settings and the learning curve.

| model | parameters | width | fresh $S_{25}$ words (20,000), teacher-forced | test file, free-running (`force_valid`) | test file slots | training words seen |
|---|---|---|---|---|---|---|
| `small-d64` (best) | 0.34M | 64 | 75.8% (slots 98.87%) | 78.0% | 98.93% | 8.4M |
| `small-d128` | 1.2M | 128 | 67.8% (slots 98.36%) | 70.2% | 98.41% | 6.7M |
| `torn-bigger-13` | 9.9M | 402 | 100% (20,000 of 20,000) | 100% | 100% | 1.3 billion presented (8M distinct) |

The test file is the real 2,000-word `torn_bigger` test file.

## Recipe (`small-d64`)

**Model and optimiser:**
- 5 blocks, width 64, 4 heads, no dropout, the repo's architecture (including attention scaled by `n_embed**-0.5`).
- AdamW with weight decay 0.05, batch 64, 500 warm-up steps.

**Data:** the `torn-bigger-13` distribution, generated fresh at every step: a random 10 of the 25 points, then 25 letters uniform over the 100 tokens on them.

**Schedule:**
1. **Steps 0–20,000, growing curriculum:** words with only $k$ real letters, the rest identity tokens $(a,a)$ on the same 10 points. $k$ is uniform up to a maximum that rises linearly from 1 to 25.
2. **Steps 20,000–71,000:** half original words and half curriculum words with $k$ up to 25, learning rate $10^{-3}$.
3. **Steps 71,000–105,000:** original words only, learning rate $10^{-3}$.
4. **Steps 105,000–113,000:** learning rate $3\times10^{-4}$.
5. **Steps 113,000–121,000:** learning rate $10^{-4}$.
6. **Steps 121,000–131,000:** learning rate $3\times10^{-5}$.

The path was reached by forking from checkpoints (runs `p4`, `p4b`, `p4e`, `p4f`, `p4g`, `p4h` in `runs/`). About 5 hours of one CPU core in total.

## What was learned

- **Without a curriculum, nothing escapes the plateau here.** Width 64, learning rate $10^{-3}$, batch 64 stayed at 0.72 of slots on the training distribution for 62,000 steps. That is exactly the accuracy of knowing that the 15 untouched points are fixed and guessing among the unused values for the other 10: $(15+\sum_{i\le10}1/i)/25=0.717$.
- **The obstacle is learning which points each of the 625 tokens touches.** Trained on single-letter words alone, a model learns them in 2,000 steps. Mixed with long words from the start (1 to 25 real letters), it never learns even the single-letter ones.
- **The curriculum has to grow,** and the switch to original words has to be gradual: an abrupt switch at step 20,000 undid the progress in both the 4- and the 5-block model. Pacing it on accuracy (raise $k$ only once 80–90% of moved slots are right) also works, but more slowly.
- **Stepping the learning rate down gives a jump at each step:** from 25% to 55% of words at $3\times10^{-4}$, then to 70–77%. But it has to wait until the training distribution is nearly learned. `small-d128` was stepped down too early, at 0.94 on its training distribution, and stalled at 65–70% of words.
- **The remaining errors are not long chains.** In `small-d64`, one-hop slots are wrong 0.9% of the time, about as often as 3–5-hop slots, and the first output slot is worst (2.5%). The model reads letters imprecisely in 25-point words, which are much busier than its 10-point training words.

## Files

- `train.py`: training, with the curriculum options `--grow`, `--paced`, `--mix`, `--mix_until`, `--lr_steps`, `--resume`.
- `eval_final.py`: the comparison with `torn-bigger-13`.
- `export_weights.py`: the conversion to the repo's parameter names.
- `probe_ckpt.py`, `err_by_hops.py`: diagnostics.
- `runs/*.log`, `runs/*.json`: every run's log and learning curve.
- `runs/*_final_eval.json`: the final evaluations.
