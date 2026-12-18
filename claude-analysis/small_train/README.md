# Small permutation models

The [50M Apple GPU experiment](local_50m/README.md) follows the CPU runs below. Its [exported weights](weights/small-50m-d128/) use the same architecture as `small2-d128`. The original 2,000-word test file is shared across runs. The fresh 20,000-word samples use different seeds.

## CPU runs (30 November 2026)

Aim: a setup that matches `torn-bigger-13` and is small enough to train in Claude's sandbox (2 CPU cores, no GPU, 7 GB memory).
**Not reached, but close:** editing the weights of the third attempt directly (`small3-d128-edited`) gives 97.65% of 20,000 fresh words right and 98.2% of the real test file free-running, against `torn-bigger-13`'s 100%. The third attempt alone reached 95.9%, the second 94.9%, the first 76%.

## Weights (`weights/`)

The exported models use the parameter names of `scaling-generator/transformer.py`.
- `n_head=4`, `n_blocks=5`, `MASKED_MODEL=True`, `LEGACY_ARCHITECTURE=False`, vocabulary 652, context 50.
- They load into the repo's `Transformer`, and into `np_transformer.NPTransformer(path, 25, 25, n_head=4, n_blocks=5)`.
- `config.json` holds the training settings and the learning curve.

| model | parameters | width | fresh $S_{25}$ words (20,000), teacher-forced | test file, free-running (`force_valid`) | test file slots | training words seen |
|---|---|---|---|---|---|---|
| `small3-d128-edited` (weight edits, best) | 1.2M | 128 | 97.65% (slots 99.90%) | 98.2% | 99.93% | no further training |
| [`small-50m-d128`](local_50m/README.md) (Apple GPU) | 1.2M | 128 | 87.485% (slots 99.455%) | 88.7% | 99.506% | 50M |
| `small3-d128` (third attempt) | 1.2M | 128 | 95.9% (slots 99.83%) | 96.2% | 99.84% | 7.9M + 2.1M fine-tuning |
| `small2-d128` (second attempt) | 1.2M | 128 | 94.9% (slots 99.79%) | 95.7% | 99.81% | 7.9M |
| `small-d64` | 0.34M | 64 | 75.8% (slots 98.87%) | 78.0% | 98.93% | 8.4M |
| `small-d128` | 1.2M | 128 | 67.8% (slots 98.36%) | 70.2% | 98.41% | 6.7M |
| `torn-bigger-13` | 9.9M | 402 | 100% (20,000 of 20,000) | 100% | 100% | 1.3 billion presented (8M distinct) |

The test file is the real 2,000-word `torn_bigger` test file.

## Direct weight edits (`small3-d128-edited`, `surgery_*.py`, no gradient training)

Every edit was chosen on 5,000 fresh tuning words (seed 2024) and confirmed on another 5,000 (seed 4048). The final 20,000 words (seed 777) and the test file were used only for the final evaluation.

**Diagnosis** (`surgery_diag.py`, `surgery_diag2.py`): the model splits the word between heads.
- Block 3 head 2 and block 4 head 3 find a one-hop slot's hop letter almost only when it is on the right (0.26–0.37 of their attention for positions 15–24, about 0.01 for 0–9).
- Block 4 head 4 (0.13–0.31 for positions 0–14) and, more weakly, block 4 head 1 cover the left and middle.
- Block 5 head 1 then reads the hop letter wherever it is (about 0.4).
- On the rare wrong left-half slots, block 4 head 4 looks at the earlier outputs instead (0.51 of its attention, against 0.38) and misses the hop letter (0.001, against 0.17). Block 5 head 1 then spreads its attention thinly.

**Edit 1, weight averaging** (`surgery_soup.py`): the uniform average of six checkpoints of one lineage:
- the second attempt's best and last;
- the third attempt's best and last;
- the stronger fine-tune's best and last.

Final words: 95.92% → 96.91%. Hand-picked subsets were no better on the tuning words, so the plain average was kept.

**Edit 2, attention sharpness per head** (`surgery_heads.py`): a coordinate search over the 20 heads, scaling each head's attention logits by 0.7–1.6. A change was kept only if it gained at least 5 tuning words. Three changes were kept:
- block 4 head 1 sharpened by 1.15 (the second left/middle reader);
- block 5 head 2 sharpened by 1.15;
- block 1 head 4 softened to 0.7.

The scales are built into the query weights (`surgery_final.py`), so the result is an ordinary model. Check words: 96.48% → 97.06%. Final words: 96.91% → 97.65%.

**Result:**
- Wrong words fell from 816 to 470 of 20,000.
- One-hop slots with the hop letter in positions 0–9: 0.35–0.40% → 0.17–0.18% wrong. In positions 15–24: 0.01–0.05%.
- Error rates are now nearly flat in the number of hops (0.09–0.13% of slots for 1–5 hops).

## Third attempt: fine-tuning on the weakness (`small3-d128`, `train3.py`, about 1 hour)

**The weakness:** `small2-d128`'s errors (`error_patterns.py`) concentrate on short chains whose letters sit in the left half of the word. A one-hop slot is wrong 0.55–0.58% of the time when its hop letter is in positions 0–9, against 0.03–0.06% in positions 15–24, although such slots are as common in training as in test. Most wrong answers are guesses among the values not yet used, the plateau strategy.

**The fine-tune:**
- Starting point: `small2-d128`, with a fresh AdamW state.
- Data: half original words, half targeted words. Targeted words keep the 10-point support, have $k\sim U\{1..15\}$ real letters (the rest identity tokens), and place those letters with position weights falling linearly from 3 (left) to 1 (right). 42% of their moved slots are one-hop chains, against 3% in original words.
- Learning rate: $3\times10^{-4}$ with the plateau decay of `train2.py`, batch 256. It stopped itself after 2.1M words.

**Result:** wrong words 1,013 → 816 of 20,000; one-hop slots with the hop in positions 0–9: 0.55–0.58% → 0.35–0.40% wrong; positions 15–24 unchanged (0.04–0.05%). The left-half weakness shrank by about a third but did not go away.

**A stronger variant made no further gain** (`r3b_d128`): 70% targeted words, position weights 5 → 1, and decay on the selection accuracy, starting from `small3-d128`. Its best checkpoint got 95.7% of the 20,000 words.

## Recipe of the second attempt (`small2-d128`, `train2.py`, about 5.5 hours on 2 CPU cores)

**Model:** 5 blocks, width 128, 4 heads, the repo's architecture; AdamW, weight decay 0.05, 500 warm-up steps.

**Schedule, all automatic:**
- **Steps 0–20,000:** the growing curriculum (below), batch 64, learning rate $10^{-3}$.
- **After step 20,000:** the share of curriculum words falls linearly from 0.5 to 0. It ended at step 36,000; the run was resumed once to bring that forward from step 50,000, because at batch 256 a step holds 4 times as many words.
- **Batch:** raised from 64 to 256 once training-distribution accuracy (4,000 words) reached 0.9. That happened at step 29,000 (1.86M words), and test word accuracy went from 26% to 55% within 64,000 words.
- **Learning rate:** divided by $\sqrt{10}$ whenever training-distribution accuracy had not improved by 0.0005 for 8 evaluations (8 × 64,000 words), never before the curriculum words are gone. It went $10^{-3}$ → $3.2\times10^{-4}$ (5.4M words; words right 72% → 87%) → $10^{-4}$ (6.1M) → $3.2\times10^{-5}$ (6.7M) → $10^{-5}$ (7.2M), then stopped at 8.1M words.
- **Checkpoint:** the best one by word accuracy on 2,000 fresh selection words, which are independent of the final test sets (step 52,750, 7.9M words).

**Remaining errors:** 1,013 of 20,000 words. One-hop slots now fail most (0.34%), then two-hop slots (0.24%); chains of 3 or more hops fail 0.03–0.2% of the time. Slots around 20 are the worst (0.44%).

**What the second attempt changed, and what it shows:**
- **The larger batch after the escape mattered most.** At batch 64 gradient noise was the limit.
- **Lowering the learning rate on a plateau, and only after the curriculum, avoided the first attempt's mistake.**
- **Width 128 learned faster per word than width 64.**

## Recipe of the first attempt (`small-d64`)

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

- `train3.py`: the third attempt's targeted fine-tune.
- `train2.py`: the second attempt's automatic schedule.
- `error_patterns*.py`: the error analysis (`CKPT=... OUT=...` environment variables).
- `train.py`: training (first attempt), with the curriculum options `--grow`, `--paced`, `--mix`, `--mix_until`, `--lr_steps`, `--resume`.
- `eval_final.py`: the comparison with `torn-bigger-13`.
- `export_weights.py`: the conversion to the repo's parameter names.
- `probe_ckpt.py`, `err_by_hops.py`: diagnostics.
- `runs/*.log`, `runs/*.json`: every run's log and learning curve.
- `runs/*_final_eval.json`: the final evaluations.
