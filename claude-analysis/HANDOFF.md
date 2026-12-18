# Hand-off: continuing the investigation of "Learning the symmetric group: large from small"

You are taking over an investigation started by Max Petschack (author of arXiv 2502.12717) with Claude, between 25 November and 1 December 2026. This file is your briefing. Read it, then read `claude-analysis/report.md` (version 17, the full record; the PDF is `claude-analysis/report-latex.pdf`). Section numbers below (§) refer to that report.

## 1. The question

The paper trains transformers on words in $S_{10}$ (relabelled into 10 of 25 points) and finds they generalise to $S_{25}$. The aim of this investigation is to explain *why*. The working idea is a **density argument**: the training distribution covers, densely enough, the local structures the test distribution needs. A second thread concerns the elementary-transposition model: the block structure in its position embeddings (Figure 5b), and why the earlier "naive window" training method failed.

## 2. The repository (`Midataur/permutations-redux`, branch `main`)

**Original code and models:**
- `scaling-generator/` holds the original training code (`transformer.py`, `training.py`, `dataloading.py`).
- `scaling-generator/trained-models/` holds the paper's two models:
  - `torn-bigger-13`: general transpositions; $S_{25}$, 25 letters, 5 blocks, width 402, 6 heads.
  - `elem-partitioned-long-boosted-1`: adjacent transpositions; $S_{16}$, 120 letters, the Figure 5b model.
- `fast-data-gen/` is the Rust data generator.
- `claude_instructions.txt` at the repo root is Max's short navigation note.

**Everything from this investigation is in `claude-analysis/`:**
- `report.md` is the main report, built to PDF by `make_tex.py`.
- `np_transformer.py`, `permdata.py`, `elem_tools.py`: a NumPy reimplementation of both models, plus helpers for words, permutations, pointer paths, hop counts and hop masks.
- One script per test, with JSON or log outputs; §7 of the report lists every script and how to run it.
- `coauthor-note/note.pdf`: a 15-page summary for co-authors, in the paper's style.
- `small_train/`: small models trained on CPU (see §4.9 below). Its own `README.md` covers it.

**Other folders:**
- `hpc-experiment/`: the Spartan training run of 26 November 2026, with four arms.
- `hpc-replication/`: a faithful rerun of `torn-bigger-13`, prepared but never run.

**Not in the repo (ask Max for them):**
- The Spartan run's checkpoints (`analysis-20261126-121524/_unzipped/` is git-ignored).
- The full wandb export.
- The real training and test data. These are in the git history of `Midataur/permutations`:
  - general: commit `5863de5`, `scaling-generator/data/torn_bigger/`;
  - elementary: commit `fdefb8c`, `scaling-generator/data/elem_partitioned_long_boosted/`.

  Fetch them with `git cat-file blob <commit>:<path>`.

## 3. Conventions you need

- **Tokens:**
  - General model: token $25a+b$ swaps points $a$ and $b$; identity tokens $(a,a)$ exist.
  - Elementary model: token $i>0$ swaps $i-1$ and $i$; token 0 is the identity.
- **Input layout:** the word, then START, then the answers $p_0,\dots,p_{n-2}$, fed with an offset (teacher forcing). Letters attend to each other bidirectionally; output positions see all letters and earlier outputs causally. Attention is scaled by $n_{\text{embed}}^{-1/2}$, not by the per-head width: that is a quirk of the repo, kept everywhere.
- **The pointer picture (§3.1),** used throughout. The answer for slot $k$ is found by starting a pointer at $k$ and reading the word **right to left**, moving the pointer at every letter that touches it.
  - The letters that move it are the *hop letters* of slot $k$'s *chain*.
  - $L$ is the number of hops; $s$ is the number of distinct points the chain visits.
  - "Planted" or "ladder" words have one chain of chosen $L$ and $s$ built in (§3.3).
- **Training support:** the real `torn-bigger-13` training words touch at most 10 points ($m=10$). The checkpoint config's `ACTUAL_GROUP_SIZE = 16` is wrong about the data (§2.3).
- **Metrics:** teacher-forced slot and word accuracy, plus free-running decoding with `force_valid=True` (the repo's own metric).

## 4. What has been found

Each item gives the result and where to read the details.

### 4.1 Baseline and coverage
- **Baseline:** `torn-bigger-13` gets every word right on the real test file and on fresh words (§1 items 1–3).
- **Every test word is outside the training support** (17–25 points touched), **but every chain in a test word is short:** at most about 9 hops and 10 points.
- **Coverage is proved exactly (§3.19).** The ratio of training to test probability of a chain class is
  $$R(L,s)=\binom{25-s}{10-s}\binom{25}{10}^{-1}(6.25)^{L}\,(0.82\cdot625/577)^{25-L}\quad\text{for } s\le10.$$
  Chains through 11 or more points make up $1.2\times10^{-6}$ of test slots. The rarest test chain class appears about 27,000 times in the 8M training words.
- **A scaling law follows (§3.27).** $S_n$ covers $S_N$ up to mass $\varepsilon$ iff $n\ge n^*(\lambda,\varepsilon)$, where $\lambda=2m_{\text{te}}/N$ is the expected number of hops per test slot. $N$ drops out, and the required training set grows like $N/n$. This is a law for *coverage* only: models both exceed it and, without locality, fall short of it.

### 4.2 The hop cliff of `torn-bigger-13`
- **Accuracy falls with hops, not points (§3.3, §3.17).** It falls steeply after about 15 hops, whatever the number of points. It is perfect on the long chains of its own training file (memorised) but not on fresh ones.
- **The architecture can do it.** The Spartan retraining (§3.14, `hpc-experiment/`) produced `g_m10` (a control with the paper's data, fresh words), `g_plant10` (half planted chains of 3–25 hops) and `g_plant10_b8` (the same with 8 blocks). Five blocks get 24 hops right when the data contain such chains, so the cliff is not a limit of the architecture.
- **The control has no cliff either.** It reaches 97–100% at 14–20 hops.
- **So the original's cliff comes from something in its training recipe,** probably the repeated 8M-word file, the schedule, the batch or the seed. Which of these is not known.
- **Walk shape matters (§3.20).** Back-and-forth walks are hard, while cycles are easy.

### 4.3 Mechanism
- **At the word positions, chain continuations become readable layer by layer** (§3.9–3.11). Their reach is about 1, 1, 4, 8 and 13 or more hops at layers 1–5, a pointer-jumping-like staircase. Patching shows the information flows towards the letters read earlier.
- **Specific heads link neighbouring hop letters (§3.12–3.13).** In the elementary model their offsets double with depth. How the elementary model composes 80 hops was not found.
- **Each output position computes only its own slot's chain (§3.28).**
  - It attends to its slot's letters from block 2 (block 1 in the retrained models, block 3 in the 8-block one).
  - Swapping its position embedding for another slot's, before that block, makes the model answer for the other slot; after that block, the swap changes nothing.
  - No model knows other slots' answers, beyond what the answers already given imply.
- **The current best guess for the algorithm is in §4.1 of the report.**

### 4.4 Comparing models
- **The general and elementary models share computed features (§3.23).** On the same adjacent-transposition words, about half of the deep-layer variance of each is linearly predictable from the other.
- **The three general models share their early layers almost fully and their deep layers only about half (§3.25).**
- **Decompilation to RASP** (the method of Huang et al., arXiv 2602.08857, stage 1 only; `decompile/`) **does not give a short program (§3.22).** `torn-bigger-13` needs about 213,000 lines and the elementary model's LayerNorm cannot be linearised. Models that generalise further are not sparser (§3.26).

### 4.5 The elementary model and Figure 5b
- **The model follows chains of 80 or more hops** and fails only on chains wider than those in its training data (§3.8).
- **The block boundary at position 72 is real but optional (§3.8, §3.15, §3.18, §4.3).** It appears in about half the runs with this config, at different places. The model doesn't rely on it.
- **The best hypothesis is a broken symmetry that keeps early attention local.** It is untested.

### 4.6 The naive window method (§3.21)
- **The naive window fails because it never teaches locality.** Naive-window models are 100% right on their own data but 44–78% right on one-hop test slots, and inserting letters that cannot touch the chain lowers their accuracy.
- **The two-window and partitioned methods fix it.** Their models are 100% right.

### 4.7 Leaving the plateau, and the learning-rate scheduler (§3.24)
- **The plateau is exactly the no-chain-following strategy.** Every failed general run sits at about 0.72 training-distribution slot accuracy. That is the accuracy of knowing which points are fixed and guessing by elimination: $(15+\sum_{i\le10}1/i)/25=0.717$.
- **Which runs escaped depends on data size and on the `ReduceLROnPlateau` schedule, which the history cannot separate.**

### 4.8 Corrections already made
The report's §5 lists 14 corrections to earlier claims; check them before reusing any old statement. Two examples:
- **The support size is 10, not 16.**
- **`elem-wacky-1` did train:** it is a third naive-window model.

### 4.9 Small models trained on CPU (`small_train/`, not in the report)
- **No plain hyperparameter setting escaped the plateau** in a 2-core sandbox. The bottleneck is learning which points each of the 625 tokens touches.
- **A growing curriculum fixes that.** Words start with 1 real letter, the rest identity tokens on the same 10 points, and the number of real letters rises to 25.
- **Raising the batch from 64 to 256 after the escape mattered most.**
- **The best result is `small3-d128-edited`** (1.2M parameters). It gets 97.65% of 20,000 fresh $S_{25}$ words and 98.2% of the real test file, against `torn-bigger-13`'s 100%. It was produced in three steps:
  1. a second attempt (`train2.py`, automatic schedule): 94.9%;
  2. a fine-tune on short, left-placed chains (`train3.py`): 95.9%;
  3. direct weight edits, chosen on separate tuning words: an average of 6 checkpoints, plus 3 per-head attention scales.
- **The remaining weakness:** short chains whose hop letters sit in the left half of the word. The heads covering the left half sometimes attend to earlier outputs instead.
- **Weights** are in `small_train/weights/`, in the repo's parameter names.

## 5. Open questions and suggested next steps

From §6 of the report, in the order the report suggests:
1. **Measure which chains a training procedure makes a model generalise to** (training against fresh chains, by hops and points, as in §3.17) for every new model. That is the quantity a density argument needs.
2. **Run the faithful rerun of `torn-bigger-13` with snapshots** (`hpc-replication/`): does the cliff reproduce, and when does it form?
3. **A depth test with fewer blocks:** 3 blocks on the `g_plant10` data.
4. **More seeds.** Every Spartan result is one run.
5. **Head-level patching** of `g_plant10` and `e_base`, to find how 24 and 80 hops are composed.
6. **A theory of closure:** which chains a procedure extends to beyond coverage, perhaps frequent short segments composed by the layers.
7. **Constant-learning-rate runs of the `torn-big` setting** (0.4M, 1.2M and 2M words): this separates a data-density threshold for learning the task from the scheduler. The report calls it cheap and perhaps the most useful next step.

**Other open items:**
- Why `torn-bigger-13`, but not the fresh-data control, has a cliff.
- Removing the block structure from the elementary model's position embeddings.
- Inference-only tests listed in §6 that were never run.

## 6. How the work has been done so far (for consistency)

- **Report:** `report.md` is the single exhaustive record. Each version tags changes since the previous version with **[NEW]** or **[UPDATED]**, and clears the previous version's tags. It is built with `python3 make_tex.py report.md report.tex` and xelatex. `make_tex.py` holds per-table column specifications, indexed by table order: adding a table shifts the later indices.
- **Training experiments:** these kept the paper's setup and changed only the one or two things being measured.
- **Spartan jobs:** Max ran them as one Slurm submission with minimal resources and a sensible wall time. The jobs write a zip that Max uploads; nothing is pushed from Spartan.
- **Randomness:** analyses with randomness are seeded.
- **Caveats that apply to most results:**
  - one seed per trained arm;
  - probes are linear unless stated otherwise;
  - ablations are zero or mean replacement;
  - planted-chain results at high hop counts are confounded with position (see each section's "Limits").

Ask Max (or your co-author) before changing the experimental setup beyond these conventions.
