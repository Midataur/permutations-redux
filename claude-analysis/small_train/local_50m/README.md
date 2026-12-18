# Generalisation after 50 million training words

The width-128 model solved **1,774 of 2,000 original test words (88.7%)** with constrained greedy decoding. The [best earlier small model](../weights/small3-d128-edited/) solved 1,964 on that file. The gap is 190 words, or 9.5 percentage points. The budget, training schedule and checkpoint selection all changed, so this comparison cannot isolate the effect of additional training data.

The [research report](../../report.md) discusses the comparison in §3.29. The [coordination log](../../AGENT_LOG.md) records plans for the next run.

![Whole-word accuracy on validation and monitoring words, and validation loss during the 50M run](fig_50m.svg)

## How to read the scores

A word counts as correct when the model gets all 25 output positions right. Raw scores use the true preceding outputs and unrestricted argmax. The constrained decoder selects among permutation values it has yet to use.

| Sample | Evaluation | Correct words | Accuracy |
| --- | --- | ---: | ---: |
| Ten-point validation, seed 61319 | Raw | 3,997 / 4,000 | 99.925% |
| 25-point monitor, seed 61320 | Raw at 50M | 1,777 / 2,000 | 88.85% |
| Fresh 25-point test, seed 61321 | Raw | 17,497 / 20,000 | 87.485% |
| Same fresh test | Constrained with true prefixes | 17,613 / 20,000 | 88.065% |
| Original test file | Raw | 1,766 / 2,000 | 88.3% |
| Original test file | Constrained greedy from START | 1,774 / 2,000 | 88.7% |

The fresh test had **99.455% slot accuracy**. One wrong slot makes the entire word wrong. On the original file, the constrained score with true prefixes matched greedy decoding. The prefixes agree until the first error, when exact match is already lost.

The 25-point monitor rose from 69.95% at 40M to 88.85% at 50M. It used the same 2,000 words at every milestone, independent of the final tests. The earlier CPU runs used seed 777 for their fresh test. Use the shared original file for a comparison on identical words.

## Records and weights

- [Final scores](50m-runs/d128-seed42/results.json), [226 saved evaluations](50m-runs/d128-seed42/learning_curve.csv), [training settings](50m-runs/d128-seed42/config.json) and [environment](50m-runs/d128-seed42/sessions.jsonl).
- [Inference model](../weights/small-50m-d128/model.safetensors) and [model configuration](../weights/small-50m-d128/config.json) use the repository's transformer parameter names. The export splits the combined query, key and value matrices into four heads per block. Its SHA-256 is `9f64463080ed97c876264949e6edfe422b263e253b439ebf3529ea79942ffc9d`.
- [Final training checkpoint](50m-runs/d128-seed42/words_50000000.pt) includes AdamW moments and random states for continuation. Its SHA-256 is `1455ff56fa0dd2887a890f55369c1920b989a1d1b2cc5394e8e8745da18c120a`. Intermediate checkpoints stay local.

## Run in VS Code or a terminal

Open this `local_50m` folder in VS Code to use **Terminal → Run Task**, or run the commands below here. Use Python 3.10 or newer. The launcher looks for PyTorch and NumPy, and creates a dedicated environment in `~/.venvs/permutations-redux-50m` if needed. Set `PERM_PYTHON` to choose an interpreter. The recorded run used Python 3.12.3, PyTorch 2.14.1, NumPy 2.2.6 and Apple MPS. CPU is available with `--device cpu`. Floating-point results may vary by device and version.

### Recheck the saved model

```bash
bash run_50m.sh --evaluate 50m-runs/d128-seed42/words_50000000.pt
```

Fresh evaluation uses generated data. To include the original 2,000-word test, append `--archive /path/to/handoff-bundle.zip` to an evaluation or training command, or place that ZIP beside the launcher. The archive is separate from this repository. The loader reads `handoff-bundle/data/torn_bigger/test_data.csv` and `test_data_perms.csv` inside the ZIP and verifies each label by multiplying the transpositions. Evaluation alone prints scores and leaves the saved run unchanged.

### Continue to 60M

```bash
bash run_60m.sh --smoke
bash run_60m.sh
```

The smoke test exercises the real parent checkpoint in a temporary directory. The second command starts or resumes `50m-runs/d128-seed42-60m-lr1e-5/`. It preserves the parent's optimiser, data stream and batch size of 256. The learning rate stays at 0.00001, with checks at 52M, 54M, 56M, 58M and 60M. The CSV includes the parent history. This is a planned experiment. Report version 18 ends at 50M.

### Reproduce from scratch

```bash
bash run_50m.sh --smoke
bash run_50m.sh
```

The default reproduction writes to `50m-runs/d128-seed42-reproduction/` to protect the published run. Press **Ctrl+C** once and wait for the saved word count. Run the same command to resume. For a separate experiment use a new `--seed` or `--output 50m-runs/my-run`.

The model follows [train2.py](../train2.py) with five blocks, four heads and 1,163,008 parameters. Each new training word draws its letters from a random ten-point subset of 25 labels. The curriculum increases the number of active letters for 20,000 updates and phases out easier words by update 36,000. The batch rose from 64 to 256 at update 33,000 when validation slot accuracy crossed 90%. AdamW used weight decay 0.05. The rate rose to 0.001 in 500 steps, held through the curriculum and followed a cosine decay to 0.00001 at word 50,000,000. The budget was fixed in advance.

### Watch the dashboard

Open [dashboard.html](dashboard.html) locally for the completed run. The trainer updates the dashboard after saved evaluations on macOS with `/usr/bin/jq`. The page checks for new data every eight seconds while visible. The terminal prints progress, speed and estimated time remaining. Choose a run from the menu to inspect its charts or export the CSV.

For a separate watcher on macOS, run `bash dashboard.sh --open` in a second terminal. For one refresh use `bash dashboard.sh --once`. Both read the text reports under `50m-runs/`. The generated `dashboard-data.js` stays local.
