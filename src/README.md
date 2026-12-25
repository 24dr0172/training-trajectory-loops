# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

This ZIP contains everything needed to reproduce the numerical analyses on a CPU. It uses saved distances, step Gram matrices, training records and selected model outputs. You do not need raw trajectories, image datasets, a GPU or LaTeX.

## 1. Set up once

Extract the ZIP into a fresh directory. Open a terminal in the folder containing this README and `reproduce.py`. On Linux x86-64 with Python 3.12, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
```

## 2. Verify the results

```bash
python -B reproduce.py
```

The program verifies the input checksums, recomputes the analyses and compares them with the archived results. **A successful run ends with “All comparisons passed.”** The full check can take time. To use multiple CPU cores, add `--parallel` to the command.

## 3. Find the outputs

| Folder | Contents |
|---|---|
| `work/plots/` | Five figures in PDF and PNG format |
| `work/tex/` | Numerical rows for Tables 2–4 and D.1–D.8, including all panels. Table 1 describes the study design. |
| `work/followup/` | Per-run results and a generated summary in `RESULTS.md` |
| `work/extension/` | All 615 single-epoch windows and 49,200 controls in Table 3 |
| `work/minmax/` | Adversarial games and a bilinear check |

In `work/tex/`, Table 2 uses `common.tex` and `common_groups.tex`. Table 3 uses `window_groups.tex` (including the combined plain-SGD row) and `nulls.tex`. For the full numerical replay, use the command in Section 2.

### What the short replay checks

`python -B reproduce.py --revision-only` checks the input hashes and rebuilds the figures and table files. It recomputes the single-epoch window analyses, the matched controls and Table D.3. It also rebuilds classifier performance from logs and saved outputs. For other results, including the geometry in Table D.1, it reads archived CSV files. Matching the typeset rows in this mode checks their rendering and consistency. Use `python -B reproduce.py` to recompute the underlying analyses from the packaged inputs.

### Table D.1 and the ResNet-18 records

The package contains training logs for all 42 exploratory runs. For each of the 12 ResNet-18 runs, Table D.1 reports the training loss and test accuracy at epoch 200.

* Each `data/learning/resnet18_cifar10__*__metrics.npy` array has 200 rows in epoch order. Column 0 gives the unweighted mean of batch cross-entropies during the epoch. Column 1 gives accuracy in percent on the full CIFAR-10 test set after that epoch. Table D.1 uses row 199. Training losses below 0.001 are printed as <0.001.
* `provenance/resnet18_metrics.csv` records the run identifier, epoch count, final loss, test accuracy, path length and net displacement from the full-space result CSVs. The field `val_acc` uses the CIFAR-10 test split. The replay checks final scores against these records and verifies both geometric summaries from the step Gram matrices.
* `data/cohort/recipes.csv` lists checkpoint availability for the separate folder of 30 raw runs. The ResNet-18 weights are held separately. They omit the running means and variances used by batch normalisation. The logged accuracies can be checked against the run summaries, but the weights alone cannot reproduce the original test predictions.

To regenerate the performance summaries in `work/learning.csv` and check them against `tables/learning.csv`, run `python -B reproduce.py --diagnostics-only`. Run `python -B reproduce.py --revision-only` to rebuild and check `work/tex/paths.tex` and the other article tables and figures. Both replay modes read the metric arrays.

In the Table 3 data, `original` and `plain` refer to the first and second plain-SGD cohorts. `cos90` uses the second cohort’s seeds with momentum 0.90 and cosine decay.

In Figure 3B, “Global” means the largest drawdown anywhere in the window. A shortfall occurs when no segment qualifying for the bar meets its projected bound in weight space. The maximally persistent bar has the largest death-to-birth ratio for positive births.

Table D.4C compares the qualifying segments with an equal number ranked by projected drawdown. Run `python -B extension/topk.py` for this exploratory comparison alone. It writes `work/extension/topk.csv` (one row per window with a bar) and `work/tex/topk.tex`. The full and `--revision-only` runs verify both outputs.

The `expected/` folders contain reference values. The five dated protocols document the experimental design. The program checks the reference files automatically. The ancillary prediction analyses use saved distances between probability vectors.

For model evaluation and retraining, see [Training details](TRAINING.md).
