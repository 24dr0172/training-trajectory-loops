# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Extract `trajectory_returns_2026-12-25.zip` into an empty directory. Open a terminal in the extracted folder beside `reproduce.py`. The CPU analysis uses saved distances, training records, selected outputs and step Gram matrices. Each entry of a step Gram matrix is the inner product of two changes in the network parameters. No raw trajectories, image datasets, GPU or LaTeX are needed.

## Set up on Linux x86-64

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
```

## Verify the results

Both commands check the input checksums and create the paper’s figures and table rows. Choose one.

| Check | Command | What it computes |
|---|---|---|
| Full numerical reproduction | `python -B reproduce.py` | Recomputes the numerical analyses from the packaged inputs and compares them with the reference results. Add `--parallel` to overlap independent studies. |
| Quick check | `python -B reproduce.py --revision-only` | Recomputes the single-epoch window analyses, matched controls, Table D.3 and classifier performance from logs and saved outputs. It renders other results from saved CSVs, including the drawdowns and bounds in Table D.1. |

A successful full run ends with **All comparisons passed.** The quick check verifies the presentation of values read from CSVs. Use the full run to recompute those values. For either mode, `python -B revision/check_outputs.py` checks the numerical rows and figure files.

## Find the outputs

| Folder | Contents |
|---|---|
| `work/plots/` | Figures 1, 2, 3, A.1 and D.1 in PDF and PNG formats |
| `work/tex/` | The 17 files for Tables 2–4 and D.1–D.8. Table 1 describes the design and is part of the manuscript source. |
| `work/followup/` | Per-run results and a summary in `RESULTS.md` for the 28-run study |
| `work/extension/` | 410 plain-SGD windows, 205 matched momentum windows and 49,200 simulated control paths |
| `work/revision/` | Checks of window boundaries, segment selection and predictions |
| `work/minmax/` | Five GAN runs and one bilinear check in the full run |

Table 2 uses `common.tex` and `common_groups.tex`. Table 3A uses `window_groups.tex` and Table 3B uses `nulls.tex`. The 341 plain-SGD windows with a PC1–PC2 bar form the sample for the comparison of qualifying segments. The 410 windows include those without a bar.

## Reading the comparisons

A segment qualifies when its projected endpoint distance is at most the selected bar’s birth scale and its projected peak is at least the death scale. The set of qualifying segments is Q. A shortfall means that even the largest drawdown in weight space over Q falls below the projected lower bound by more than the tolerance.

In Figure 3B, **Window maxima** uses a separate maximum in each space over the entire window. The other rows compare the same training steps in both spaces. In Table 3, **Plain 1** and **Plain 2** denote plain-SGD cohorts 1 and 2. **Momentum** denotes the runs at momentum 0.90 matched to cohort 2.

For each window with a bar, Table D.4C compares Q with the same number of segments ranked by projected drawdown. Run `python -B extension/topk.py` for this exploratory comparison alone. It writes `work/extension/topk.csv` and `work/tex/topk.tex`. Both reproduction modes check these outputs.

See the [guide to fields, study designs and recorded terminology](GUIDE.md) for cohort names, cutoffs, controls and the five design records.

## Table D.1 and the ResNet-18 records

The archive contains training logs for all 42 exploratory runs. Table D.1 uses the epoch-200 loss and test accuracy for each of the 12 ResNet-18 runs.

* Each `data/learning/resnet18_cifar10__*__metrics.npy` array has 200 rows. Row 199 is the final epoch. Column 0 gives the mean of the batch cross-entropy losses with equal weight for each batch. Column 1 gives accuracy on the full CIFAR-10 test set after that epoch, in percent. The table displays losses below 0.001 as &lt;0.001.
* [Run summaries](provenance/resnet18_metrics.csv) give the identifier, epoch count, final loss, test accuracy, path length and net displacement. The field `val_acc` refers to the CIFAR-10 test split. The code checks the final scores against these records and verifies both distance summaries from the step Gram matrices.
* [Run recipes](data/cohort/recipes.csv) index the 30 raw histories kept together. The ResNet-18 weights are held separately. The parameter vectors omit batch-normalisation running means and variances, so those vectors alone cannot reproduce the exact test predictions.

Run `python -B reproduce.py --diagnostics-only` to regenerate `work/learning.csv` and compare it with `tables/learning.csv`. The two reproduction modes above also build `work/tex/paths.tex`.

For model evaluation, access to weights or retraining, see [Training details](TRAINING.md).
