# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Extract `trajectory_returns_2026-12-25.zip` into an empty directory. Open a terminal in the extracted folder beside `reproduce.py`. The CPU analysis uses saved distances, training records, selected outputs and step Gram matrices. Each entry of a step Gram matrix is the inner product of two changes in the network parameters. No raw trajectories, image datasets, GPU or LaTeX are needed.

## Set up on Linux x86-64

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
```

## Reproduce the paper

Run a command below from the extracted folder. Each command checks the input manifest first. Use Python without optimisation so that the numerical checks execute.

| Command | Scope |
|---|---|
| `python -B reproduce.py --paper-only` | Recompute the residual threshold and plotted-peak tests from the packaged arrays and game paths. Compare all 989 plot records against the reference CSV. Check direct scans and game sampling from saved records, then build the paper’s figures and numerical rows. Supporting comparisons use verified reference data. |
| `python -B reproduce.py --revision-only` | Recompute the window comparisons, matched controls, follow-up study and classifier performance summaries. Build the paper’s figures and rows using the saved residual CSV and supporting results. |
| `python -B reproduce.py` | Replay the numerical analyses, including the game and Gaussian controls. Recompute the residuals and check supporting outputs against reference values. Add `--parallel` to overlap independent studies. A complete successful run ends with **All comparisons passed.** |

The residual calculation uses three worker processes. Set `WORKERS=1` for a lower memory footprint. The table exporter reads the verified reference CSVs for supporting comparisons in all modes. The complete run separately recomputes and checks those inputs.

## Manuscript outputs

The output directory is `work/paper/`. Run `python -B revision/check_outputs.py` to check the 89 generated rows and the four PDF and PNG figure pairs there. Files in `work/plots/` and `work/tex/` are intermediate diagnostics for individual studies.

| Paper | File in work/paper | Source |
|---|---|---|
| Figure 1 | figures/projections.pdf | ResNet-20 seed 19001 and the helix |
| Figure 2 | figures/threshold.pdf | Selected settings in residual_threshold.csv |
| Figure 3 | figures/intervals.pdf | CNN seed 171301, checkpoints 170–2000 |
| Figure A.1 | figures/octagon.pdf | Eight-point construction |
| Table 2 | tables/settings.tex | Threshold, observed returns and attainment of the plotted bound |
| Tables D.1–D.5 | tables/paths.tex, rates.tex, followup.tex, cnn.tex, pairs.tex | Classifier summaries |
| Table E.1 | tables/games.tex | Guarantees, observed returns and fit |
| Tables F.4–F.5 | tables/dense.tex, gauss.tex | Sampling rates and Gaussian controls |

Table 1 gives the distances in Section 4.1. The training settings in Table C.1 and planned comparisons in Tables F.1–F.3 are set in the manuscript. See the [study guide](GUIDE.md), [recorded window results](followup/window_outcomes.csv), [endpoint checks](revision/expected/boundary_summary.csv), [window sensitivity](followup/window_sensitivity.csv) and [segment restrictions](extension/expected/per_seed.csv). The [sampling records](minmax/gan_sampling.csv) give the every-tenth-update comparison in Appendix E.1.

## Read the threshold analysis

[analysis/residual_threshold.py](analysis/residual_threshold.py) fits the PCA axes for each path and inspects the bar with largest death-to-birth ratio, breaking ties by smaller birth. A qualifying segment ends within the birth distance after reaching at least the death distance. In [the reference CSV](analysis/residual_threshold.csv), each record represents a plot. A plot with no bar has no qualifying segments and blank residual and drawdown fields for those segments.

* `ratio` divides the smallest endpoint residual among qualifying segments by the square root of the difference between squared death and squared birth. A ratio below one guarantees a return on a qualifying segment. `below` and `peak_test` count segments with a positive guarantee above tolerance under Theorem 2 and Remark 2 respectively.
* `q_max` is the largest measured weight drawdown on a qualifying segment. Its segment can differ from the one attaining the minimum residual. `weight_max` covers the entire path. A positive drawdown exceeds 0.000001 in fractional units. Attainment of the plotted bound requires `q_max >= bound - 0.000001`.
* Figure 2 and Table 2 use the same six groups. The last row of the table concerns ten additional constant-rate CNNs at momentum 0.99. Figure 2 combines the two PC1–PC2 epoch-end rows.
* `python -B analysis/checks.py` checks the counts against archived segment records. `python -B analysis/theorem_checks.py equality lower_bound` runs the numerical checks of the constructions and bounds. The proof of sharpness allows unrestricted projection dimension. The guarantee applies to PCA planes.

## Table D.1 and the ResNet-18 records

The archive contains training logs for all 42 exploratory runs. Table D.1 uses the epoch-200 loss and test accuracy for each of the 12 ResNet-18 runs.

* Each `data/learning/resnet18_cifar10__*__metrics.npy` array has 200 rows. Row 199 is the final epoch. Column 0 gives the mean of the batch cross-entropy losses with equal weight for each batch. Column 1 gives accuracy on the full CIFAR-10 test set after that epoch, in percent. The table displays losses below 0.001 as &lt;0.001.
* [Run summaries](provenance/resnet18_metrics.csv) give the identifier, epoch count, final loss, test accuracy, path length and net displacement. The field `val_acc` refers to the CIFAR-10 test split. The code checks the final scores against these records and verifies both distance summaries from the step Gram matrices.
* [Run recipes](data/cohort/recipes.csv) index the 30 raw histories kept together. The ResNet-18 weights are held separately. The parameter vectors omit batch-normalisation running means and variances, so those vectors alone cannot reproduce the exact test predictions.

Run `python -B reproduce.py --diagnostics-only` to regenerate `work/learning.csv` and compare it with `tables/learning.csv`. The commands above also build `work/paper/tables/paths.tex`.

For model evaluation, access to weights or retraining, see [Training details](TRAINING.md).
