# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Extract `trajectory_returns.zip` into an empty directory. Start beside `reproduce.py`. The CPU analysis reads checkpoint distances, inner products, game paths and saved training measurements.

## Set up on Linux x86-64

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -B reproduce.py --paper-only
```

Run Python without optimisation to enable the numerical assertions. The commands check the input manifest first and write results under `work/`.

| Command | What it computes |
|---|---|
| `python -B reproduce.py --paper-only` | Reconstruct the PCA plots and bars. Measure each qualifying segment. Compute the two recorded periods, seed comparisons, expectations by length, component counts and prediction checks. Build the figures and table rows using the stored summaries for supporting studies. |
| `python -B reproduce.py` | Also replay the supporting studies, including the Gaussian paths, matched controls, adversarial game, classifier measurements and sampling checks. |
| `python -B reproduce.py --window-checks` | Check the window, prediction, matched-control and follow-up records, then run the paper analysis. |
| `python -B reproduce.py --diagnostics-only` | Check training metrics, endpoint ratios and game fit. |
| `python -B analysis/update_directions.py` | Average the cosine between consecutive updates in each matched epoch, and compute the bounds for paths with perpendicular updates of the same lengths (Appendix C.4). This takes a few seconds and is also part of `--paper-only`. |
| `python -B analysis/time_scale.py` | Keep every 2nd, 5th, 10th or 20th state of each matched epoch and count the weight returns that remain. Average the cosine between consecutive epochs in the 18 SGD classifiers at learning rate 0.01 (Appendix C.5). This takes a few seconds and is also part of `--paper-only`. |
| `python -B step_size/verify.py` | Recompute the control at learning rate 0.10 and compare it with the two matched conditions: weight returns, loops, guarantees in larger projections, averaged updates and panel loss (Sections 5.2, 5.3 and 5.5). It also counts the PC1–PC2 loops with a weight return on a qualifying segment and applies both tests to every retained loop (Appendix D). This takes well under a minute and is also part of `--paper-only`. |
| `python -B analysis/theorem_checks.py equality` | Check the construction in Appendix A.3, including the leading PCA plane, the unique bar, the minimum residual and equality in Theorem 2. |

The default numerical replay runs the supporting studies in sequence. Use `--parallel` for independent studies on a multicore machine. For other checks see `python -B reproduce.py --help`.

## Figures and table rows

The paths below start in `work/paper/`. Run `python -B window_checks/check_outputs.py` to check the 104 data rows in thirteen generated table files and the five PDF and PNG figure pairs. The directories `work/plots/` and `work/tex/` contain intermediate diagnostics.

| Item | File | Content |
|---|---|---|
| Figure 1 | `figures/projections.pdf` | Helix and ResNet-20 seed 19001 |
| Figure 2 | `figures/matched.pdf` | Seed 221401 at epoch 100, with and without momentum |
| Figure 3 | `figures/intervals.pdf` | CNN seed 171301, checkpoints 170–2000 |
| Figure 4 | `figures/threshold.pdf` | Minimum residual ratio and largest weight drawdown on qualifying segments in each plane |
| Figure A.1 | `figures/octagon.pdf` | Eight-point construction |
| Table 1 | `tables/matched_returns.tex` | Guarantees and measured returns in the 205 matched epochs per condition, PC2–PC3. `step_size/verify.py` checks the row for rate 0.10 |
| Table 2 | `tables/planes.tex` | Where the weights reach each plane’s plotted bound in the 341 epochs with both loops |
| Table C.2 | `measurements/time_scale_rows.txt` | Weight returns when only some states of each matched epoch are kept |
| Tables D.1–D.3 | `tables/paths.tex`, `rates.tex`, `followup.tex` | Epoch ends, sampling rates and constant learning rates |
| Tables D.4–D.5 | `tables/cnn.tex`, `pairs.tex` | Dense CNNs and matched PC1–PC2 epochs |
| Table D.6 | `../step_size/control_rows.txt` | Plain SGD at learning rate 0.10 |
| Table D.7 | `tables/seeds.tex` | PC2–PC3 seed comparisons |
| Table D.8 | `tables/periods.tex` | The two recorded periods and pooled counts for matched PC2–PC3 plots |
| Table D.9 | `tables/settings.tex` | Nine settings with residual and peak guarantees, observed returns and attainment |
| Table E.1 | `tables/games.tex` | Guarantees, observed returns and fit |
| Table F.4 | `../step_size/projection_rows.txt` | Residual test in the components explaining 95% and 99% of the variance |
| Tables F.5–F.6 | `tables/dense.tex`, `gauss.tex` | Sampling rates and Gaussian controls |

Table C.1 and Tables F.1–F.3 are typeset directly in the article. See the [training settings](TRAINING.md) and [study protocols](GUIDE.md).

The following paths are relative to the extracted `trajectory_returns.zip` directory.

| Comparison | Records in the research ZIP |
|---|---|
| Planned outcomes in Table F.1 | `followup/window_outcomes.csv`, `step_size/expected/plain_0.10.csv` |
| Segment restrictions in Table F.2 | `momentum/expected/per_seed.csv` |
| State selection in Table F.3 | `window_checks/expected/boundary_summary.csv` and `followup/window_sensitivity.csv` |
| Every tenth update in Appendix E.1 | `minmax/gan_sampling.csv` |

## How to read the measurements

A plot retains bars with relative drawdown bound above 0.000001. We select the largest bound, breaking ties by smaller birth distance. A segment qualifies when its final distance from the start is at most the birth distance after a peak at least as large as the death distance. We use fractional units and a tolerance of 0.000001 for positive returns and attainment.

- `residual_threshold.csv` gives 1,399 plot records. The independent [reference file](analysis/residual_threshold.csv) has the same keys and 17 numerical fields. A plot without a retained bar has no qualifying segment. Its residual and qualifying drawdowns are blank.
- `ratio` is the smallest endpoint residual divided by the square root of the difference of squared death and birth distances. A ratio below one guarantees a return. The fields `below` and `peak_test` count segments with positive guarantees above tolerance under Theorem 2 and Remark 2. Tables 1 and D.9 count plots with at least one such segment.
- `q_max` is the largest weight drawdown among qualifying segments. That segment can differ from the one giving the minimum residual. The field `weight_max` covers all segments. A plot reaches the bound if `q_max >= bound - 0.000001`.
- `measurements/qualifying_segments.csv.gz` lists 45,176 qualifying segments. `measurements/matched_epochs.csv` pairs each seed and epoch across the two training conditions. `measurements/illustration.csv` contains the coordinates and distances for Figure 2.
- `measurements/reference_by_length.csv.gz` gives the possible starts, the number of draws and the counts of returns and attainments by interval length. Appendix C.3 samples distinct starts without replacement within each length. Sum the resulting epoch probabilities to obtain the expected counts in Table D.8.
- `measurements/both_planes.csv` pairs the two planes by group, seed and epoch. Table 2 uses the pooled plain runs. For each plane, classify an epoch by whether `q_max` reaches its bound, only `weight_max` reaches it, or neither does. Comparing the two unrestricted maxima is a separate test in Appendix F.
- `measurements/plots.csv` holds the same plots with more fields. `any_certified` and `any_peak` record whether any retained loop, not only the strongest, gives a positive guarantee under Theorem 2 or Remark 2.
- `measurements/settings.csv` gives the counts and ranges in Table D.9. Figure 4 includes the plots with retained loops in those settings.
- `measurements/update_directions.csv` has one row for each matched epoch and condition. `mean_cosine` averages 97 cosines between consecutive updates. `bound` is the observed PC2–PC3 bound, and `perpendicular_bound` is the bound when the updates keep their lengths but are mutually perpendicular. `perpendicular_leading_bound` is zero when that path has no PC1–PC2 loop. The two length fields count the updates spanned by the largest weight drawdown, over all segments and over qualifying segments. A length of zero means no return. The [reference rows](analysis/update_directions.csv) use the same fields.
- `measurements/time_scale.csv` has one row for each matched epoch, condition and spacing between kept states. `weight_max` is the largest weight drawdown when the first state is kept. In `starts_with_return`, the digits after `x` give one entry for each possible first state, with 1 for a weight return. `measurements/epoch_directions.csv` gives the mean cosine between the weight changes of consecutive epochs for each SGD classifier at learning rate 0.01. The reference rows are in [time_scale.csv](analysis/time_scale.csv) and [epoch_directions.csv](analysis/epoch_directions.csv).
- `measurements/first_95_variance.csv` and `measurements/component_recovery.csv` evaluate the plotted peak on the fixed set of PC1–PC2 segments. They distinguish the component count selected for each epoch from a fixed count of 20.

- `step_size/expected/` has one file of measurements for each matched condition and `exploratory.csv`. In the condition files, the suffixes `12`, `23`, `95` and `all` name PC1–PC2, PC2–PC3, the components explaining 95% of the variance and the weight space. `residual` and `peak` are the guarantees under Theorem 2 and Remark 2, `pairs` is the number of qualifying segments and `death_share` is the death scale divided by the diameter. In `exploratory.csv`, the `averaging` fields describe the path after averaging the plain updates or undoing the average with momentum. `loss_return` belongs to the segment with the largest weight drawdown, and `loss_return_mean` is the mean over segments of that length. `leading_reference` is the chance that random segments with the lengths of the PC1–PC2 qualifying segments include a weight return, and `leading_length` is the median length of those segments. `later_reference` and `later_length` give the same for PC2–PC3. `any_peak_12` and `any_peak_23` record whether any retained loop passes the peak test.

The planned matched comparison uses PC1–PC2. The comparison in PC2–PC3 and the split into epochs 55–75 and 91–110 are retrospective. The control at learning rate 0.10 was planned after those two conditions had been analysed and before its own training. The five seeds are the replication units. Pooling the ten plain runs in PC1–PC2 is exploratory. The [study guide](GUIDE.md) identifies the cohorts and design records.

## Interpreting sharpness

Theorem 2 permits any orthogonal projection. Equality can occur even in the unique leading PCA plane of a finite path in three dimensions when sample size may vary. The numerical check constructs a circle with the specified bar, lifts the points, appends two points that select the plane, and recomputes the principal components. Theorem 1 concerns the diagram alone and allows both dimension and sample size to vary.

## Table D.1 and the ResNet-18 records

The archive contains training logs for all 42 exploratory runs. Table D.1 uses the epoch-200 loss and test accuracy for each of the 12 ResNet-18 runs.

* Each `data/learning/resnet18_cifar10__*__metrics.npy` array has 200 rows. Row 199 is the final epoch. Column 0 gives the mean of the batch cross-entropy losses with equal weight for each batch. Column 1 gives accuracy on the full CIFAR-10 test set after that epoch, in percent. The table displays losses below 0.001 as &lt;0.001.
* [Run summaries](provenance/resnet18_metrics.csv) give the identifier, epoch count, final loss, test accuracy, path length and net displacement. The field `val_acc` refers to the CIFAR-10 test split. The code checks the final scores against these records and verifies both distance summaries from the step Gram matrices.
* [Run recipes](data/cohort/recipes.csv) index the 30 raw histories kept together. The ResNet-18 weights are held separately. The parameter vectors omit batch-normalisation running means and variances, so those vectors alone cannot reproduce the exact test predictions.

Run `python -B reproduce.py --diagnostics-only` to regenerate `work/learning.csv` and compare it with `tables/learning.csv`. The commands above also build `work/paper/tables/paths.tex`.

For model evaluation, access to weights or retraining, see [Training details](TRAINING.md).
