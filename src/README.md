# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

**Research package v1.4.0.** Extract `trajectory_returns.zip` into an empty directory and open `trajectory_returns/`. The CPU analysis uses saved checkpoint distances, inner products, game paths and training measurements. It requires no model training, GPU, image datasets or LaTeX.

The ZIP includes all [comparison scripts](comparisons/README.md). Both paper workflows reproduce the residual test in Theorem 2, the endpoint and peak tests in Remark 2, and the cycle guarantee in Proposition 1. They check the paired comparison across planes and training periods, the results by seed, and the two-update baseline. No separate analysis download is needed.

## Set up on Linux x86-64

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -B reproduce.py --paper-only
```

Run Python without optimisation to enable the numerical assertions. The `reproduce.py` commands check the input manifest first and write results under `work/`. Start with [the expected endpoint summary](comparisons/expected.txt) to see which comparisons are checked. After a paper run, read `work/paper/endpoint_summary.txt` and the per-plot outcomes in `work/paper/observations.csv`.

| Command | What it computes |
|---|---|
| `python -B reproduce.py --paper-only` | Reconstruct the PCA plots and bars. Measure each qualifying segment. Compute the two recorded periods, seed comparisons, expectations by length, component counts and prediction checks. Build the figures and table rows using the stored summaries for supporting studies. |
| `python -B reproduce.py` | Also replay the supporting studies, including the Gaussian paths, matched controls, adversarial game, classifier measurements and sampling checks. |
| `python -B reproduce.py --window-checks` | Check the window, prediction, matched-control and follow-up records, then run the paper analysis. |
| `python -B reproduce.py --diagnostics-only` | Check training metrics, endpoint ratios and game fit. |
| `python -B analysis/update_directions.py` | Average the cosine between consecutive updates in each matched epoch, and compute the bounds for paths with perpendicular updates of the same lengths (Section 5.2 and Appendix C.2). This takes a few seconds and is also part of `--paper-only`. |
| `python -B analysis/time_scale.py` | Keep every 2nd, 5th, 10th or 20th state of each matched epoch and count the weight returns that remain (Table C.2). Average the cosine between consecutive epochs in the 18 SGD classifiers at learning rate 0.01 as a diagnostic. This takes a few seconds and is also part of `--paper-only`. |
| `python -B step_size/verify.py` | Recompute the control at learning rate 0.10 and compare weight returns, loops, guarantees in larger projections, averaged updates and panel loss across the three conditions (Sections 5.2, 5.3 and 5.5). It checks the residual and peak tests for every retained loop in the two PCA planes of the three matched conditions. This takes well under a minute and is also part of `--paper-only`. |
| `python -B analysis/theorem_checks.py equality` | Check the construction in Appendix A.3, including the leading PCA plane, the unique bar, the minimum residual and equality in Theorem 2. |

For a quick check of the endpoint test, run `python -B comparisons/endpoint_checks.py .` from the package root. The [comparison guide](comparisons/README.md) explains the optional CSV output and the checks that use stored reference summaries.

The default numerical replay runs the supporting studies in sequence. Use `--parallel` for independent studies on a multicore machine. For other checks see `python -B reproduce.py --help`.

## Figures and table rows

Both paper workflows write the following files under `work/paper/`. Each figure comes in PDF and PNG. Run `python -B window_checks/check_outputs.py` after a paper run to check the table rows and figure files again.

| Paper item | Generated file | Content |
|---|---|---|
| Figure 1 | `figures/projections.pdf` | Helix and ResNet-20 seed 19001 |
| Figure 2 | `figures/matched.pdf` | Seed 221401 at epoch 100, with and without momentum, with marks and peak locations |
| Figure A.1 | `figures/octagon.pdf` | Eight-point construction |
| Table 1 | `tables/returns.tex` | Residual and endpoint tests alongside measured returns relative to every mark |
| Table 2 | `tables/paired.tex` | Matched plain epochs compared across planes with one or several marks, including both training periods |
| Table 3 | `tables/projection.tex` | Tests in training order and guarantees for every order at 95% explained variance |
| Table C.2 | `measurements/time_scale_rows.txt` | Weight returns after subsampling each matched epoch |
| Table D.1 | `tables/by_seed.tex` | Endpoint certificates and measured returns by seed, with and without the two-mark minimum |
| Table D.2 | `tables/selections.tex` | Peak test on qualifying, ranked, two-update and all segments |
| Table E.1 | `tables/games.tex` | Adversarial game guarantees, drawdowns and fit |

Tables C.1, F.1 and F.2 are typeset directly in the article. The records below are relative to the package root. The [study guide](GUIDE.md) explains the six protocols, the timing of the analyses and the meaning of the original field names.

| Comparison | Supporting records |
|---|---|
| Training settings in Table C.1 | [Training details](TRAINING.md), [run recipes](data/cohort/recipes.csv) and [protocols](GUIDE.md#six-design-records) |
| Matched CNN and control outcomes in Table F.1 | `followup/window_outcomes.csv`, `momentum/expected/per_seed.csv`, `step_size/expected/plain_0.10.csv` |
| Whole runs and controls in Table F.1 | `tables/resnet20.csv`, `followup/epoch_ends.csv`, `tables/seed_outcomes.csv`, `tables/noise_summary.csv` |
| Checkpoint selection in Table F.2 | `window_checks/expected/boundary_summary.csv`, `followup/window_sensitivity.csv` |
| Segment restrictions and predictions in Appendix F.2 | `momentum/expected/per_seed.csv`, `window_checks/panel_rows.npz`, `followup/records/plain_*/input-*.npz` |

### Additional outputs

The verifier checks 142 rows across 22 files in `work/paper/tables/`, including intermediate and diagnostic exports. Six files correspond to the article tables above. The remaining files retain the underlying data and additional comparisons.

| Files in `work/paper/tables/` | Purpose |
|---|---|
| `paths.tex`, `paths_summary.tex` | Records and summaries for the 45 classifiers sampled at epoch ends |
| `rates.tex`, `cnn.tex`, `rates_summary.tex` | Twelve ResNet-20 and five CNN sampling records and their summaries |
| `followup.tex`, `pairs.tex` | Constant-rate runs and matched CNN pairs |
| `matched_returns.tex`, `matched.tex`, `cycles.tex` | Additional counts of ordinary returns, marked comparisons and cycle checks |
| `planes.tex`, `seeds.tex`, `periods.tex`, `settings.tex` | Attainment of the plotted bound, grouped by plane, seed, period or experimental setting |
| `dense.tex`, `gauss.tex` | Sampling rates and Gaussian controls |

The two extra PDF and PNG pairs in `work/paper/figures/` are diagnostics. `intervals` follows CNN seed 171301 from checkpoint 170 to 2,000. `threshold` compares the smallest residual relative to the threshold with the largest weight drawdown in Q. The two quantities can come from different segments. The full replay also writes diagnostics under `work/plots/` and `work/tex/`. Additional control results appear in `work/step_size/control_rows.txt` and `work/step_size/projection_rows.txt`. The game subsampling records are in `minmax/gan_sampling.csv`.

## How to read the measurements

A plot retains bars with relative drawdown bound above 0.000001. We select the largest bound, breaking ties by smaller birth distance. A segment qualifies when its final distance from the start is at most the birth distance after a peak at least as large as the death distance. We count returns and guarantees above 0.000001 in fractional units and count a bound as reached within that tolerance. For the control and the new comparisons, we also require death minus birth above 0.000000001 (Appendix C.2).

The following output paths start in `work/paper/`. The files cover overlapping sets of plots. Match records by their keys before counting them.

- `observations.csv` and `plot_results.csv` each cover the same 820 CNN epochs in three projections plus five game plots, giving 2,465 records per file. The [field guide](comparisons/README.md) distinguishes the binary indicators in the first file from the fractional guarantees and measured falls in the second. It also explains the weight distances counted in Table 3.
- `residual_threshold.csv` covers 1,399 plots, including whole runs and the game. The [reference file](analysis/residual_threshold.csv) has the same keys and 17 numerical fields. For a plot without a retained loop, the residual and qualifying drawdowns are blank.
- `ratio` is the smallest endpoint residual in Q divided by √(d² − b²), where b and d are the birth and death distances. A ratio below one guarantees a return. Here `below` and `peak_test` count qualifying segments passing the residual and peak tests. The endpoint test is in `observations.csv`.
- `q_max` is the largest weight drawdown among qualifying segments. The field `weight_max` covers all segments. A plot reaches the plotted bound on a qualifying segment if `q_max >= bound - 0.000001`.
- `measurements/qualifying_segments.csv.gz` lists 45,176 qualifying segments. `measurements/matched_epochs.csv` pairs each seed and epoch across the two training conditions. `measurements/illustration.csv` contains the coordinates and distances for Figure 2.
- `measurements/reference_by_length.csv.gz` gives possible starts, draws, returns and attainments by length. Appendix D.2 computes the probability of at least one fall from the weights’ own peak when sampling starts without replacement within each length. Sum the epoch probabilities to obtain the expected counts.
- `measurements/both_planes.csv` pairs planes by group, seed and epoch for the diagnostic comparison of drawdowns with the plotted bound. For the comparison with every mark in Table 2, use `observations.csv`.
- `measurements/plots.csv` includes `any_certified` and `any_peak` for the residual and peak tests over all retained loops. For Section 5.4, exclude the five game plots and add the two planar views of the 205 higher-rate control epochs from `../step_size/epochs.csv`. Of 1,804 classifier plots, 1,283 contained 5,824 retained loops. Each loop was tested on its own qualifying segments.
- `measurements/settings.csv` gives counts and ranges behind the threshold diagnostic.
- `measurements/update_directions.csv` has one row for each matched epoch and condition. `mean_cosine` averages 97 cosines between consecutive updates. `bound` is the observed PC2–PC3 bound, and `perpendicular_bound` is the bound when the updates keep their lengths but are mutually perpendicular. `perpendicular_leading_bound` is zero when that path has no PC1–PC2 loop. The two length fields count the updates spanned by the largest weight drawdown, over all segments and over qualifying segments. A length of zero means no return. The [reference rows](analysis/update_directions.csv) use the same fields.
- `measurements/time_scale.csv` has one row for each matched epoch, condition and spacing between kept states. `weight_max` is the largest weight drawdown when the first state is kept. In `starts_with_return`, the digits after `x` give one entry for each possible first state, with 1 for a weight return. `measurements/epoch_directions.csv` gives the mean cosine between the weight changes of consecutive epochs for each SGD classifier at learning rate 0.01. The reference rows are in [time_scale.csv](analysis/time_scale.csv) and [epoch_directions.csv](analysis/epoch_directions.csv).
- `measurements/first_95_variance.csv` and `measurements/component_recovery.csv` evaluate the plotted peak on the fixed set of PC1–PC2 segments. They distinguish the component count selected for each epoch from a fixed count of 20.

In the extracted package, `step_size/expected/` has one file of measurements for each matched condition and `exploratory.csv`. In the condition files, the suffixes `12`, `23`, `95` and `all` name PC1–PC2, PC2–PC3, the components explaining 95% of the variance and the weight space. `residual` and `peak` are the guarantees under Theorem 2 and Remark 2, `pairs` is the number of qualifying segments and `death_share` is the death scale divided by the diameter. In `exploratory.csv`, the `averaging` fields describe the path after averaging the plain updates or undoing the average with momentum. `loss_return` belongs to the segment with the largest weight drawdown, and `loss_return_mean` is the mean over segments of that length. `leading_reference` is the chance that random segments with the lengths of the PC1–PC2 qualifying segments include a weight return, and `leading_length` is the median length of those segments. `later_reference` and `later_length` give the same for PC2–PC3. `any_peak_12` and `any_peak_23` record whether any retained loop passes the peak test.

The planned matched comparison uses PC1–PC2. The comparison in PC2–PC3 and the split into epochs 55–75 and 91–110 are retrospective. The control at learning rate 0.10 was planned after those two conditions had been analysed and before its own training. The five seeds are the replication units. Pooling the ten plain runs in PC1–PC2 is exploratory. The [study guide](GUIDE.md) identifies the cohorts and design records.

## Interpreting sharpness

Theorem 2 permits any orthogonal projection. On some qualifying segment it bounds the return relative to every intervening checkpoint at least the death distance from the start in the plot. Equality can occur even in the unique leading PCA plane of a finite path in three dimensions when sample size may vary. The numerical check constructs a circle with the specified bar, lifts the points, appends two points that select the plane, and recomputes the principal components. Theorem 1 concerns the diagram alone and allows both dimension and sample size to vary.

## ResNet-18 records

The archive contains training logs and step Gram matrices for all 42 exploratory runs, including 12 ResNet-18 runs. The matrices recover the distances between every pair of epoch ends. The diagnostic file `work/paper/tables/paths_summary.tex` summarises the loop counts and drawdowns. The run-level file `work/paper/tables/paths.tex` also reports epoch-200 loss and test accuracy.

* Each `data/learning/resnet18_cifar10__*__metrics.npy` array has 200 rows. Row 199 is the final epoch. Column 0 gives the mean of the batch cross-entropy losses with equal weight for each batch. Column 1 gives accuracy on the full CIFAR-10 test set after that epoch, in percent. The run-level file displays losses below 0.001 as &lt;0.001.
* [Run summaries](provenance/resnet18_metrics.csv) give the identifier, epoch count, final loss, test accuracy, path length and net displacement. The field `val_acc` refers to the CIFAR-10 test split. The code checks the final scores against these records and verifies both distance summaries from the step Gram matrices.
* [Run recipes](data/cohort/recipes.csv) list all 42 exploratory runs. For each ResNet-18 run, the authors retained weights separately only at epochs 1, 50, 100, 150 and 200. The parameter vectors omit batch-normalisation running means and variances, so those vectors alone cannot reproduce the exact test predictions.

Run `python -B reproduce.py --diagnostics-only` to regenerate `work/learning.csv` and compare it with `tables/learning.csv`. The paper workflows generate `work/paper/tables/paths.tex` and `work/paper/tables/paths_summary.tex`.

For model evaluation, access to weights or retraining, see [Training details](TRAINING.md).
