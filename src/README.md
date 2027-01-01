# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

**Research package v1.8.0.** Extract `trajectory_returns.zip` into an empty directory and open `trajectory_returns/`. The CPU analysis uses saved checkpoint distances, inner products, game paths and training measurements. It requires no model training, GPU, image datasets or LaTeX.

The ZIP includes all [comparison scripts](comparisons/README.md). Both paper workflows reproduce the results for the residual condition in Theorem 2, the endpoint and peak conditions in Remark 2, and the cycle bound in Proposition 1. They check the paired comparison across planes and training periods, the results by seed, the two-update baseline, the fixed training steps in Table 4, the segment choices in Table 5 and every update of the five runs with momentum (Table C.3). The [planned questions and outcomes](#planned-questions-and-outcomes) and [sensitivity checks](#sensitivity-of-the-planned-comparison) below document the planned comparisons alongside the article’s exploratory analyses.

Given the ordered PCA plot, the residual and endpoint conditions each need one weight distance per qualifying segment, between its two ends. If a segment meets either condition, the weights returned relative to every marked checkpoint on that segment. If it meets neither, the weights may still have returned.

| Term in the paper | Meaning for a segment from i to k and a loop with birth b and death d |
|---|---|
| Residual condition | The squared distance between the ends in the directions the plot leaves out is below d² − b² |
| Endpoint condition | The weight distance between the ends is below the plotted distance from i to each marked checkpoint |
| Peak condition | The weight distance between the ends is below the plotted peak |
| Peak bound | One minus the weight distance between the ends divided by the plotted peak, or zero if this is negative |

The [study plans](GUIDE.md#seven-design-records) are kept as recorded. The plan for the control at rate 0.10 calls the residual and peak conditions tests.

## Set up on Linux x86-64

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -B reproduce.py --paper-only
```

Run Python without optimisation to enable the numerical assertions. The `reproduce.py` commands check the input manifest first and write results under `work/`. Start with [the expected endpoint summary](comparisons/expected.txt) to see which comparisons are checked. After a paper run, read `work/paper/endpoint_summary.txt` and `work/paper/additional_summary.txt`. The latter covers the comparisons in Sections 5.5 and 5.6. The file `work/paper/momentum_summary.txt` covers the runs with momentum over all 200 epochs. See the [game scans and update directions](comparisons/README.md#game-scans-and-update-directions) for the four checked CSV files in `work/paper/short_checks/`.

| Command | What it computes |
|---|---|
| `python -B reproduce.py --paper-only` | Reconstruct the PCA plots and bars. Measure each qualifying segment. Compute the two recorded periods, seed comparisons, expectations by length, component counts and prediction checks. Build the figures and table rows using the stored summaries for supporting studies. |
| `python -B reproduce.py` | Also replay the supporting studies, including the Gaussian paths, matched controls, adversarial game, classifier measurements and sampling checks. |
| `python -B reproduce.py --window-checks` | Check the window, prediction, matched-control and follow-up records, then run the paper analysis. |
| `python -B reproduce.py --diagnostics-only` | Check training metrics, endpoint ratios and game fit. |
| `python -B analysis/update_directions.py` | Average the cosine between consecutive updates in each matched epoch, and compute the bounds for paths with perpendicular updates of the same lengths (Section 5.2 and Appendix C.2). This takes a few seconds and is also part of `--paper-only`. |
| `python -B comparisons/loop_selection.py . --csv work/comparisons/loop_selection.csv` | Compare the strongest PC2–PC3 loop with all retained loops in the 205 matched plain SGD epochs and 205 control epochs (Appendix D.1) |
| `python -B comparisons/refit_pc23.py . --csv work/comparisons/refit_pc23.csv` | Refit PC2–PC3 to every second state and check the measured returns and endpoint condition in Section 5.3. Both paper workflows include this check. |
| `python -B analysis/time_scale.py` | Keep every 2nd, 5th, 10th or 20th state of each matched epoch and count the weight returns that remain (Table C.2). Average the cosine between consecutive epochs in the 18 SGD classifiers at learning rate 0.01 as a diagnostic. This takes a few seconds and is also part of `--paper-only`. |
| `python -B step_size/verify.py` | Recompute the control at learning rate 0.10 and compare weight returns, loops, guarantees in larger projections, averaged updates and panel loss across the three matched groups (Sections 5.2, 5.3 and 5.5). It checks the residual and peak conditions for every retained loop in the two PCA planes of each group. This takes well under a minute and is also part of `--paper-only`. |
| `python -B comparisons/short_scans.py . --output work/comparisons/short_checks` | Check the two planes, update cosines and segment lengths for the matched CNNs and compare short and long segments in all five games. |
| `python -B comparisons/momentum_checks.py . --output work/comparisons` | Count weight returns at every update of the five runs with momentum, by training period and on qualifying segments (Section 5.2 and Appendix C.3). It first compares the 41 matched epochs per seed with `momentum/records/`. This takes about 15 seconds on six cores. |
| `python -B comparisons/additional_checks.py . --output work/comparisons` | Recompute the comparisons in Sections 5.5 and 5.6. Write Tables 4 and 5 and the per-epoch counts to a separate directory. Omit the output option for a printed summary only. |
| `python -B analysis/theorem_checks.py equality` | Check the construction in Appendix A.3, including the leading PCA plane, the unique bar, the minimum residual and equality in Theorem 2. |

For a quick check of the endpoint condition, run `python -B comparisons/endpoint_checks.py .` from the package root. The [comparison guide](comparisons/README.md) explains the optional CSV output and the checks that use stored reference summaries.

The default numerical replay runs the supporting studies in sequence. Use `--parallel` for independent studies on a multicore machine. For other checks see `python -B reproduce.py --help`.

## Figures and table rows

Both paper workflows write the generated files below under `work/paper/`. The authors typeset Table C.1 directly from the training and simulation records in the package root. Each figure comes in PDF and PNG. Run `python -B window_checks/check_outputs.py` after a paper run to check the table rows and figure files again.

| Paper item | Generated file or source | Content |
|---|---|---|
| Figure 1 | `figures/projections.pdf` | Helix and ResNet-20 seed 19001 |
| Figure 2 | `figures/matched.pdf` | Seed 221401 at epoch 100, with and without momentum, showing marked checkpoints and peak locations |
| Figure A.1 | `figures/octagon.pdf` | Eight-point construction |
| Table 1 | `tables/returns.tex` | Both PCA planes for each matched CNN group and the adversarial game. Dashes indicate no retained loop. |
| Sections 5.2, 5.6 and Appendix C.1 | `short_checks/both_planes.csv`, `short_checks/cnn_angles.csv`, `short_checks/cnn_epochs.csv` | Six CNN rows, consecutive update cosines, marked comparisons and segment lengths in 615 matched epochs |
| Sections 5.4–5.5 and Appendix D.2 | `short_checks/game_scans.csv` | Two-update and longer segments, ranking by plotted drawdown, residual condition and cycle bound for the five game runs |
| Section 5.3, Duration and sampling | `refit_pc23.csv` | PC2–PC3 fitted again to updates 0, 2, …, 98 in each of the 205 matched plain SGD epochs at rate 0.01 |
| Table 2 | `tables/paired.tex` | Matched plain epochs compared across planes and periods, requiring at least one or at least two marked checkpoints |
| Table 3 | `tables/projection.tex` | Residual, endpoint and peak conditions in training order, the cycle bound and persistence on weight distances at 95% explained variance |
| Table 4 | `tables/fixed_times.tex`, `fixed_times.csv` | Weight returns at the same update indices across three matched runs, with each PC2–PC3 plot in turn supplying the times |
| Table 5 | `tables/segment_choices.tex`, `segment_choices.csv` | Measured and certified epochs for four choices of qualifying segments in matched plain SGD at rate 0.01 |
| Sections 5.5–5.6 | `additional_summary.txt` | Segment spans, counts, the two bounds on the same vertices and the minimum over all 40,320 orders of eight vertices |
| Table C.1 | [Run recipes](data/cohort/recipes.csv), [study protocols](GUIDE.md#seven-design-records), [game code](code/minmax.py) and [training details](TRAINING.md) | Training and simulation settings, with no generated table file |
| Table C.2 | `measurements/time_scale_rows.txt` | Weight returns anywhere in each subsampled epoch and median largest weight drawdowns |
| Table C.3, Section 5.2 and Appendix C.3 | `tables/momentum_periods.tex`, `momentum_summary.txt`, `momentum_epochs.csv` | Weight returns in all 1,000 epochs of the runs with momentum, by training period |
| Table D.1 | `tables/by_seed.tex` | Certified and measured returns by seed, first on all qualifying segments and then on those with at least two marked checkpoints |
| Appendix D.1, [loop selection](comparisons/README.md#loop-selection-in-appendix-d1) | `loop_selection.csv` | One row per retained PC2–PC3 loop. The measured count at rate 0.01 rose from 73 to 201 of 205 epochs. The endpoint condition certified the same 67 epochs. The control rose from zero measured epochs to one. |
| Table D.2 | `tables/selections.tex` | Peak condition on qualifying, ranked, two-update and all segments |
| Table E.1 | `tables/games.tex` | Adversarial game bounds, drawdowns and fit error |

Appendix A contains the eight-point example in Figure A.1 and the numerical checks in `analysis/theorem_checks.py`. Appendix B contains the proofs for qualifying edges and distinct qualifying segments. The [study guide](GUIDE.md) identifies each group of runs and the design records behind Table C.1. For the five rows of Table C.2, `analysis/time_scale.py` uses the same 205 epochs per group at every sampling interval. The first checkpoint of each epoch is retained in all five rows. To regenerate only this sampling analysis, run `python -B analysis/time_scale.py work/paper/measurements` from the package root.

### Additional outputs

The verifier checks 158 rows across 25 files in `work/paper/tables/`, including intermediate and diagnostic exports. Nine files correspond to the article tables above. The remaining files retain the underlying data and additional comparisons.

| Files in `work/paper/tables/` | Purpose |
|---|---|
| `paths.tex`, `paths_summary.tex` | Records and summaries for the 45 classifiers sampled at epoch ends |
| `rates.tex`, `cnn.tex`, `rates_summary.tex` | Twelve ResNet-20 and five CNN sampling records and their summaries |
| `followup.tex`, `pairs.tex` | Constant-rate runs and matched CNN pairs |
| `matched_returns.tex`, `matched.tex`, `cycles.tex` | Additional counts of weight returns, comparisons with marked checkpoints and cycle bounds |
| `planes.tex`, `seeds.tex`, `periods.tex`, `settings.tex` | Attainment of the plotted bound, grouped by plane, seed, period or experimental setting |
| `dense.tex`, `gauss.tex` | Sampling rates and Gaussian controls |

The two extra PDF and PNG pairs in `work/paper/figures/` are diagnostics. `intervals` follows CNN seed 171301 from checkpoint 170 to 2,000. `threshold` compares the smallest residual relative to the threshold with the largest weight drawdown in Q. The two quantities can come from different segments. The full replay also writes diagnostics under `work/plots/` and `work/tex/`. Additional control results appear in `work/step_size/control_rows.txt` and `work/step_size/projection_rows.txt`. The game subsampling records are in `minmax/gan_sampling.csv`.

## How to read the measurements

For Table 4, a reference plot selects the same update numbers across matched runs. A reference checkpoint need not be marked in the other two plots. For Table 5, the selection rule changes which segments are checked. Each comparison still includes all marked checkpoints on its segment. The [comparison guide](comparisons/README.md#matched-update-times-and-segment-choices) explains how to reconstruct both tables from the per-epoch counts.

A plot retains bars with a plotted drawdown bound above 0.000001. We select the largest bound, breaking ties by smaller birth distance. A segment qualifies when its final distance from the start is at most the birth distance after a peak at least as large as the death distance. We count returns and guarantees above 0.000001 in fractional units and count a bound as reached within that tolerance. For the control and the checkpoint and cycle comparisons, we also require death minus birth above 0.000000001 (Appendix C.2).

The following output paths start in `work/paper/`. The files cover overlapping sets of plots. Match records by their keys before counting them.

- `observations.csv` and `plot_results.csv` each cover the same 820 CNN epochs in three projections plus five game plots, giving 2,465 records per file. The [field guide](comparisons/README.md) distinguishes the binary indicators in the first file from the fractional guarantees and measured falls in the second. It also explains the weight distances counted in Table 3.
- `residual_threshold.csv` covers 1,399 plots, including whole runs and the game. The [reference file](analysis/residual_threshold.csv) has the same keys and 17 numerical fields. For a plot without a retained loop, the residual and the weight drawdowns on qualifying segments are blank.
- `ratio` is the smallest endpoint residual in Q divided by √(d² − b²), where b and d are the birth and death distances. A ratio below one certifies a weight return relative to every marked checkpoint on at least one qualifying segment. Here `below` and `peak_condition` count qualifying segments that meet the residual and peak conditions. The endpoint condition is in `observations.csv`.
- `q_max` is the largest weight drawdown among qualifying segments. The field `weight_max` covers all segments. A plot reaches the plotted bound on a qualifying segment if `q_max >= bound - 0.000001`.
- `measurements/qualifying_segments.csv.gz` lists 45,176 qualifying segments. `measurements/matched_epochs.csv` pairs each seed and epoch across the runs with and without momentum. `measurements/illustration.csv` contains the coordinates and distances for Figure 2.
- `measurements/reference_by_length.csv.gz` gives possible starts, draws, returns and attainments by length. Appendix D.2 computes the probability of at least one fall from the weights’ own peak when sampling starts without replacement within each length. Sum the epoch probabilities to obtain the expected counts.
- `measurements/both_planes.csv` pairs planes by group, seed and epoch for the diagnostic comparison of drawdowns with the plotted bound. For the comparison with every marked checkpoint in Table 2, use `observations.csv`.
- `measurements/plots.csv` includes `any_certified` and `any_peak` for the residual and peak conditions over all retained loops. For Section 5.4, exclude the five game plots and add the two planar views of the 205 higher-rate control epochs from `../step_size/epochs.csv`. Of 1,804 classifier plots, 1,283 contained 5,824 retained loops. Each loop was checked on its own qualifying segments.
- `measurements/settings.csv` gives counts and ranges behind the threshold diagnostic.
- `measurements/update_directions.csv` has one row for each matched epoch and training group, named in `condition`. `mean_cosine` averages 97 cosines between consecutive updates. `bound` is the observed PC2–PC3 bound, and `perpendicular_bound` is the bound when the updates keep their lengths but are mutually perpendicular. `perpendicular_leading_bound` is zero when that path has no PC1–PC2 loop. The two length fields count the updates spanned by the largest weight drawdown, over all segments and over qualifying segments. A length of zero means no return. The [reference rows](analysis/update_directions.csv) use the same fields.
- `measurements/time_scale.csv` has one row for each matched epoch, training group and spacing between kept states. `weight_max` is the largest weight drawdown when the first state is kept. In `starts_with_return`, the digits after `x` give one entry for each possible first state, with 1 for a weight return. `measurements/epoch_directions.csv` gives the mean cosine between the weight changes of consecutive epochs for each SGD classifier at learning rate 0.01. The reference rows are in [time_scale.csv](analysis/time_scale.csv) and [epoch_directions.csv](analysis/epoch_directions.csv).
- `momentum_epochs.csv` has one row for each of the 1,000 epochs with momentum. The fields are described in the [comparison guide](comparisons/README.md#momentum-over-all-200-epochs).
- `measurements/first_95_variance.csv` and `measurements/component_recovery.csv` evaluate the plotted peak on the fixed set of PC1–PC2 segments. They distinguish the component count selected for each epoch from a fixed count of 20.

In the extracted package, `step_size/expected/` has one file of measurements for each matched group and `exploratory.csv`. In the group files, the suffixes `12`, `23`, `95` and `all` name PC1–PC2, PC2–PC3, the components explaining 95% of the variance and the weight space. `residual` and `peak` are the guarantees under Theorem 2 and Remark 2, `pairs` is the number of qualifying segments and `death_share` is the death scale divided by the diameter. In `exploratory.csv`, the `averaging` fields describe the path after averaging the plain updates or undoing the average with momentum. `loss_return` belongs to the segment with the largest weight drawdown, and `loss_return_mean` is the mean over segments of that length. `leading_reference` is the chance that random segments with the lengths of the PC1–PC2 qualifying segments include a weight return, and `leading_length` is the median length of those segments. `later_reference` and `later_length` give the same for PC2–PC3. `any_peak_12` and `any_peak_23` record whether any retained loop has a qualifying segment that meets the peak condition.

## Planned questions and outcomes

We recorded plans locally before each planned study, without public registration. We retained all study runs. The preflight with seed 919101 was reserved for checking the training code. The unmatched plain runs and the pilots were analysed before the matched study was planned. The five seeds are the replication units for the matched comparison. The 41 epochs per seed are repeated observations.

The matched plan specified PC1–PC2. The two training periods were fixed in advance. Checking every retained PC2–PC3 loop for the marked-checkpoint comparison in Appendix D.1 was exploratory. Comparing results between periods and pooling the matched and unmatched plain runs were exploratory. PC1–PC2 showed no loops with momentum, which led us to PC2–PC3, so the matched results in PC2–PC3 are exploratory. The plan for the higher-rate control covered both planes, with PC2–PC3 as a secondary analysis. Only that plan included the residual and peak conditions. The comparisons with marked checkpoints, the endpoint condition, the restriction to at least two marked checkpoints, the cycle bound and the analysis of all 200 epochs with momentum were exploratory in every group. For Gaussian paths, the comparison before projection was planned and the analysis of projections was exploratory.

### Reading the planned comparisons

Unless a row specifies otherwise, use the strongest retained PC1–PC2 loop. Its lower bound on plotted drawdown is B = 1 − b/d. Set B = 0 for an empty diagram. Let Q contain its qualifying segments. For these tables only, let W and P denote the largest weight and plotted drawdowns over the whole record, and M the largest weight drawdown on Q. The planned comparison asks whether a weight drawdown reaches B on any qualifying segment. The main comparison in the paper asks whether the weights end closer to the start than at every marked checkpoint.

For a plot with a retained loop, a **shortfall** means B − M > 0.000001. The comparison of unrestricted maxima **misses** that shortfall if P − W ≤ 0.000001. Since P ≥ B, this also implies B − W ≤ 0.000001. We apply the tolerance in fractional units. In the table, B > W means B − W > 0.000001. The two control criteria below concern a weight return anywhere in the epoch. The unmatched and matched plain runs use different seeds. The four sampling rates for whole runs are 1, 2, 5 and 10 checkpoints per epoch.

| Study and comparison | Recorded outcome |
|---|---|
| Matched CNNs at rate 0.01, 205 epochs per group. Plain SGD shortfalls missed by comparing unrestricted maxima | 1 of 166 epochs with a loop, in one of five runs |
| Plain SGD shortfalls on qualifying segments | 10 of 166, with shortfalls of 0.10–17.17 percentage points. Eight were at least one percentage point |
| Same comparison with momentum 0.90 | No PC1–PC2 loops, hence no eligible epoch |
| Median variance explained in PC1–PC2 | 58.82% without momentum and 79.11% with momentum |
| Control at rate 0.10, 205 epochs. Weight return in at least 37 of 41 epochs per seed | 41 of 41 for every seed, all by more than 1% |
| Control epochs with a PC1–PC2 loop but no weight return | 0 of 34 epochs with a loop |
| ResNet-20 with AdamW. B > W at all four sampling rates over 200 epochs | 0 of 3 runs in PC1–PC2 (no loops) and 3 of 3 in PC2–PC3 |
| Ten CNN pairs at constant rate 0.03. B > W at epoch ends | 7 pairs met the criterion at momentum 0.99 only. The other 3 met it at neither 0.99 nor 0.90 |
| Same pairs with the additional requirements W ≤ 0.000001 and P ≥ 0.64 | 6 of 10 at 0.99 and 0 of 10 at 0.90. The 0.64 cutoff came from a pilot and was fixed before training the pairs |
| ResNet-20 with SGD. B > W at epoch ends | 0 of 3 runs, with no loops |
| Unmatched plain CNNs. Change in the bound before projection from one to ten checkpoints per epoch | Median increase of 11.03 percentage points, range 6.32–16.39. All five had loops at ten checkpoints per epoch |
| Gaussian paths at ten checkpoints per epoch | Loops before projection in 0 of 20 walks and 20 of 20 noisy descents |

### Sensitivity of the planned comparison

These checks concern the planned PC1–PC2 shortfall criterion. Appendix D.1 reports how many of the ten shortfalls remained. The endpoint condition in PC2–PC3 is a different criterion. For each row we refitted PCA and selected the strongest loop again. State 0 is the preceding epoch’s final checkpoint. Counts give epochs reaching B on at least one qualifying segment, out of epochs with a retained loop.

| States retained | Unmatched plain runs | Matched plain runs |
|---|---:|---:|
| 0–98 | 161 of 175 | 156 of 166 |
| 1–98 | 161 of 175 | 156 of 171 |
| 0–97 | 164 of 175 | 155 of 168 |
| 1–97 | 163 of 181 | 155 of 167 |
| State 0 and ten scheduled checkpoints | 1 of 1 | 1 of 4 |

Dropping the first, last or both checkpoints left 3, 4 and 4 of the ten shortfalls, respectively. The corresponding total numbers of shortfalls were 15, 13 and 12. The matched comparison was planned. The comparison in the unmatched runs is exploratory.

For the matched plain runs, requiring a death scale of at least 1% of the plotted diameter before selecting the strongest loop left 161 epochs, with the same ten shortfalls and the same missed case. Applying the cutoff after selecting the loop left 159 epochs. Requiring both endpoints to belong to the birth edge’s connected component at birth reduced the number reaching B from 156 to 123 of 166. Restricting the search to edges on one representative cycle gave 93 or 91, depending on the order used for third vertices of triangles sharing the same last edge.

### Study records

The [study guide](GUIDE.md) explains which comparisons were planned and how the field names correspond to the quantities above. The following paths start in the extracted package root.

| Comparison | Source records |
|---|---|
| Matched plain CNNs and constant-rate studies | [Protocol](followup/protocol.md), `followup/outcomes.csv`, `followup/window_outcomes.csv`, `followup/epoch_ends.csv`, `followup/contrasts.csv`, `followup/aggregate.json` |
| Matched momentum runs | [Protocol](momentum/protocol.md), `momentum/expected/per_seed.csv` |
| Momentum over all 200 epochs | [Protocol](momentum/all_epochs/protocol.md), `comparisons/momentum_epochs.csv` |
| Higher-rate control | [Protocol](step_size/protocol.md), `step_size/expected/plain_0.10.csv` |
| ResNet-20 with AdamW | [Protocol](provenance/docs/resnet20_protocol.md), `tables/resnet20.csv` |
| Unmatched plain CNNs | [Design](provenance/supervised/design.md), `tables/seed_outcomes.csv` |
| Gaussian paths | [Protocol](provenance/noise/protocol.md), `tables/noise_summary.csv` |
| Checkpoint selection | `window_checks/expected/boundary_summary.csv`, `followup/window_sensitivity.csv` |
| Segment restrictions and predictions | `momentum/expected/per_seed.csv`, `window_checks/panel_rows.npz`, `followup/records/plain_*/input-*.npz` |

## Interpreting sharpness

Theorem 2 permits any orthogonal projection. On some qualifying segment it bounds the fall in weight distance relative to every marked checkpoint. Equality can occur even in the unique leading PCA plane of a finite path in three dimensions, and that plane can explain a share of the variance as close to one as desired when the sample size may vary. The numerical check constructs a circle with the specified bar, lifts the points, appends two points that select the plane, and recomputes the principal components. Theorem 1 concerns the diagram alone and allows both dimension and sample size to vary.

## ResNet-18 records

The archive contains training logs and step Gram matrices for all 42 exploratory runs, including 12 ResNet-18 runs. The matrices recover the distances between every pair of epoch ends. The diagnostic file `work/paper/tables/paths_summary.tex` summarises the loop counts and drawdowns. The run-level file `work/paper/tables/paths.tex` also reports epoch-200 loss and test accuracy.

* Each `data/learning/resnet18_cifar10__*__metrics.npy` array has 200 rows. Row 199 is the final epoch. Column 0 gives the mean of the batch cross-entropy losses with equal weight for each batch. Column 1 gives accuracy on the full CIFAR-10 test set after that epoch, in percent. The run-level file displays losses below 0.001 as &lt;0.001.
* [Run summaries](provenance/resnet18_metrics.csv) give the identifier, epoch count, final loss, test accuracy, path length and net displacement. The field `val_acc` refers to the CIFAR-10 test split. The code checks the final scores against these records and verifies both distance summaries from the step Gram matrices.
* [Run recipes](data/cohort/recipes.csv) list all 42 exploratory runs. For each ResNet-18 run, the authors retained weights separately only at epochs 1, 50, 100, 150 and 200. The parameter vectors omit batch-normalisation running means and variances, so they cannot reproduce the exact test predictions.

Run `python -B reproduce.py --diagnostics-only` to regenerate `work/learning.csv` and compare it with `tables/learning.csv`. The paper workflows generate `work/paper/tables/paths.tex` and `work/paper/tables/paths_summary.tex`.

For model evaluation, access to weights or retraining, see [Training details](TRAINING.md).
