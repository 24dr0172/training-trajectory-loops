# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Shivam Singh, Annesha Sen and S. P. Tiwari

Persistent homology gives a lower bound on how far the plotted path returns towards an earlier point, whatever the checkpoint order. A loop alone does not prove that the weights returned. Given the ordered PCA plot, one weight distance per qualifying segment can certify a return relative to every marked checkpoint. If it does not, the weights may still have returned. The package also compares qualifying segments with random segments of the same lengths and a two-update baseline.

**[Download the research package and checksum (v1.8.0)](https://github.com/24dr0172/training-trajectory-loops/releases/tag/v1.8.0)** · [Reproduction guide](src/README.md) · [Study records](src/GUIDE.md) · [Planned questions and outcomes](src/README.md#planned-questions-and-outcomes)

The research ZIP includes all analysis scripts, numerical inputs, training logs, reference measurements and study protocols. GitHub’s automatic source archives omit the numerical inputs.

## Verify and run

Save `trajectory_returns.zip` and `trajectory_returns.zip.sha256` from the release page in one directory. On Linux x86-64 with Python 3.12, run

```bash
sha256sum -c trajectory_returns.zip.sha256
unzip -q trajectory_returns.zip
cd trajectory_returns
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -B reproduce.py --paper-only
```

The command checks the inputs and reproduces the manuscript comparisons on a CPU, including all seven rows of Table 1, the game scans, update directions, all 200 epochs of the runs with momentum, Tables 4 and 5 and the eight-vertex example in Section 5.5. It requires no model training, image datasets, LaTeX or separate supplement. It uses stored summaries for some supporting studies. To recompute those studies as well, run `python -B reproduce.py`.

For an independent archive check, save [verify.py](checks/verify.py) beside the two downloads and run `python3 -B verify.py`. It checks the research ZIP, all 912 files in its manifest and eight study checksum lists. The [repository checksum](checks/trajectory_returns.zip.sha256) is identical to the release attachment.

## Find the results

The paths below start in `work/paper/`. See the [complete table map](src/README.md#figures-and-table-rows) and [comparison guide](src/comparisons/README.md) for the remaining outputs and field definitions.

| Manuscript item | Generated file | What it measures |
|---|---|---|
| Table 1 | `tables/returns.tex` | Both PCA planes for each matched CNN group and the adversarial game. Dashes indicate no retained loop. |
| Sections 5.2, 5.6 and Appendix C.1 | `short_checks/both_planes.csv`, `short_checks/cnn_angles.csv`, `short_checks/cnn_epochs.csv` | Six CNN rows, consecutive update cosines, marked comparisons and segment lengths in 615 matched epochs |
| Sections 5.4–5.5 and Appendix D.2 | `short_checks/game_scans.csv` | Two-update and longer segments, ranking by plotted drawdown, residual condition and cycle bound for the five game runs |
| Section 5.3, Duration and sampling | `refit_pc23.csv` | PC2–PC3 fitted again to updates 0, 2, …, 98 in each of the 205 matched plain SGD epochs at rate 0.01 |
| Table 2 | `tables/paired.tex` | Both planes in the same epochs, with at least one or two marked checkpoints required, by training period |
| Table 3 | `tables/projection.tex` | Residual, endpoint and peak conditions in training order, the cycle bound and persistence on weight distances at 95% explained variance |
| Table 4 | `tables/fixed_times.tex`, `fixed_times.csv` | Weight returns at the same update indices across three matched runs, with each PC2–PC3 plot in turn supplying the times |
| Table 5 | `tables/segment_choices.tex`, `segment_choices.csv` | Measured and certified epochs for four choices of qualifying segments in matched plain SGD at rate 0.01 |
| Sections 5.5–5.6 | `additional_summary.txt` | Segment spans, counts, the two bounds on the same vertices and the minimum over all 40,320 orders of eight vertices |
| Figures 1, 2 and A.1 | `figures/projections.pdf`, `figures/matched.pdf`, `figures/octagon.pdf` | Projection examples, the matched pair and the eight-point construction |
| Table C.1 | [Run and simulation settings](src/README.md#figures-and-table-rows) | Compiled from the training records and protocols |
| Table C.2 | `measurements/time_scale_rows.txt` | Returns under subsampling |
| Table C.3, Section 5.2 | `tables/momentum_periods.tex`, `momentum_summary.txt`, `momentum_epochs.csv` | Weight returns in all 1,000 epochs of the runs with momentum |
| Table D.1 | `tables/by_seed.tex` | Certificates and measured returns by seed |
| [Appendix D.1](src/comparisons/README.md#loop-selection-in-appendix-d1) | `loop_selection.csv` | Exploratory comparison of the strongest loop with any retained PC2–PC3 loop across 410 matched plain SGD and control epochs |
| Table D.2 | `tables/selections.tex` | Peak condition on qualifying, ranked, two-update and exhaustive segments |
| Table E.1 | `tables/games.tex` | Five adversarial game runs |
| Endpoint analysis | `endpoint_summary.txt`, `observations.csv` | Worked example, duration and checks with several marked checkpoints, thresholds, cycle medians and classifier loop counts |
| Plot and segment measurements | `residual_threshold.csv`, `measurements/` | 1,399 plots and 45,176 qualifying segments |
| Checkpoint and cycle comparisons | `plot_results.csv` | 820 CNN epochs in three projections and five game runs |

The same 2,465 plots occur in `observations.csv` and `plot_results.csv`. Match them by group, seed, epoch and plane. The program checks 158 rows across 25 table files, including supporting exports, and five PDF/PNG figure pairs. Three of these figures appear in the paper.

## Study design and retained records

The article includes the proof assigning distinct segments to different loops in Appendix B. The [planned comparisons](src/README.md#planned-questions-and-outcomes) and [sensitivity results](src/README.md#sensitivity-of-the-planned-comparison) are in the package README. The study plans are kept as recorded. The plan for the control calls the residual and peak conditions tests.

The matched study planned PC1–PC2, and its PC2–PC3 comparison is exploratory. The plan for the control covered both planes. The [short-segment and update-direction checks](src/comparisons/README.md#game-scans-and-update-directions) are exploratory. Five seed pairs contribute 105 epochs per group in epochs 55–75 and 100 in epochs 91–110. The higher-rate control was planned after those two groups had been analysed and before its own training. The endpoint condition, the comparisons by number of marked checkpoints, the comparisons at fixed update times, the segment choices, the cycle analysis and the analysis of all 200 epochs with momentum are exploratory.

The package includes training logs and step Gram matrices for all 12 ResNet-18 runs. These matrices recover distances between epoch ends. We retained weights separately at epochs 1, 50, 100, 150 and 200. They lack the batch-normalisation statistics needed to reproduce the original predictions. See the [training guide](src/TRAINING.md#requesting-weights) for the full retention statement.
