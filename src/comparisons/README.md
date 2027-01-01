# Endpoint condition, segment comparisons and cycle bound

Both `python -B reproduce.py --paper-only` and `python -B reproduce.py` run these checks. They use recorded classifier distances and game parameters. The release includes the scripts and reference values. No separate analysis download, training, GPU, image datasets or manuscript files are required.

## Run individual checks

Activate the Python 3.12 environment described in the [setup instructions](../README.md#set-up-on-linux-x86-64). Run the commands from the extracted `trajectory_returns/` directory, beside `reproduce.py`. Use Python without optimisation so assertions remain enabled.

For just the endpoint condition, the comparison with two or more marked checkpoints and the two-update baseline, run

```bash
python -B comparisons/endpoint_checks.py .
```

The script reconstructs the PCA scores and strongest retained loops, computes the measurements and checks the shared results against [plot_results.csv](plot_results.csv). It compares the printed summary with [expected.txt](expected.txt) and stops on a discrepancy. The paper workflows save the summary in `work/paper/endpoint_summary.txt`.

To regenerate the per-plot CSVs, selected table rows and Figure 2 separately from a full paper run, use a fresh output directory. The following Bash commands write to `work/comparisons/`.

```bash
set -euo pipefail
mkdir -p work/comparisons/tables
python -B comparisons/endpoint_checks.py . --csv work/comparisons/observations.csv | tee work/comparisons/endpoint_summary.txt
python -B comparisons/cycle_checks.py . --tables work/comparisons/tables --csv work/comparisons/plot_results.csv
python -B comparisons/segment_checks.py . --tables work/comparisons/tables
python -B comparisons/short_scans.py . --output work/comparisons/short_checks
python -B comparisons/loop_selection.py . --csv work/comparisons/loop_selection.csv
python -B comparisons/momentum_checks.py . --output work/comparisons
python -B comparisons/paper_rows.py work/comparisons
python -B comparisons/additional_checks.py . --output work/comparisons | tee work/comparisons/additional_summary.txt
python -B comparisons/plot_matched.py . work/comparisons/matched.pdf --png work/comparisons/matched.png
```

The files `observations.csv` and `plot_results.csv` supply the rows for Tables 1, 2, 3 and D.1 in `tables/returns.tex`, `tables/paired.tex`, `tables/projection.tex` and `tables/by_seed.tex`. The additional checks generate Tables 4 and 5 directly from the saved distances. The segment checks generate Table D.2 in `tables/selections.tex`. The files `tables/matched.tex` and `tables/cycles.tex` give additional comparisons. Figure 2 shows the two peaks and shaded marked checkpoints in the matched pair. PDF bytes and floating-point values can vary slightly across systems.

After a paper workflow, these commands regenerate the four tables from the CSVs in `work/paper/` and the diagnostic summaries of the 45 whole runs and 17 sampling records. The final command checks all generated table and figure files in the [output guide](../README.md#figures-and-table-rows).

```bash
python -B comparisons/paper_rows.py work/paper
python -B comparisons/summaries.py work/paper/tables
python -B window_checks/check_outputs.py
```

## Game scans and update directions

The [short scans script](short_scans.py) writes four files under `work/paper/short_checks/`. The paper workflow checks all 629 records against the reference files below. The calculations are exploratory. No training is required.

| File | What to check |
|---|---|
| both_planes.csv | Six CNN rows in Table 1. The generated Table 1 in `tables/returns.tex` also includes the game row. Blank results mean no loop was retained. |
| cnn_angles.csv | Sections 5.2 and 5.6 and Appendix C.1. The median of the 19,885 pairwise cosines differs from the median of the 205 epoch means. Both are included. Each comparison with a marked checkpoint counts one triple of start, marked and end indices in PC2–PC3. Segments can overlap. |
| cnn_epochs.csv | The 615 underlying records across three groups. Each group has five seeds, with 41 epochs per seed. The seeds are the replication units. |
| game_scans.csv | Sections 5.4 and 5.5 and Appendix D.2. Each game has 401 ordered states. The ranking uses all 80,200 segments and breaks ties by start and end. The peak condition checks the selected segment at its plotted peak. The residual condition covers every marked checkpoint on qualifying segments. The cycle bound holds in every order and covers marked vertices on the cycle. |

The threshold for a measured or certified relative fall is strictly greater than 0.000001. A negative inner product describes a turn. A return requires the stronger inequality in Section 5.2. Update angles describe the observed paths and do not identify a causal effect of momentum.

[Game checks](short_checks/game_scans.csv) · [CNN summaries](short_checks/cnn_angles.csv) · [Per-epoch records](short_checks/cnn_epochs.csv) · [Both planes](short_checks/both_planes.csv)

None of the 1,995 two-update game segments showed a weight return. All 187 qualifying segments met the residual condition and lasted 214–331 updates. In each run the segment ranked first by plotted drawdown also met the peak condition. Ranking uses the training order. The cycle bound holds for every order.

## Loop selection in Appendix D.1

The exploratory check compares the strongest retained PC2–PC3 loop with all retained loops. Run it from the extracted `trajectory_returns/` directory.

```bash
python -B comparisons/loop_selection.py . --csv work/comparisons/loop_selection.csv
```

Both paper workflows run [loop_selection.py](loop_selection.py) and write `work/paper/loop_selection.csv`. The script fits PC2–PC3 to the 99 states of each matched epoch from the saved weight distances. It retains loops with 1 − b/d > 0.000001 and d − b > 0.000000001. Rank 1 has the largest 1 − b/d, with ties broken by smaller b. Each loop defines its own qualifying segments and marked checkpoints.

The [reference CSV](loop_selection.csv) has one row per loop, keyed by group, seed, epoch and rank. It lists birth, death and the counts of qualifying, measured and endpoint-certified segments. A measured return requires a fall relative to every marked checkpoint on the segment. The endpoint condition compares the endpoint weight distance with the smallest plotted distance to those checkpoints. Both require a fractional fall above 0.000001.

For each group, count distinct seed and epoch pairs with a positive `measured_segments` or `endpoint_segments` count, separately for each outcome. Use rank 1 for Table D.1 and all ranks for the sensitivity check. Each group has five seeds and 41 epochs per seed. A segment can qualify for more than one loop.

| Plain SGD | Retained loops | Measured, strongest | Measured, any | Endpoint, strongest | Endpoint, any |
|---|---:|---:|---:|---:|---:|
| Matched, rate 0.01 | 2,072 | 73 | 201 | 67 | 67 |
| Control, rate 0.10 | 253 | 0 | 1 | 0 | 0 |

The script compares all 2,325 rows with the reference CSV and verifies that the same 67 seed and epoch pairs meet the endpoint condition under both rules.

## Refitting PC2–PC3 after subsampling

The exploratory check in Section 5.3 keeps updates 0, 2, …, 98 in each of the 205 matched plain SGD epochs at rate 0.01. Table C.2 counts a weight return anywhere in the epoch. This check fits PCA again on the 50 retained states, selects the strongest PC2–PC3 loop and recomputes the qualifying segments and marked checkpoints.

Both paper workflows run [refit_pc23.py](refit_pc23.py) and save the per-epoch results to `work/paper/refit_pc23.csv`. To run just this check from the extracted `trajectory_returns/` directory, use

```bash
python -B comparisons/refit_pc23.py . --csv work/comparisons/refit_pc23.csv
```

The script checks every row against [refit_pc23.csv](refit_pc23.csv). Each row gives the seed and epoch, whether any weight return or loop was present, and counts of qualifying segments, measured returns relative to every marked checkpoint and returns certified by the endpoint condition. Count epochs with a positive segment count in the respective column. All 205 epochs had a weight return somewhere and a loop. In 62 epochs at least one qualifying segment showed a return relative to every marked checkpoint. The endpoint condition certified none.

## Momentum over all 200 epochs

Run `python -B comparisons/momentum_checks.py .` for the summary alone, or add `--output work/comparisons` to write the files below. Both paper workflows run this check and save its results in `work/paper/`. The script reads the distances in `momentum/all_epochs/`, compares the 41 matched epochs per seed and the mean losses with `momentum/records/`, and checks the summary against [momentum_expected.txt](momentum_expected.txt). The analysis is exploratory.

`tables/momentum_periods.tex` holds the rows of Table C.3. The [per-epoch records](momentum_epochs.csv) have these fields.

| Field | Meaning |
|---|---|
| `weight_return` | 1 if any segment in the epoch has a weight return |
| `largest_drawdown`, `span` | Largest weight drawdown in the epoch and the number of updates it spans |
| `scheduled_return` | 1 if the start of the epoch and the ten scheduled states alone show a return |
| `loops_12`, `loops_23` | Retained loops in PC1–PC2 and PC2–PC3 |
| `ratio_12`, `ratio_23` | Smallest residual distance divided by √(d² − b²) over all retained loops. The residual condition requires a value below one |
| `bound` | Guaranteed plotted drawdown of the strongest PC2–PC3 loop |
| `qualifying`, `qualifying_returns` | Qualifying segments of that loop, and those with a weight return |
| `marked_returns` | Qualifying segments with a return relative to at least one marked checkpoint |
| `smallest_excess` | Smallest relative excess of the final weight distance over the weight distance at the farthest marked checkpoint |
| `chance` | Probability that random segments of the same lengths include a weight return (Appendix D.2) |

## Matched update times and segment choices

Run `python -B comparisons/additional_checks.py .` for the summary of Sections 5.5 and 5.6 alone. Both paper workflows run this check and save the summary as `work/paper/additional_summary.txt`. They compare it with [additional_expected.txt](additional_expected.txt). The script recomputes all comparisons from the stored distances. These analyses are exploratory. Each matched group contributes 205 epochs from five seeds, with 41 epochs per seed.

**Table 4.** In `fixed_times.csv` each row identifies a seed, epoch, reference PC2–PC3 plot and minimum number of marked checkpoints. Three reference plots and two minima give 1,230 rows. The reference supplies both endpoints and all marked update numbers. Each run supplies its own weight distances at those times. The fields `plain_001`, `plain_010` and `momentum` count segments with a measured return relative to every reference checkpoint in the three runs. For a given reference and minimum, count rows with a positive value in each column to recover the epoch totals. The higher-rate control gives 64 epochs using the lower-rate reference and zero using its own. With two or more marked checkpoints the lower-rate reference gives 69, 0 and 0. The CSV includes the two other zero rows for the stricter comparison. The four displayed rows are in `tables/fixed_times.tex`.

**Table 5.** The file `segment_choices.csv` has one row per matched lower-rate seed, epoch and rule. The four displayed rules are `all`, `birth component`, `selected cycle` and `largest drawdown`. Two further rules, `multiple` and `61-67 updates`, check the text. Each row gives counts of segments in `eligible`, `measured` and `certified`. For each rule sum `eligible` to count segments and count positive rows in the other two fields to count epochs. Searching all qualifying segments gives 67 certified epochs, searching the selected cycle edges gives 19 and checking only the largest plotted drawdown gives four. The endpoint condition still covers every marked checkpoint on each segment, including those off the selected cycle. The output is `tables/segment_choices.tex`. Table D.2 uses the peak condition and different selection rules.

**Section 5.5.** For each of the three plain SGD groups the program compares Proposition 1 with persistence on weight distances on the same vertices at 95% explained variance. Differences of at most 0.000001 count as ties. In matched plain SGD the cycle bound is larger in 33 epochs, equal within tolerance in 77 and smaller in 95. Its largest gain occurs for seed 221404 in epoch 69. The bounds are 20.59% and 15.96%, using 17 and 28 distances respectively, excluding PCA. The minimum of the largest weight drawdown over all 40,320 orders of the eight vertices is 25.79%.

## How the plots are matched

Each of the two CSVs contains the same 2,465 plots, keyed by `group, seed, epoch, plane`. The four CNN groups each contribute 41 epochs per seed for five seeds, giving 820 epochs with three projections each. Five game runs contribute one plot each, with a blank epoch. The seeds are the replication units. See the [study guide](../GUIDE.md) for the plans and exploratory comparisons.

- `plain 0.01`, `momentum` and `plain 0.10` identify the matched plain runs, matched momentum runs and higher-rate controls. The label `unmatched 0.01` identifies the five plain runs with other seeds.
- The projections labelled `12`, `23` and `95` use PC1–PC2, PC2–PC3 and enough leading components to explain at least 95% of the variance, respectively. Each has its own strongest loop and set of qualifying segments Q.
- A qualifying segment starts at i, goes at least the death distance d away in the plot and ends at k within the birth distance b. A marked checkpoint is an intervening checkpoint at plotted distance at least d from i. A plot counts once per outcome when any qualifying segment meets the criterion. These segments can differ between outcomes.

## Reading observations.csv

The `loop` field identifies plots with a retained loop. Blank fields mean an outcome was inapplicable. `B_pct` is 100 × (1 − b/d). The following fields are binary. A positive result requires a fractional fall or guarantee greater than 0.000001.

| Field | Criterion on a qualifying segment |
|---|---|
| `residual` | Residual condition in Theorem 2, from the two scales and the endpoint separation in the discarded directions |
| `death` | Weight distance between the endpoints below d, isolating the effect of the measured plotted distances |
| `endpoint` | Weight distance between the endpoints below the smallest plotted distance from the start to a marked checkpoint |
| `peak` | Weight distance between the endpoints below the plotted peak |
| `ordinary` | Final weight distance below the weight peak on the segment |
| `some` | Final weight distance below its value at one or more marked checkpoints |
| `every` | Final weight distance below its value at every marked checkpoint |

Every distance is measured from i. The first seven data rows in [expected.txt](expected.txt) give the groups in Table 1. The control in PC2–PC3 has 130 epochs with a fall from the weight peak and none with a fall relative to any marked checkpoint.

The fields `qualifying_segments`, `peak_segments`, `endpoint_segments`, `every_segments` and `peak_without_every` count segments. Overlapping segments can describe the same movement. In matched plain PC2–PC3 plots the endpoint and peak conditions both certify 67 epochs. Of 3,219 segments that meet the measured comparison with every marked checkpoint, 678 meet the endpoint condition. The peak condition certifies a return relative to the plotted peak on 1,016 segments. On 132 of those the comparison fails at another marked checkpoint.

The fractions `best_endpoint` and `best_every` are the largest bound from the endpoint condition and measured fall relative to every marked checkpoint in a plot. The median best bound from the endpoint condition, 45.04%, uses only the 67 certified epochs. The `example` field identifies the first segment with multiple marked checkpoints that met the endpoint condition in seed, epoch, start and end order (Section 5.3). The `maxima_example` field gives the unique qualifying segment and both unrestricted maxima for the [planned comparison](../README.md#planned-questions-and-outcomes). Calculations use unrounded distances.

## Pairing, periods and duration

Table 2 pairs matched plain epochs by seed and epoch. Among the 166 epochs with loops in both planes, 142 have at least one qualifying segment with two or more marked checkpoints in each plane (`eligible_multiple`). Keeping these epochs fixed, the counts in PC1–PC2 and PC2–PC3 change from 134 and 55 with all qualifying segments to 47 and 51 when the successful segment must have at least two marked checkpoints (`every_multiple`). The 22 successes in both planes can involve different segments and marked checkpoints.

| Period | Eligible epochs | PC1–PC2 | PC2–PC3 | Both |
|---|---:|---:|---:|---:|
| 55–75 | 70 | 29 | 45 | 21 |
| 91–110 | 72 | 18 | 6 | 1 |

The period comparison is exploratory. Appendix D.1 returns to all 205 matched plain PC2–PC3 epochs. Without a minimum of two marked checkpoints, 63 of 105 early epochs and 10 of 100 late epochs met the measured criterion. The endpoint condition certified 58 and 9, respectively. Table D.1 reports the totals by seed. The endpoint condition certified 67 of 73 measured cases overall and 33 of 69 on segments with at least two marked checkpoints (`endpoint_multiple`).

The duration restriction is separate. The field `best_every_three` takes the maximum measured fall relative to every marked checkpoint over qualifying segments spanning at least three updates, assigning zero if none qualifies. All 73 measured cases still exceeded 1% under this restriction. Such a segment can have a single marked checkpoint.

## Segment checks

The field `endpoint_two` restricts the endpoint condition to qualifying segments spanning two updates. Each has one intervening checkpoint. The peak comparison in Appendix D.2 also considers segments outside Q. For every matched plain PC2–PC3 epoch, the largest peak bound over 97 two-update segments matched the largest over all 4,851 segments. The fields `peak_two` and `peak_all` are the unrounded maxima with zero where the condition does not hold. The fields `positive_two` and `positive_all` count certified segments.

Table D.2 also checks Q and the same number of segments ranked by plotted drawdown. The separate random comparison in Appendix D.2 matches segment lengths and counts falls from the weight peak. It does not check for a return relative to every marked checkpoint. The scripts retain checks on longer segments, cutoffs, component restrictions and alternative cycle representatives as supporting diagnostics.

## What the cycle bound measures

The file `plot_results.csv` reports fractional magnitudes for `ordinary`, `some`, `every`, `residual` and `peak_bound`. Its `at_peak` field measures the fall relative to the first checkpoint at the plotted peak. Empty `b` and `d` fields mean no retained loop. The field `pairs` counts qualifying segments.

- For the game, `uniform_residual` uses the largest residual to give a common guarantee on every qualifying segment. The fields `worst_every` and `worst_ordinary` give the smallest measured falls across segments per run.
- The field `gamma` gives the cycle bound in Proposition 1. The script checks cycle selection, the bound on all eligible triples and a witness in training order. The bound covers marked checkpoints on the cycle in every order. The field `subset_PH` uses persistence on weight distances on the same vertices and can identify a different qualifying segment. The script also checks persistence on weight distances on all checkpoints at the 95% setting where a projected loop exists.
- In Table 3 the numbers in parentheses are per-epoch medians of `pairs` for the three conditions in training order, `queries` for the cycle bound and `subset_pairs` for persistence on weight distances on the cycle vertices. They count distinct weight distances after projection. They exclude the full matrix used to fit PCA and all validation queries. The counts do not measure runtime.
- The field `cycle_reference` in `observations.csv` copies each relevant `gamma` after checking it against a fresh computation. Median cycle bounds at 95% explained variance use all 205 epochs in each group, including zeros. They are 6.38% for the control and 17.21% for matched plain SGD.
- Additional fields ending in `_reuse` use known weight distances as lower bounds for peaks with the same start. They concern falls from the weight peak.

## Matching the control segments across projections

For Section 5.5, `cycle_checks.py` compares tuples of seed, epoch, start and end. None of the 1,267 qualifying PC2–PC3 segments in the control had the same tuple as any of the 324 qualifying segments at 95% explained variance. The check uses individual segments before aggregating by plot. All 168 control epochs with a positive cycle bound in the 95% projection were among the 170 certified by persistence on weight distances on the same vertices. Both comparisons are exploratory.

## Residual ratios and the classifier count

The field `residual_ratio` in `observations.csv` divides the smallest residual in Q by √(d² − b²) for the strongest retained loop. A ratio below one certifies a weight return relative to every marked checkpoint on a qualifying segment. The ratios in Section 5.4 range from 1.32 to 6.22 for matched plain SGD and 2.71 to 3.28 with momentum in PC2–PC3, and from 0.04 to 0.33 in the game’s PC1–PC2 plots.

The endpoint script counts all retained planar classifier loops using the 1,394 non-game rows of [residual_threshold.csv](../analysis/residual_threshold.csv) and the two planar views of 205 control epochs in `step_size/expected/plain_0.10.csv` in the research ZIP. These include whole runs and single epochs. Of 1,804 plots, 1,283 contained 5,824 retained loops. The paper workflows rerun `analysis/recalculate.py` and `step_size/verify.py` to check each loop on its own qualifying segments.
