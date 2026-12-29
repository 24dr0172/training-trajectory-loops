# Checkpoint, segment and cycle comparisons

The [main workflow](../README.md) runs these scripts as part of both `python -B reproduce.py --paper-only` and `python -B reproduce.py`. The scripts use saved distances and recorded game parameters. They require no training, GPU, image datasets or manuscript files.

## Run individual checks

Activate the Python 3.12 environment described in the [setup instructions](../README.md#set-up-on-linux-x86-64). Run these commands from the extracted `trajectory_returns/` directory, beside `reproduce.py`. The dot after each script name refers to this directory. These examples write separate outputs under `work/comparisons/`.

```bash
mkdir -p work/comparisons
python -B comparisons/segment_checks.py . --tables work/comparisons
python -B comparisons/cycle_checks.py . --tables work/comparisons --csv work/comparisons/plot_results.csv
python -B comparisons/plot_matched.py . work/comparisons/matched.pdf --png work/comparisons/matched.png
```

The first two commands check the numerical results and stop on a failed assertion. They export the rows of Tables 1, 2 and 4 as `matched.tex`, `selections.tex` and `cycles.tex`. The CSV has 2,465 records. Compare it with [the reference CSV](plot_results.csv). The third command recreates Figure 2, including the two peaks and the shaded marked checkpoints. PDF bytes and floating-point values can vary slightly across systems.

After a paper run has produced `paths.tex`, `rates.tex` and `cnn.tex`, the following command regenerates Tables D.1 and D.2 from the 45 run records and 17 sampling records in that directory.

```bash
python -B comparisons/summaries.py work/paper/tables
```

## What the cycle check measures

The 820 CNN epochs have three plots each. Five game runs contribute one plot each. `group`, `seed`, `epoch` and `plane` identify the plot. The values 12, 23 and 95 name the first two components, the second and third components, and enough leading components to explain at least 95% of the variance. The CSV stores fractions. Empty bar fields mean no retained loop. A blank field elsewhere means the check was inapplicable or omitted.

* The strongest retained loop has birth `b` and death `d`. The field `pairs` counts its qualifying segments. For each such segment, the marked checkpoints are the intervening ones at least d from its start in the plot.
* `ordinary` measures the largest drawdown from the weights’ own peak on a qualifying segment. The fields `some`, `at_peak` and `every` compare the endpoint with at least one marked checkpoint, the first plotted maximiser, and all marked checkpoints, respectively. Each field reports the best result over qualifying segments. The ordinary, some and every counts for the control in PC2–PC3 are 130, 0 and 0 epochs.
* `residual` and `peak_test` give the strongest guarantees over qualifying segments. In the game `uniform_residual` uses the largest residual, giving a common bound for all qualifying segments. The fields `worst_every` and `worst_ordinary` give the smallest measured falls across segments in each game run.
* `gamma` is the bound of Proposition 1. The script checks the cycle selection assumptions, the bound on all eligible triples, and the existence of a witness in training order. `subset_PH` measures the strongest guarantee from persistence on weight distances among those same vertices. The latter can concern a different cycle. The script also checks weight persistence on all checkpoints at the 95% setting, where a projected loop exists.
* Table 4 counts values above 0.000001. The parenthesised counts are per-epoch medians of `pairs` for the first two tests, `queries` for the cycle bound and `subset_pairs` for weight persistence on the cycle vertices. We count distinct weight pairs after projection, excluding the independent validation steps. These counts do not measure runtime.
* The columns ending in `_reuse` use already measured distances as lower bounds for peaks with the same starting checkpoint, as in Appendix C.3. They refer to ordinary returns.

## Matching the control segments across projections

For Section 5.5, `cycle_checks.py` builds sets of tuples containing the seed, epoch, start and end for the strongest PC2–PC3 loop and the strongest loop in the projection retaining 95% of the variance. The 1,267 and 324 qualifying pairs have zero identical tuples. A partial overlap in time does not count as a match. The script checks this before aggregating the results, since the CSV alone does not store individual endpoints. It also verifies that all 168 control epochs with a positive cycle guarantee in the 95% projection have a positive weight-persistence guarantee on the same vertices. These comparisons are exploratory.

## Segment checks

`segment_checks.py` recomputes Tables 1 and 2 and these counts from the stored distances. It stops if one of them differs from the paper.

| Check | Place in the paper |
|---|---|
| Measured returns on qualifying PC2–PC3 segments relative to some and every marked checkpoint | Table 1 and Section 5.2 |
| Planned PC1–PC2 comparison, 156 of 166 epochs | Section 5.2 |
| Peak test, 64 and 43 of 66 epochs, 49 of 68 epochs, median 45.04% | Section 5.2 and Appendix D |
| Qualifying, ranked, two-update and exhaustive peak tests and the five paired differences | Section 5.4 and Appendix D |
| Two-update and exhaustive maxima agree in 205 of 205 matched epochs and 204 of 205 epochs in the first five runs | Section 5.4 and Appendix D |
| Longer segments, 41 and 5 epochs, and 64 of 66 on two updates | Section 5.3 |
| One representative cycle, 21 and 22 epochs | Section 5.4, Appendix F |
| Both bounds within reach, 125 and 122 of 131 epochs | Section 5.5 |
| Smallest residual over the threshold, 1.32–6.22 and 2.71–3.28 | Section 5.7 |
| The two counts at the 1% cutoff, 159 and 161 epochs | Appendix F |

For each epoch, the two-update rule checks all 97 pairs of states two updates apart. It uses the recorded order alone to select the pairs. The script compares the largest guarantees before rounding, assigning zero when the peak test is inconclusive. In the matched runs the two-update and exhaustive searches both certified 67 epochs. In the first five runs both certified 70 epochs and agreed on the largest guarantee in 69 of those 70. The qualifying segments certified 68 epochs in the first five runs.
