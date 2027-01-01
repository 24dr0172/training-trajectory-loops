# Reading the study records

The seven design records document the information available when each study was planned. The plans were recorded locally without public registration. The [planned comparisons and outcomes](README.md#planned-questions-and-outcomes) and [sensitivity tables](README.md#sensitivity-of-the-planned-comparison) accompany the [reproduction commands](README.md) and [training instructions](TRAINING.md). Table C.1 gives the settings for each group.

The paper calls the five plain SGD runs with seeds 171301–171305 *unmatched* and those with seeds 221401–221405 *matched*. The plans and some file names use older labels, listed below.

## Identify the sample first

| File or folder | Meaning of the recorded labels |
|---|---|
| `tables/supervised_grid.csv` | `archive` identifies the four pilot runs. Here `followup` means the five unmatched plain SGD CNNs. |
| `tables/intervals.csv` | `exploratory` identifies the 42 runs with one checkpoint per epoch. `resnet20` identifies the three AdamW runs. |
| `followup/` | The 28-run study includes the matched plain SGD runs, ten constant-rate CNN pairs and three constant-rate ResNet-20s. |
| `momentum/expected/` | `original` means the unmatched plain SGD runs. `plain` means the matched plain SGD runs. `cos90` means their partners with momentum 0.90 and cosine decay. |
| `momentum/all_epochs/` | Weight distances between all 99 states of each of the 200 epochs in the five `cos90` runs. |
| `provenance/`, study plans | “Cohort 1” means the unmatched plain SGD runs and “cohort 2” the matched ones. “Residual test” and “peak test” mean the residual and peak conditions. |
| `step_size/` | `plain10` in the training records and `plain_0.10` in the results mean plain SGD at learning rate 0.10. `plain_0.01` means the matched plain SGD runs, `momentum_0.01` the matched momentum runs and `unmatched_0.01` the unmatched plain SGD runs. |
| `window_checks/` | Window, prediction and drawdown checks. In the segment checks, `original` and `followup` mean the unmatched and matched plain SGD runs. |
| `comparisons/plot_results.csv` | Reference values for the marked checkpoints, cycle bounds and persistence on weight distances. The four CNN groups each have 205 epochs. |
| `comparisons/expected.txt` | Expected summary of the [endpoint condition and comparisons with marked checkpoints](comparisons/README.md). The generated per-plot records are in `work/paper/observations.csv`. |
| `expected/` within a study | Saved reference values for comparisons with generated outputs. |

## Read the window counts

Choose the retained bar with the largest lower bound, breaking ties by smaller birth. The paper retains bounds above 0.000001 and also requires death minus birth above 0.000000001 for the control and the checkpoint and cycle comparisons. The lower bound is one minus birth divided by death. For positive births this selects the largest death-to-birth ratio. When no bar is retained, the bound is zero and there is no qualifying segment. For a retained bar, Q contains the segments whose plotted endpoint distance is at most the birth distance and whose plotted peak reaches at least the death distance.

**Marked checkpoints in Section 5.** On each qualifying segment, the marked checkpoints are the intervening checkpoints at least the death distance from its start in the plot. A measured weight return relative to every marked checkpoint requires the final weight distance to be smaller than the weight distance at each such checkpoint, all measured from the same start. The endpoint condition compares the same final weight distance with the smallest plotted distance to a marked checkpoint. Both comparisons use a relative fall above 0.000001. The peak condition can certify a return relative to the plotted peak. A positive weight drawdown can occur much later and need not imply a return relative to any marked checkpoint.

**Planned comparison.** A shortfall occurs when no qualifying segment reaches the plotted bound in weight space within tolerance. Using the notation of the [table of planned comparisons](README.md#reading-the-planned-comparisons), the recorded gaps are G = B − W and H = P − W. The two maxima W and P range over the whole window. The tolerance is 0.000001 in fractional units (0.0001 percentage points). Since G ≤ H, a shortfall missed when comparing maxima also meets the recorded condition that both gaps are at most the tolerance.

| Field | Meaning |
|---|---|
| `tables/per_update.csv` | In the unmatched runs, `all_below` indicates a shortfall. `missed_G` adds the condition on G. `missed_both` adds the condition on H and gives the missed count for these runs. |
| `bar`, `short`, `miss` in the `momentum/` files | A retained bar, a shortfall, and a shortfall missed when comparing maxima, respectively. |
| `bar1`, `short1`, `miss1` | Keep bars with death at least 1% of the projected diameter and select the bar again. |
| `miss_peak1` | Also restrict each maximum to peaks of at least 1% of the diameter in its own space. |
| `component`, `cycle`, `reverse` | Shortfalls after restricting qualifying edges to the connected component containing the birth edge or to a representative cycle under either tie order. |

Each recorded CNN epoch spans 98 updates. The 99 states start with the preceding epoch’s final checkpoint. The four window controls use the observed step lengths. Independent directions give the first control. The second uses the mean cosine between consecutive updates as a correlation parameter. The third also reduces the dimension using the effective rank of the update Gram matrix. The fourth shuffles the observed updates. Each window has 20 replicates per control.

## Seven design records

### Unmatched plain SGD runs

The [design summary](provenance/supervised/design.md) describes five runs with seeds 171301–171305. The primary comparison is the median within-run change in the bound from one to ten checkpoints per epoch. The other grids use two and five checkpoints per epoch. The analysis of all updates within selected epochs in these runs was exploratory. “New seeds” in the recorded script means these five seeds. “Saves” means checkpoints.

Seed 171202 is the CNN pilot and is excluded from that median. The distance cutoffs in the pilot check were chosen after examining the data. The design summary identifies the local planning document. The distributed [pre-training checksums](provenance/supervised/pre-training.sha256) cover four source files and are relative to the package root. The critical-edge calculation in `training/dense/window_geometry.py` is a diagnostic. Use the conditions on both endpoint and peak distances for Q.

### AdamW ResNet-20

The [protocol](provenance/docs/resnet20_protocol.md) covers seeds 19001–19003. “Best recovery” means maximum relative drawdown. The primary criterion requires G above tolerance in PC1–PC2 at all four sampling rates. PC2–PC3 is secondary. The [dated controls](provenance/code/resnet20_controls.py) specify synthetic checks with expected positive and nonpositive G. The analysis in `code/resnet20.py` runs the checks.

### Gaussian controls

The [protocol](provenance/noise/protocol.md) records that the CNN results, preliminary simulations and shuffles were known when the Gaussian controls were planned. Appendix E.2 describes the comparisons. The walk and contracting process share a Gaussian draw at each update. Different updates have independent draws. The walk matches the observed squared displacement in expectation for each block. Contraction changes that displacement.

“Direct maximum” covers all segments. For the selected bar, use the earliest qualifying start and then the earliest end. Compare medians and ranges within each family. The within-epoch shuffle is exploratory. It permutes increments within groups of equal update count and fixes the last block with the partial batch. The short-segment and projection checks are also exploratory.

### The 28-run study

The [protocol](followup/protocol.md) specifies three groups. Seed 919101 checks that the training code runs and is excluded from the results. The study checks positive and negative examples for G and an empty diagram before scoring runs.

* Five CNNs with cosine decay are the matched plain SGD runs. Each seed contributes 41 windows, each containing the preceding checkpoint and 98 updates. The primary outcome counts missed shortfalls per seed. This planned analysis uses the matched runs alone. The counts that pool them with the unmatched runs are descriptive. Windows within a run are dependent.
* Ten CNN pairs use a constant rate of 0.03. The primary count is the number of seeds with G above tolerance at momentum 0.99. Pair outcomes distinguish both settings, 0.99 alone, 0.90 alone and neither. Changes in G and H subtract the value at 0.90 from the value at 0.99. A pair is the unit of comparison. The stricter descriptive criterion also requires a largest weight drawdown at most 0.000001 and a largest plotted drawdown of at least 0.64. The latter cutoff came from a pilot and was fixed before training these pairs. These differences alone cannot establish a mechanism.
* Three ResNet-20s at momentum 0.99 use the same constant rate and are analysed separately. Both constant-rate groups use 200 epoch ends.

In the study report, “full” can denote weight space. “In common” counts the same seed and epoch as a shortfall in the full window. A deficit is the projected bound minus the maximum drawdown in weight space over Q. Restricting Q to the birth edge’s component changes the candidate set. Selecting a maximiser separately in each space can change the segment. The prediction check measures output distances on fixed training steps.

### Matched momentum runs

The [matched plan](momentum/protocol.md) was recorded after analysing both groups of plain SGD runs and the distance cutoffs. Seeds 221401–221405 use the initialisation, minibatches and augmentation of the matched plain SGD runs. Momentum is 0.90. The primary outcome counts missed shortfalls per seed on the same 41 windows. Coverage counts windows with a bar. The death cutoff, explained variance, component and cycle analyses are secondary.

The planned comparison uses the leading PCA plane. That plane showed no loops with momentum, which led us to PC2–PC3. The perpendicular paths in Section 5.2, the sampling checks in Table C.2 and the comparisons between the two recorded periods are exploratory. The windows themselves were chosen before training. Each group has 105 observations from epochs 55–75 and 100 from epochs 91–110. The five seeds are the replication units.

Table 1 reports both PCA planes for all three matched CNN groups. In PC1–PC2, none of the 205 momentum epochs had a retained loop. At rate 0.10, 34 plain SGD epochs had a retained loop and two had a measured return relative to every marked checkpoint. The plan for the control covered both planes. The [game scans, pooled update cosines and marked-checkpoint comparisons](comparisons/README.md#game-scans-and-update-directions) are exploratory. Table 2 pairs the matched plain epochs across planes by seed and epoch. Both planes have loops in 166 epochs and both allow a qualifying segment with at least two marked checkpoints in 142. The period split in Table 2 uses these same 142 epochs. Table D.1 uses all 205 matched plain epochs in PC2–PC3 and reports results by seed.

Table 3 compares the residual, endpoint and peak conditions in training order with the cycle bound and persistence on weight distances for every order at 95% explained variance. Table 4 holds update indices fixed across runs. Table 5 compares four choices of qualifying segments using the endpoint condition. Table D.2 compares four ways to select segments for the peak condition. The comparisons with marked checkpoints, the endpoint condition, the restriction to at least two marked checkpoints, the cycle bound, the fixed-time comparisons and the segment selection checks are exploratory. The [comparison guide](comparisons/README.md) gives the calculation for each outcome.

### Momentum over all 200 epochs

The [plan](momentum/all_epochs/protocol.md) covers the five matched momentum runs outside the two training periods. It was recorded after ten saved states per epoch had shown one return, in epoch 198 of seed 221404. The analysis is exploratory and adds no seeds.

The training runs saved every update in the 41 matched epochs and ten states in each other epoch. The script `replay.py` repeated the runs from initialisation with the same code, data order, hardware and software. It stops unless every saved weight vector and all 98 batch losses of each epoch agree bit for bit, along with the final parameters and momentum buffers. The file `replay.log` records the completed run of all five seeds. A first run had stopped in its first seed at an indexing error in a diagnostic check. Correcting it changed neither the training nor the scan for returns, and that run contributes no data. Repeating the replay needs the raw weight histories, which are not in this package (see [requesting weights](TRAINING.md#requesting-weights)).

Each `cos90_*.npz` file covers one seed. `distances` has one row per epoch with the 4,851 distances between its 99 states, in the upper-triangle order of SciPy’s `squareform`. State 0 is the final state of the preceding epoch, or the initial weights for epoch 1. `losses` holds the 98 batch losses of each epoch. `archive_matches` counts the saved weight vectors compared, with shared epoch boundaries counted twice. The columns of `witnesses` give the epoch, the start, peak and end of the segment with the largest weight drawdown, that drawdown, the number of segments with a return and the weight distances at the peak and the end.

The [comparison script](comparisons/README.md#momentum-over-all-200-epochs) reads these distances, checks the matched epochs against `momentum/records/` and generates Table C.3.

### Plain SGD at the matched step size

The [plan](step_size/protocol.md) was recorded after analysing the plain and momentum runs and before this training. At learning rate 0.01, momentum 0.90 has a nominal effective step size of 0.10. The control therefore trains plain SGD at rate 0.10 with seeds 221401–221405 and the initialisation, minibatches and augmentation of the other two groups. The primary outcomes are the epochs per seed with a weight return, out of 41, and the PC1–PC2 loops in epochs without one. The plan states in advance that returns survive the change of step size if every seed has at least 37 such epochs. PC2–PC3, the residual and peak conditions (called tests in the plan), the 95% variance rule and the update cosines are secondary outcomes. The [study outcomes](README.md#reading-the-planned-comparisons) include both primary criteria. The per-seed results are in `work/step_size/control_rows.txt` after a paper run.

The checksums in `frozen.sha256` cover the plan and the training code. Those in `analysis.sha256` cover `analyse.py` and `summarise.py`, recorded during the first run and before any epoch used in the analysis. Both scripts read the raw histories. `step_size/verify.py` applies the same functions to the stored distances and checks the control measurements. The [comparison scripts](comparisons/README.md) check the additional control analyses in Tables 1 and 3. The averaged updates, the comparison of loss returns, the 99% variance rule and the paths with perpendicular updates are exploratory. `panel_loss.npz` holds the loss on the fixed 2,000 test images after every update for the other two groups.

## Read the verification files

* [Transfer checks](window_checks/transfer_checks.txt) start with the deficits of the matched plain SGD runs in percentage points and the component restriction. The projected maximiser has larger drawdown in the plot than in weight space in all 10 shortfalls of the matched runs and all 14 of the unmatched runs.
* Each game row reports the distance ratio bound (Remark 3), the range of residual bounds (Theorem 2) using the exact residual distance for each qualifying segment, and the minimum observed drawdown in weight space, all in percent. The ResNet-20 lines compare the qualifying segment with the whole run.
* In the final three lines, “bars” counts windows with a bar. The next counts are positive bounds from the distance ratio and from the residual distance. The last count uses the separate check of one minus the endpoint distance in weight space divided by the projected peak, compared with the tolerance.
* [CPU checks](momentum/cpu-all.log) compare counts of correct predictions out of 10,000 with the GPU records. The [extraction log](momentum/extract.log) gives the seed, final logged test accuracy in percent and largest absolute difference between recorded and independently computed window distances.
