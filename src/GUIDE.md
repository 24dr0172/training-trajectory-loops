# Reading the study records

The five design records document the information available when each study was planned. The plans were recorded locally without public registration. Use the [reproduction commands](README.md) and [training instructions](TRAINING.md) for this package.

## Identify the sample first

| File or folder | Meaning of the recorded labels |
|---|---|
| `tables/supervised_grid.csv` | `archive` identifies the four pilot runs. Here `followup` means the five plain-SGD CNNs in cohort 1. |
| `tables/intervals.csv` | `earlier` identifies the 42 exploratory runs. `resnet20` identifies the three AdamW runs. |
| `followup/` | The 28-run study includes plain-SGD cohort 2, ten constant-rate CNN pairs and three constant-rate ResNet-20s. |
| `extension/expected/` | `original` means plain-SGD cohort 1. `plain` means plain-SGD cohort 2. `cos90` means momentum 0.90 with cosine decay, matched to cohort 2. |
| `revision/` | Window, prediction and drawdown checks. In the segment checks, `original` and `followup` mean cohorts 1 and 2 respectively. |
| `expected/` within a study | Saved reference values for comparisons with generated outputs. |

## Read the window counts

Choose the bar with the largest lower bound, breaking ties by smaller birth. The lower bound is one minus birth divided by death. For positive births this selects the largest death-to-birth ratio. An empty diagram gives a bound of zero and no qualifying set. Only interpret Q and its maximum when a bar exists.

G is the projected lower bound minus the maximum drawdown in weight space. H is the projected maximum minus the same maximum in weight space. Each maximum ranges over the whole window. The tolerance is 0.000001 in fractional units (0.0001 percentage points). Since G ≤ H, a shortfall missed when comparing maxima also meets the recorded condition that both gaps are at most the tolerance.

| Field | Meaning |
|---|---|
| `tables/per_update.csv` | In cohort 1, `all_below` indicates a shortfall. `missed_G` adds the condition on G. `missed_both` adds the condition on H and gives the paper’s missed count. |
| `bar`, `short`, `miss` in the extension files | A retained bar, a shortfall, and a shortfall missed when comparing maxima, respectively. |
| `bar1`, `short1`, `miss1` | Keep bars with death at least 1% of the projected diameter and select the bar again. |
| `miss_peak1` | Also restrict each maximum to peaks of at least 1% of the diameter in its own space. |
| `component`, `cycle`, `reverse` | Shortfalls after restricting qualifying edges to the connected component containing the birth edge or to a representative cycle under either tie order. |

The four window controls use the observed step lengths. Independent directions give the first control. The second uses the mean cosine between consecutive updates as a correlation parameter. The third also reduces the dimension using the effective rank of the update Gram matrix. The fourth shuffles the observed updates. Each window has 20 replicates per control.

## Five design records

### Plain SGD, cohort 1

The [design summary](provenance/supervised/design.md) describes five runs with seeds 171301–171305. The primary comparison is the median within-run change in the bound from one to ten checkpoints per epoch. The other grids use two and five checkpoints per epoch. “New seeds” in the recorded script means these five seeds. “Saves” means checkpoints.

Seed 171202 is the CNN pilot and is excluded from that median. The distance cutoffs in the pilot check were chosen after examining the data. The design summary identifies the local planning document. The distributed [pre-training checksums](provenance/supervised/pre-training.sha256) cover four source files and are relative to the package root. The critical-edge calculation in `training/dense/legacy_geometry.py` is a diagnostic. Use the conditions on both endpoint and peak distances for Q.

### AdamW ResNet-20

The [protocol](provenance/docs/resnet20_protocol.md) covers seeds 19001–19003. “Best recovery” means maximum relative drawdown. The primary criterion requires G above tolerance in PC1–PC2 at all four sampling rates. PC2–PC3 is secondary. The [dated controls](provenance/code/resnet20_controls.py) specify synthetic checks with expected positive and nonpositive G. The analysis in `code/resnet20.py` runs the checks.

### Gaussian controls

The [protocol](provenance/noise/protocol.md) records that the CNN results, preliminary simulations and shuffles were known when the Gaussian controls were planned. Appendix E.2 describes the comparisons. The walk and contracting process share a Gaussian draw at each update. Different updates have independent draws. The walk matches the observed squared displacement in expectation for each block. Contraction changes that displacement.

“Direct maximum” covers all segments. For the selected bar, use the earliest qualifying start and then the earliest end. Compare medians and ranges within each family. The within-epoch shuffle is exploratory. It permutes increments within groups of equal update count and fixes the last block with the partial batch. The short-segment and projection checks are also exploratory.

### The 28-run study

The [protocol](followup/protocol.md) specifies three groups. Seed 919101 checks that the training code runs and is excluded from the results. The study checks positive and negative examples for G and an empty diagram before scoring runs.

* Five plain-SGD CNNs with cosine decay form cohort 2. Each seed contributes 41 windows, each containing the preceding checkpoint and 98 updates. The primary outcome counts missed shortfalls per seed. This planned analysis uses cohort 2 alone. The combined plain-SGD counts are descriptive summaries calculated after the separate analyses. Windows within a run are dependent.
* Ten CNN pairs use a constant rate of 0.03. The primary count is the number of seeds with G above tolerance at momentum 0.99. Pair outcomes distinguish both settings, 0.99 alone, 0.90 alone and neither. Changes in G and H subtract the value at 0.90 from the value at 0.99. A pair is the unit of comparison. These differences alone cannot establish a mechanism.
* Three ResNet-20s at momentum 0.99 use the same constant rate and are analysed separately. Both constant-rate groups use 200 epoch ends.

In the study report, “full” can denote weight space. “In common” counts the same seed and epoch as a shortfall in the full window. A deficit is the projected bound minus the maximum drawdown in weight space over Q. Restricting Q to the birth edge’s component changes the candidate set. Selecting a maximiser separately in each space can change the segment. The prediction check measures output distances on fixed training steps.

### Matched momentum runs

The [matched plan](extension/protocol.md) was recorded after analysing the plain-SGD cohorts and distance cutoffs. Seeds 221401–221405 use the initialisation, minibatches and augmentation of cohort 2. Momentum is 0.90. The primary outcome counts missed shortfalls per seed on the same 41 windows. Coverage counts windows with a bar. The death cutoff, explained variance, component and cycle analyses are secondary.

The planned comparison uses the leading PCA plane. The PC2–PC3 comparison in Section 5.2 is retrospective. So are the update directions and the paths with perpendicular updates in Appendix C.4. Tables 1, D.6 and D.7 use the same five pairs of seeds and the same epochs. The 205 epochs per condition comprise 105 observations from epochs 55–75 and 100 from epochs 91–110. Table 2 compares the same 341 epochs with loops in both planes across the ten plain runs. This pooled comparison is exploratory. Table D.8 summarises the nine settings used in Figure 4.

## Read the verification files

* [Transfer checks](revision/transfer_checks.txt) start with cohort 2 deficits in percentage points and the component restriction. The projected maximiser has larger drawdown in the plot than in weight space in all 10 cohort 2 shortfalls and all 14 cohort 1 shortfalls.
* Each game row reports the distance ratio bound (Remark 3, field Prop5), the range of residual bounds (Theorem 2, field Prop6) using the exact residual distance for each qualifying pair, and the minimum observed drawdown in weight space, all in percent. The ResNet-20 lines compare the qualifying segment with the whole run.
* In the final three lines, “bars” counts windows with a bar. The next counts are positive bounds from the distance ratio and residual tests. The last count uses the separate check of one minus the endpoint distance in weight space divided by the projected peak, compared with the tolerance.
* [CPU checks](extension/cpu-all.log) compare counts of correct predictions out of 10,000 with the GPU records. The [extraction log](extension/extract.log) gives the seed, final logged test accuracy in percent and largest absolute difference between recorded and independently computed window distances.
