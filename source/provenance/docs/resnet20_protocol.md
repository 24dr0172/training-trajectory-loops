# ResNet-20 prospective check | 19 December 2026

Local design fixed before training, following the exploratory ResNet-18 analysis. This is a descriptive replication on three seeds, with no population accuracy claim.

**Question.** Does a loop in the first two principal components of the weights promise more recovery than any original sampled interval achieves, consistently from one to ten observations per epoch?

**Runs.** CIFAR-10 training set, unchanged labels, standard 6n+2 CIFAR ResNet-20 with 16/32/64 channels, three basic blocks per stage and option A shortcuts. Seeds 19001, 19002, 19003. AdamW, initial rate 0.001, cosine decay over 200 epochs, weight decay 0.01 and batches of 500 (100 updates per epoch, every image once). Random zero-padded crops and horizontal flips. Keep all seeds and the full training window. Resume a technical interruption from saved state or repeat the same seed. No selection by training outcome or accuracy.

**Observations.** After every tenth update, save the FP32 trainable parameters, with batch-normalization buffers kept separately. Use within-epoch slots 10, 5/10, 2/4/6/8/10 and 1 through 10 respectively. Keep the epoch end, omit initialization. Refit centred unwhitened PCA on each record. The main plane is PC1–PC2. PC2–PC3 is secondary and cannot rescue a failed primary result.

**Decision.** For Euclidean distances, compute Vietoris–Rips H1 over F2. Let q be the largest death/birth ratio for a positive-birth bar, default 1. For each space search all i < k with A = max D(i,j) over i ≤ j ≤ k positive. Best recovery is the maximum of 1 − D(i,k)/A. Flag a projected guarantee if G = 1 − 1/q_plot − best_original exceeds 0.000001 (roundoff tolerance in fractional units). Report G in percentage points, both bar counts and ratios, variance captured and both recoveries. Compare directly with best_plot − best_original. Also mark projected bars with an empty original diagram, a stronger statement about the sampled topology. A gap alone cannot match loops. No plotted bar means no flag.

**Success.** A seed passes if the primary plane flags at all four rates. Three passes give full replication, one or two give partial replication and zero means failure to reproduce a consistent gap. Report all outcomes including nulls. Record whether the ten-per-epoch primary plane has a loop separately. A missing run or failed control leaves the test incomplete.

**Controls before scoring.** Use code/resnet20_controls.py. In cyclic order on a unit octagon give the first and last vertices heights +1.7 and −1.7, with zero elsewhere. This designed positive must have one projected bar, zero original bars and a flag. The negative uses exactly those two PCA scores as the input plus a zero third coordinate. It must have one bar in both spaces and no flag. These are selected numerical checks of the pipeline, not training runs or estimates of classifier sensitivity.
