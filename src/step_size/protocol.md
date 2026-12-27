# Plain SGD at a matched effective step size
Local plan recorded before the new runs, on 27 December 2026. No public registration. The design follows inspection of the earlier plain and momentum runs, so this is a planned control for an exploratory comparison.

**Question.** At learning rate 0.01, momentum 0.90 gives an effective step size of 0.01/(1-0.90)=0.10. The matched plain runs used 0.01. Does the contrast between the two conditions survive when plain SGD uses 0.10?

**Runs.** Five CIFAR-10 SmallCNNs, seeds 221401 to 221405. Momentum 0, initial rate 0.10, cosine decay to zero over 200 epochs. Everything else as in the two earlier conditions: initial weights, image order, crops, flips, batch 512, FP32, no weight decay. Check the hashes of the initial weights, order and augmentation against the earlier runs. One seed is one replication unit. Epochs are not independent.

**Windows.** Epochs 55-75 and 91-110, each with the preceding end and all 98 updates (99 states). Refit unwhitened PCA in each window. Definitions, strongest loop, qualifying segments and the tolerance 1e-6 as in the paper.

**Primary outcomes, per seed out of 41 epochs.**
1. Epochs in which the weights return on some segment (largest drawdown above 1e-6). Also report the count above 1%.
2. Epochs with a PC1-PC2 loop, and among them those with no weight return on any segment.

**Reading, fixed now.**
- Returns survive the change of step size if every seed has a weight return in at least 37 of 41 epochs.
- Step size alone removes them if every seed has a weight return in at most 4 of 41 epochs.
- Any other pattern is mixed. Report it as such and draw neither conclusion.
- The sentence "in the matched runs, loops in the leading plane appeared only where the weights returned" fails if any PC1-PC2 loop occurs in an epoch with no weight return.

**Secondary outcomes.** PC2-PC3 loops, their bounds and weight returns on qualifying segments. Residual and peak tests. The residual test in the leading components that first explain 95% of variance. Mean cosine between consecutive updates. Median death scale over plot diameter. Final test accuracy and training loss.

**Rules.** Keep all seeds whatever their accuracy. A run with nonfinite values is recorded as failed and is not replaced or rerun at another rate. No change of thresholds after seeing outcomes. Seed 919101 is for the preflight only and is never analysed.
