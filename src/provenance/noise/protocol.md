# Control protocol for checkpoint returns

Written on 20 December 2026, before generating the two Gaussian controls. See the adjacent UTC timestamp and digest. This local record is not a public registration. The five original CNN results, the short exploratory toy calculations described in the revision notes, and the ten within-epoch permutations per CNN were already known. This comparison is descriptive, conditional on the observed CNN step profiles.

## Primary comparison

Report counts of positive-length degree-one Vietoris–Rips bars and the largest bound B at ten saves per epoch. Also report the unrestricted direct maximum, largest death divided by largest consecutive step, and peak of a qualifying segment of the leading bar divided by sampled diameter. Count zero bars as B = 0 and leave death and qualifying peak undefined for empty diagrams. Choose the largest bound, breaking ties by smaller birth, then the lexicographically first qualifying start/end. The peak is the maximum distance from that start up to the end. Use observed saves 1 through 2000 for every analysis, F2 coefficients and double precision. Calculate medians and full ranges within each family across paths, with individual rows and profile-specific summaries available. Compare the observed values with these distributions, including overlap and counts of nonempty diagrams. No significance test, threshold for declaring specificity, or post hoc model selection. A discrepancy concerns only the specified processes. Similarity cannot identify the generating process.

## Simulations

For CNN seeds 171301 through 171305 use four replicates per profile, 20 paired realizations per process. Start both processes at the origin in 500 dimensions. Match the 200 epochs, 98 updates per epoch, learning rates eta_e = 0.005 (1 + cos(pi e / 200)) for e = 0,...,199 and slots round(98 j / 10) for j = 1,...,10. Let L be the observed Euclidean CNN distance between successive saves in a block of m updates, including initialization for the first block only. Use shared independent standard normal vectors Z per update across the two processes, generated in update-major order by NumPy default_rng(SeedSequence([20261220, CNN seed, replicate])) for replicate 0,1,2,3. The walk has curvature h = 0. The second process uses the quadratic h ||x||^2 / 2 with h = 1 and starts at its minimum. At each update use

    x <- (1 - eta_e h) x + eta_e sigma Z
    sigma = L / (eta_e sqrt(500 m)).

This calibrates the root mean squared norm of each block's accumulated *undamped* innovation to L. It matches the full profile in expectation for squared displacement of the walk. The drift changes actual displacements in the quadratic. The schedule cancels from the calibrated innovation but sets the strength of contraction. Report realized median step lengths as a check. Neither the dimension nor the covariance of the weights is matched. No tuning after seeing the simulated outcomes.

## Previously examined order check

Reconstruct the increment Gram matrix from squared distances including initialization. For each CNN draw ten permutations in sequence with default_rng(CNN seed + 12345). In each permutation shuffle the within-epoch increments independently in the 0-based columns [0,1,3,4,5,6,8] and then [2,7] using Generator.permuted on axis 1. Keep the last, partial-batch block fixed. Reconstruct new paths by summing the reordered increments. Verify preservation of epoch ends, the multiset of step lengths and update counts per slot. Report bars, bound and direct maximum and compare with the source run. This is an exploratory perturbation of the path, not a permutation test or a reordering of the original points. Count equality within 1e-8 percentage points.
