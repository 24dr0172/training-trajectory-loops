# CIFAR-10 follow-up

The local study instructions and seed program were recorded before the five additional runs. This was a local design record. No public registration is claimed. The historical CNN with SGD (seed 171202) was selected after examining four earlier classifier histories. It is excluded from the five-seed summary. The minimum-distance comparison was also chosen after inspection.

- Use the same CIFAR-10 CNN, plain SGD at 0.01, cosine decay, batch size 512, 200 epochs and the ten scheduled saves in each epoch.
- Use seeds 171301, 171302, 171303, 171304 and 171305. Each seed is one run. The four sampling rates reuse the same weights.
- Keep slots 10 alone, 5 and 10, the even slots or all ten per epoch. Exclude initialisation. Exclude additional within-epoch windows from these comparisons.
- On each grid compute the largest value of 1 minus birth divided by death among positive-length degree-one bars in Euclidean weight distances. Use zero when there are no bars.
- Report the primary difference between ten and one saves per epoch in percentage points for every seed, and its median over the five seeds.
- Secondary measures include bounds at two and five saves, direct maximum relative drawdowns, counts and the strongest bar's death divided by the diameter.

The supplied outcome script defines the comparison independently of the paper. The local checksum of the design instructions (LAPTOP_STEPS.md) was f986725d5f927e7c851f95a27688308445ab8329cb619b4b59ef4fc5f59f266f. The four code hashes in pre-training.sha256 use package-relative paths. The JSON and NumPy records contain software information, epoch order and augmentation digests, losses and step lengths. Time and device fields describe the machine used. Timing is outside the analysis.
