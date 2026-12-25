# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Shivam Singh, Annesha Sen and S. P. Tiwari

A loop in a PCA plot can make a network appear to move back towards earlier weights. This code measures how far the weights actually moved back over the same training steps.

**[Download the complete reproduction package (297 MB)](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.0.0/trajectory_returns_2026-12-25.zip)** · [SHA-256 checksum](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.0.0/trajectory_returns_2026-12-25.zip.sha256)

## Verify the download

Place both files in the same directory. On Linux, run `sha256sum -c trajectory_returns_2026-12-25.zip.sha256`.

For a complete file check, place [verify.py](checks/verify.py) beside the ZIP and its [checksum](checks/trajectory_returns_2026-12-25.zip.sha256). Run `python3 -B verify.py` to check the download, the file manifest and the study records.

The package includes code, saved numerical inputs, reference results and study protocols. Browse the [source directory](src/) or the [guide to study records](src/GUIDE.md). Use the complete package for reproduction. GitHub’s automatic source archives omit the numerical inputs.

## Reproduce the manuscript

Extract the research ZIP and open a terminal beside `reproduce.py`. On Linux x86-64 with Python 3.12, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -B reproduce.py --paper-only
```

This checks the archive manifest, computes residuals and projected peaks from the packaged arrays, checks all 989 plot records and uses saved results for the supporting comparisons. It requires no retraining, GPU, image datasets or LaTeX.

The four figures are in `work/paper/figures/`. The nine generated table files are in `work/paper/tables/`. Table 2 distinguishes a guaranteed return from an observed return and from a return that reaches the plotted bound. Figure 2 uses the same plots. The minimum residual distance and the maximum weight drawdown can belong to different segments.

For a complete numerical replay including the Gaussian paths and the game, run `python -B reproduce.py`. Use `python -B reproduce.py --revision-only` to recompute the window comparisons, matched controls and follow-up analyses with saved threshold results. See the [reproduction guide](src/README.md) for the figure and table mapping.

## Model evaluation and training

Table D.1 uses the training logs in `data/learning/` for the final loss and test accuracy of all 12 ResNet-18 runs. The saved parameter vectors omit the running statistics used by batch normalisation, so the weights alone cannot reproduce the test accuracies.

For model evaluation and retraining, see [Training details](src/TRAINING.md).
