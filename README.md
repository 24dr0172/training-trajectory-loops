# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Shivam Singh, Annesha Sen and S. P. Tiwari

A loop in a PCA plot can suggest a return that never happened in the network’s weights. This code compares the plot and the weights over the same training steps.

**[Download the complete reproduction package (297 MB)](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.0.0/trajectory_returns_2026-12-25.zip)** · [SHA-256 checksum](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.0.0/trajectory_returns_2026-12-25.zip.sha256)

The package includes the code, saved numerical inputs, reference results and study protocols. The [source directory](src/) lets you browse the code and instructions. To run them, use the complete package above. GitHub’s automatic source archives omit the data.

## Reproduce the results

Extract the package into a fresh directory and open a terminal beside `reproduce.py`. On Linux x86-64 with Python 3.12, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -B reproduce.py
```

The program verifies the inputs and compares the recomputed results with the references. A successful run ends with **All comparisons passed.** It requires no GPU, image datasets, raw trajectories or LaTeX.

For a faster check, run `python -B reproduce.py --revision-only`. This recomputes the single-epoch comparisons, matched controls, Table D.3 and the classifier performance summaries. It renders other results, including the geometry in Table D.1, from archived CSVs. Use the full command above to recompute those analyses.

For the exploratory comparison in Table D.4C alone, run `python -B extension/topk.py`.

Find the five figures in `work/plots/`, numerical table rows in `work/tex/` and the single-epoch comparisons in `work/extension/`.

## Data and verification

Table D.1 uses the training logs in `data/learning/` for the final loss and test accuracy of all 12 ResNet-18 runs. The saved parameter vectors omit the running statistics used by batch normalisation, so the weights alone cannot reproduce the test accuracies.

For an optional archive check, place [verify.py](checks/verify.py) and the [checksum](checks/trajectory_returns_2026-12-25.zip.sha256) beside the downloaded ZIP and run `python3 -B verify.py`. For model evaluation and retraining, see [Training details](src/TRAINING.md).
