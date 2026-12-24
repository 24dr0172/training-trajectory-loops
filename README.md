# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Shivam Singh, Annesha Sen and S. P. Tiwari

A loop in a PCA plot can suggest a return that never happened in the network’s weights. This code compares the plot and the weights over the same training steps.

**[Download the complete reproduction package (297 MB)](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.0.3/trajectory_returns_2026-12-22.zip)** · [SHA-256 checksum](trajectory_returns_2026-12-22.zip.sha256)

The package includes the code, saved numerical inputs, reference results and study protocols. The [source directory](source/) is for browsing. GitHub’s automatic source archives omit the data.

## Reproduce the results

Extract the package into a fresh directory and open a terminal beside `reproduce.py`. On Linux x86-64 with Python 3.12, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -B reproduce.py --parallel
```

The program verifies the inputs and compares the recomputed results with the references. A successful run ends with **All comparisons passed.** It requires no GPU, image datasets, raw trajectories or LaTeX.

For a shorter check of the tables and figures using verified inputs, run `python -B reproduce.py --revision-only`. This generates all rows of Tables 2 and 3, including the training settings and the combined plain-SGD row. To reproduce just the exploratory comparison in Table D.4C, run `python -B extension/topk.py`.

Find the five figures in `work/plots/`, numerical table rows in `work/tex/` and the single-epoch comparisons in `work/extension/`.

For an optional archive check, place [verify.py](verify.py) and the checksum beside the downloaded ZIP and run `python3 -B verify.py`. For model evaluation and retraining, see [Training details](source/TRAINING.md).
