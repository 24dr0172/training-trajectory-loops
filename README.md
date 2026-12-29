# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Shivam Singh, Annesha Sen and S. P. Tiwari

Persistent homology gives a lower bound on how far the plotted path returns towards an earlier point, whatever the checkpoint order. The scripts check when the weights must also have returned over the same steps. They compare loop-selected segments with alternatives that use the recorded order.

**[Download the v1.3.0 research ZIP](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.3.0/trajectory_returns.zip)** · [SHA-256 checksum](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.3.0/trajectory_returns.zip.sha256) · [Reproduction guide](src/README.md) · [Study records](src/GUIDE.md)

The research ZIP includes all analysis scripts, numerical inputs, training logs, reference measurements and study protocols. GitHub’s automatic source archives omit the numerical inputs. The [v1.2.0 release](https://github.com/24dr0172/training-trajectory-loops/releases/tag/v1.2.0) remains available for the earlier analysis.

## Verify and run

Place both downloads in one directory. On Linux x86-64 with Python 3.12, run

```bash
sha256sum -c trajectory_returns.zip.sha256
unzip -q trajectory_returns.zip
cd trajectory_returns
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -B reproduce.py --paper-only
```

The command checks the inputs and reproduces the manuscript comparisons on a CPU. It requires no model training, image datasets, LaTeX or separate supplement. It uses stored summaries for some supporting studies. To recompute those studies as well, run `python -B reproduce.py`.

For an independent archive check, save [verify.py](checks/verify.py) beside the two downloads and run `python3 -B verify.py`. It checks the research ZIP, all 887 files in its manifest and eight study checksum lists. The [repository checksum](checks/trajectory_returns.zip.sha256) is identical to the release attachment.

## Find the results

The paths below start in `work/paper/`. See the [complete table map](src/README.md#figures-and-table-rows) and [comparison guide](src/comparisons/README.md) for the remaining outputs and field definitions.

| Manuscript item | Generated file | What it measures |
|---|---|---|
| Table 1 | `tables/matched.tex` | Guarantees and returns relative to marked checkpoints in all three training conditions |
| Table 2 | `tables/selections.tex` | Peak tests on loop-selected, ranked, two-update and exhaustive segments |
| Table 3 | `tables/planes.tex` | Whether the weights reach each plane’s bound |
| Table 4 | `tables/cycles.tex` | Endpoint tests, the cycle guarantee and weight persistence on the same vertices |
| Figures 1–4 and A.1 | `figures/` | PDF and PNG versions, including Figure 2 with the marked checkpoints |
| Tables D.1 and D.2 | `tables/paths_summary.tex`, `tables/rates_summary.tex` | Summaries of 45 runs and 17 sampling records |
| Plot and segment measurements | `residual_threshold.csv`, `measurements/` | 1,399 plots and 45,176 qualifying segments |
| Checkpoint and cycle comparisons | `plot_results.csv` | 820 CNN epochs in three projections and five game runs |

## Study design and retained records

The matched PC2–PC3 comparison is retrospective. Five seed pairs contribute 105 epochs per condition in epochs 55–75 and 100 in epochs 91–110. The higher-rate control was planned after those two conditions had been analysed and before its own training. The comparison of segment selection rules and the cycle analysis are exploratory.

The package includes training logs and step Gram matrices for all 12 ResNet-18 runs. These matrices recover distances between epoch ends. We retained weights separately at epochs 1, 50, 100, 150 and 200. They lack the batch-normalisation statistics needed to reproduce the original predictions. See the [training guide](src/TRAINING.md#requesting-weights) for the full retention statement.
