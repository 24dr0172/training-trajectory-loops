# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Shivam Singh, Annesha Sen and S. P. Tiwari

A loop in a training plot guarantees a return in the plot. To check whether the weights returned during the same steps, this package measures the distance between the segment endpoints in the directions discarded by projection.

**[Download the research ZIP](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.0.0/trajectory_returns.zip)** · [SHA-256 checksum](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.0.0/trajectory_returns.zip.sha256) · [Reproduction guide](src/README.md) · [Study records](src/GUIDE.md)

Use the research ZIP for reproduction. It contains the Python code, numerical inputs, training logs, reference results and study protocols. GitHub’s automatic source archives omit the numerical inputs.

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

The command verifies the input manifest, recomputes 1,399 plots and checks 45,176 qualifying segments. It evaluates both sampling periods, the length-matched comparisons and the component counts. Supporting study summaries use saved reference data. To replay those studies as well, run `python -B reproduce.py`. Both commands use a CPU and require no model training, image datasets or LaTeX.

For an independent archive check, save [verify.py](checks/verify.py) next to both downloads and run `python3 -B verify.py`. This checks the ZIP, every manifest entry and six study checksum lists, including the pre-training records.

Run `python -B analysis/update_directions.py` to check all 410 matched epoch records in Section 5.2 and Appendix C.4. The script reads the stored distances and compares the results with `analysis/update_directions.csv`.

## Find the results

| Output | Location |
|---|---|
| Figures 1–4 and A.1, in PDF and PNG | `work/paper/figures/` |
| Tables 1, 2, D.1–D.8, E.1, F.4 and F.5, with 104 data rows | `work/paper/tables/` |
| Residual and peak tests by plot | `work/paper/residual_threshold.csv` |
| Qualifying segments, matched epochs, interval counts and component analysis | `work/paper/measurements/` |

The matched PC2–PC3 comparison is retrospective. The same five seed pairs contribute 105 epochs per condition in epochs 55–75 and 100 in epochs 91–110. The [guide](src/README.md) identifies the files behind each figure and table and distinguishes the planned comparisons from the retrospective ones.

Table D.1 uses the training logs for all 12 ResNet-18 runs. The saved weights omit the batch normalisation statistics needed to recompute test accuracy. See [model evaluation and training](src/TRAINING.md) for details.
