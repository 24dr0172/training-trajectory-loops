# Persistent Homology Bounds on Returns in Projected Neural Network Training Trajectories

Shivam Singh, Annesha Sen and S. P. Tiwari

A loop in a training plot guarantees a return in the plot. To check whether the weights returned during the same steps, this package measures the distance between the segment endpoints in the directions discarded by projection.

**[Download the research ZIP](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.2.0/trajectory_returns.zip)** · [SHA-256 checksum](https://github.com/24dr0172/training-trajectory-loops/releases/download/v1.2.0/trajectory_returns.zip.sha256) · [Reproduction guide](src/README.md) · [Study records](src/GUIDE.md)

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

The command verifies the input manifest, recomputes 1,399 plots and checks 45,176 qualifying segments. It evaluates the two recorded periods, the comparisons with random segments of the same lengths, the component counts and the control at learning rate 0.10. Supporting study summaries use saved reference data. To replay those studies as well, run `python -B reproduce.py`. Both commands use a CPU and require no model training, image datasets or LaTeX.

For an independent archive check, save [verify.py](checks/verify.py) next to both downloads and run `python3 -B verify.py`. This checks the ZIP, every manifest entry and eight study checksum lists, including the pre-training records.

Run `python -B analysis/update_directions.py` to check all 410 matched epoch records in Section 5.3 and Appendix C.4. The script reads the stored distances and compares the results with `analysis/update_directions.csv`.

Run `python -B step_size/verify.py` to compare plain SGD at learning rate 0.10 with both matched conditions (Sections 5.2, 5.3 and 5.5). It also applies the residual and peak tests to every retained loop (Appendix D).

Run `python -B analysis/time_scale.py` to keep every 2nd, 5th, 10th or 20th state of each matched epoch and count the weight returns that remain (Appendix C.5). It also averages the cosine between the weight changes of consecutive epochs in the 18 SGD classifiers at learning rate 0.01. All three scripts are part of `--paper-only`.

## Find the results

| Output | Location |
|---|---|
| Figures 1–4 and A.1, in PDF and PNG | `work/paper/figures/` |
| Tables 1, 2, D.1–D.5, D.7–D.9, E.1, F.5 and F.6, with 104 data rows | `work/paper/tables/` |
| Rows of Table C.2 | `work/paper/measurements/time_scale_rows.txt` |
| Rows of Tables D.6 and F.4 | `work/step_size/` |
| Residual and peak tests by plot | `work/paper/residual_threshold.csv` |
| Qualifying segments, matched epochs, counts by segment length and component analysis | `work/paper/measurements/` |

The matched PC2–PC3 comparison is retrospective. The same five seed pairs contribute 105 epochs per condition in epochs 55–75 and 100 in epochs 91–110. The control at learning rate 0.10 uses the same seeds and epochs. It was planned after those two conditions had been analysed and before its own training. The check on the time between recorded states is exploratory. The [guide](src/README.md) identifies the files behind each figure and table and distinguishes the planned comparisons from the retrospective ones.

Table D.1 uses the training logs for all 12 ResNet-18 runs. The saved weights omit the batch normalisation statistics needed to recompute test accuracy. See [model evaluation and training](src/TRAINING.md) for details.
