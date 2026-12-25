# Optional model evaluation and training

For the standard numerical replay, use the [README](README.md). The instructions below are for readers who want to evaluate or train networks. Run each block from the extracted archive root unless directed otherwise. Use a separate scratch extraction for each experiment. The training and extraction scripts can overwrite records and invalidate the original checksums. The recorded environment used Linux, Python 3.12.3, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132 and a GeForce RTX 4050 Laptop GPU. Install compatible PyTorch and torchvision builds in addition to the numerical dependencies. The AdamW ResNet-20 trainer requires CUDA graphs and bfloat16. The dense trainers use CUDA. Allow about 2.2 GB per AdamW ResNet-20 seed and 9 GB per ResNet-18 run. Training and predictions may differ across hardware and library versions.

## Evaluate saved models

Set `CIFAR_ROOT` to the directory containing `cifar-10-batches-py`. CPU and GPU predictions may differ on near ties. The archive includes the 28 final models from the study in Appendix D.3, the five matched momentum models and seven checkpoint subsets for verifying distances. See the [accuracy counts](validation/accuracy.csv). The paper uses the logged GPU accuracies for the 28 runs in Appendix D.3 and the five matched momentum runs.

```bash
export CIFAR_ROOT=/path/to/data
mkdir -p work/checks
python -B validation/evaluate.py "$CIFAR_ROOT" > work/checks/accuracy.csv
diff -u validation/accuracy.csv work/checks/accuracy.csv
python -B extension/evaluate.py "$CIFAR_ROOT"
python -B revision/evaluate_examples.py "$CIFAR_ROOT"
```

The authors retain the weight histories separately, including the 12 ResNet-18 runs. To request available checkpoints, contact the corresponding author with the run and epochs of interest. For the first plain-SGD cohort, weights were saved ten times per epoch and distances at every update in selected windows. Ordered pairwise distances suffice for the geometric analyses. For ResNet-18, this package contains step Gram matrices and 200-epoch metric logs. Table D.1 uses the recorded final-epoch batch loss average and test accuracy. See the [metric checks](README.md#table-d1-and-the-resnet-18-records). For the ancillary prediction analyses, the archive stores distances between probability vectors on the fixed panel. Each distance is the Euclidean norm of the difference between concatenated softmax vectors divided by the square root of 2,000. The replay computes peaks, final distances and drawdowns from those distances. Repeating forward passes at intermediate updates requires the original histories or retraining.

## Retrain the 28-run study

Allow more than 60 GB of available storage. Place the CIFAR-10 data under `rebuild/data/cifar-10-batches-py/` and the training environment in `.venv/`, both relative to the archive root. The [study protocol](followup/protocol.md) describes the schedule. From the archive root run

```bash
cd followup
sha256sum -c frozen.sha256
bash preflight.sh
bash start.sh
python -B export_study.py --finalize
cd ..
```

The technical check uses seed 919101 and is excluded from the results. The launcher resumes from the most recent complete epoch. The export checks the training records and writes the study archive separately.

## Retrain the matched momentum cohort

Use a fresh scratch extraction and allow at least 40 GB of available storage. See the [matched protocol](extension/protocol.md). The extractor verifies retained window distances against the raw weights.

```bash
export CIFAR_ROOT=/path/to/data
python -B extension/run.py
python -B extension/extract.py
python -B extension/evaluate.py "$CIFAR_ROOT"
python -B extension/windows.py original plain cos90
python -B extension/report.py
```

## One of the 42 epoch-end runs

Use an identifier from the run column of [recipes.csv](data/cohort/recipes.csv). The loaders use the standard torchvision datasets and request a download if files are absent. The following example trains one multilayer perceptron and converts its weight record to a matrix of inner products.

```bash
export PH_WORK="$PWD/work/new_training"
export PH_DATASETS="$PH_WORK/datasets"
run=mlp2_mnist__adam__seed1242
python -B code/generation/train_cohort.py "$run"
python -B code/generation/compact.py "$PH_WORK/cohort/$run.npy" "$PH_WORK/compact"
```

Each row of the weight file gives the trainable parameters at the end of one epoch. The program saves metrics separately. For ResNet-18, the weight vectors omit batch normalisation running statistics, so they are insufficient to re-evaluate the original model exactly. Table D.1 uses the recorded test accuracies.

This script implements the training recipes for new runs. A matching seed does not guarantee the same minibatch order or augmentations as the archived runs. To reproduce the published results, use the supplied step Gram matrices and metric logs with `python -B reproduce.py`.

## One of the three AdamW ResNet-20 seeds

Use an unused seed directory for each attempt. Start from the same seed in a fresh directory after an interruption. The first command below sets the new run location. The torchvision command obtains CIFAR-10 if needed.

```bash
export PH_WORK="$PWD/work/new_training"
mkdir -p "$PH_WORK/datasets"
python -c 'import os, torchvision; torchvision.datasets.CIFAR10(os.environ["PH_WORK"]+"/datasets", download=True)'
python -B code/generation/train_resnet20.py --run-dir "$PH_WORK" --seed 19001
python -B code/generation/compact.py "$PH_WORK/19001/weights.npy" "$PH_WORK/compact"
```

Seeds 19002 and 19003 use the same commands with both seed values changed. The trainer saves 269,722 trainable parameters every tenth update for 200 epochs. Batch normalisation buffers are recorded separately. Convert only the weights. The converter checks six distances directly before writing the condensed upper triangle. The new outputs are separate from the reference measurements and will not be used in a standard reproduction run.

## Four pilot runs with ten checkpoints per epoch

The archived GPU trainer runs the MLP on MNIST and CNN on CIFAR-10, each under AdamW and SGD. It also runs its built-in replay checks. Its two panel specifications are under `training/data/panels/A/`. Run these commands from the package root in the optional training environment.

```bash
export PH_WORK="$PWD/work/archived_training"
export PH_DATASETS="$PWD/training/data"
python -B training/archive/generation/dense.py
```

The saved files are in `work/archived_training/sampling/`. Pilot run names omit the seed. The original checkpoint grids used seeds 171201 and 171202 for the MLP and CNN respectively.

## First plain-SGD cohort (seeds 171301–171305)

Run from a clean extraction with at least 20 GB free and the GPU environment above. See the [local design](provenance/supervised/design.md) and [software record](provenance/supervised/environment.txt). The supplied training program uses the panel stored in `training/e3/out/` and reads or downloads CIFAR-10 in `training/data/`. The commands below use the original five-seed program and a separate output directory from the portable CPU analysis.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p training/dense/out
python training/dense/train_seeds.py
python code/verify_dense_raw.py training/dense/out
python code/check_training_plan.py training/data training/dense/out
```

Rerun the same training command after an interruption. Completed runs are skipped. The optional `--replay` flag on the trainer compares losses and epoch-end weights within this newly generated set of runs. The separate raw check compares all 2,001,000 distances per run to the supplied reference, along with internal checks on losses, panel accuracy and the 41 extra windows. The last command regenerates initial weights and all 1,000 minibatch and augmentation plans on the GPU and checks the recorded hashes. Different hardware may change the training path despite deterministic settings.

To compute outcomes on your own new weights, run `python training/dense/seed_outcome.py training/dense/out/smallcnn_cifar10__sgd__seed17130{1,2,3,4,5}` in Bash. This reads the stored weights on first use and caches the matrices as weight_distances.npy. Keep separate directories for distinct training attempts so caches never refer to another set of weights. Table 4 uses these five runs. The [six-row reference file](tables/seed_outcomes.csv) also includes the plain-SGD pilot, which is excluded from the reported five-run median.

## Check separately held raw records

The following optional checks require the corresponding raw histories. Use a scratch copy and supply paths to the data.

```bash
python -B code/verify_raw.py /path/to/Raw_trajectories
python -B code/verify_dense_raw.py /path/to/Raw_trajectories/new_cnn
python -B code/window_data.py /path/to/Raw_trajectories work/new_windows
python -B code/recheck_cnn.py /path/to/Raw_trajectories "$CIFAR_ROOT" work/recheck
python -B code/evaluate_final.py /path/to/Raw_trajectories "$CIFAR_ROOT" work/evaluation
python -B validation/extract.py /path/to/followup/runs work/new_states
```
