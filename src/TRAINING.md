# Optional model evaluation and training

Use these instructions only for model evaluation or retraining. For the numerical analyses, follow the [README](README.md). The [endpoint, segment and cycle checks](comparisons/README.md) all run on the supplied records without retraining or a separate analysis download. Work in a new extraction for each experiment. Some commands overwrite files used for verification. Start each block in the package root unless directed otherwise.

**Software.** The recorded setup used Linux, Python 3.12.3, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132 and a GeForce RTX 4050 Laptop GPU. Add compatible PyTorch and torchvision builds to the numerical dependencies. The AdamW ResNet-20 trainer requires CUDA graphs and bfloat16. The trainers that save ten checkpoints per epoch use CUDA.

**Storage.** Allow about 2.2 GB per AdamW ResNet-20 seed and 9 GB per ResNet-18 run. Grouped studies have separate requirements below.

**Numerical differences.** Hardware and library versions can affect training. Small differences in scores can change the predicted class when two classes are nearly tied.

## Evaluate saved models

Set `CIFAR_ROOT` to the directory containing `cifar-10-batches-py`. The paper uses logged accuracies for the 28-run study, the five matched momentum runs and the five higher-rate controls. Table C.1 lists the training settings from the [run recipes](data/cohort/recipes.csv) and [study protocols](GUIDE.md#seven-design-records). Appendix C.2 reports differences from CPU evaluation. Table C.2 uses the stored weight distances to count returns after subsampling and requires no evaluation of saved models.

The first Python command evaluates the 28 final models on the CPU. The `diff` command compares its counts with the [recorded counts](validation/accuracy.csv). The next command checks the five matched momentum models. The last evaluates seven checkpoint subsets used to check prediction distances.

```bash
export CIFAR_ROOT=/path/to/data
mkdir -p work/checks
python -B validation/evaluate.py "$CIFAR_ROOT" > work/checks/accuracy.csv
diff -u validation/accuracy.csv work/checks/accuracy.csv
python -B momentum/evaluate.py "$CIFAR_ROOT"
python -B window_checks/evaluate_examples.py "$CIFAR_ROOT"
```

### Requesting weights

For additional retained classifier weights, contact the corresponding author with the run and epochs of interest. For each of the 12 ResNet-18 runs, only the weights at epochs 1, 50, 100, 150 and 200 were retained separately. Full weight histories for those runs are unavailable. All epoch-end distances remain recoverable from the supplied step Gram matrices.

For the unmatched plain SGD runs, weights were saved ten times per epoch. The 41 selected epochs cover epochs 55–75 and 91–110. Each includes the preceding epoch’s final checkpoint and all 98 updates. The geometric analyses use the stored pairwise distances.

### ResNet-18 metrics

The package includes step Gram matrices and 200-epoch logs. The diagnostic export `work/paper/tables/paths_summary.tex` summarises the loops and drawdowns at epoch ends in Section 5.2 and Appendix C.2. The underlying file `work/paper/tables/paths.tex` also includes the final epoch’s mean batch loss and logged test accuracy. The saved vectors omit the batch-normalisation running statistics needed to reproduce the predictions exactly. See the [metric checks](README.md#resnet-18-records).

### Prediction distances

For the fixed panel, concatenate the softmax probability vectors for 2,000 images. Divide the Euclidean distance between two such vectors by the square root of 2,000. The replay computes peaks, final distances and drawdowns from these stored distances. Repeating intermediate forward passes requires the relevant checkpoints or retraining.

## Retrain the 28-run study

This study covers the five matched plain SGD CNNs, ten constant-rate CNN pairs and three constant-rate ResNet-20s. Allow more than 60 GB of available storage. Place the CIFAR-10 data under `rebuild/data/cifar-10-batches-py/` and the training environment in `.venv/`, both relative to the archive root. The [study protocol](followup/protocol.md) describes the schedule. From the archive root run

```bash
cd followup
sha256sum -c frozen.sha256
bash preflight.sh
bash start.sh
python -B export_study.py --finalize
cd ..
```

Seed 919101 checks that the training code runs. It is excluded from all results. The launcher resumes from the most recent complete epoch. The export checks the training records and writes the study archive separately.

## Retrain the five matched CNNs at momentum 0.90

Use a fresh scratch extraction and allow at least 40 GB of available storage. See the [matched protocol](momentum/protocol.md). The extractor verifies retained window distances against the raw weights.

```bash
export CIFAR_ROOT=/path/to/data
python -B momentum/run.py
python -B momentum/extract.py
python -B momentum/evaluate.py "$CIFAR_ROOT"
python -B momentum/windows.py original plain cos90
python -B momentum/report.py
```

The weight distances for all 200 epochs of these runs are in `momentum/all_epochs/`. The [study guide](GUIDE.md#momentum-over-all-200-epochs) describes how they were obtained.

## Retrain the five plain-SGD CNNs at learning rate 0.10

Use a fresh extraction and allow at least 40 GB of available storage. See the [protocol](step_size/protocol.md). The launcher checks the frozen files, resumes from the most recent complete epoch and records failed runs without replacing them. One run took about eight minutes on the recorded GPU.

```bash
export CIFAR_ROOT=/path/to/data
python -B step_size/run.py 221401 221402 221403 221404 221405
```

The histories are written to `step_size/runs/`. The stored records in `step_size/records/` contain the 41 distance matrices, panel losses and training logs of each run. Test accuracies come from the logs.

## One of the 42 epoch-end runs

Use an identifier from the run column of [recipes.csv](data/cohort/recipes.csv). The loaders use the standard torchvision datasets and request a download if files are absent. The following example trains one multilayer perceptron and computes inner products between successive changes in its parameters.

```bash
export PH_WORK="$PWD/work/new_training"
export PH_DATASETS="$PH_WORK/datasets"
run=mlp2_mnist__adam__seed1242
python -B code/generation/train_cohort.py "$run"
python -B code/generation/compact.py "$PH_WORK/cohort/$run.npy" "$PH_WORK/compact"
```

Each row of the weight file gives the trainable parameters at the end of one epoch. The program saves metrics separately. For ResNet-18, the weight vectors omit batch normalisation running statistics, so they are insufficient to re-evaluate the model exactly. The records in `work/paper/tables/paths.tex` use the logged test accuracies.

This script implements the training recipes for new runs. A matching seed does not guarantee the same minibatch order or augmentations as the archived runs. To reproduce the published results, use the supplied step Gram matrices and metric logs with `python -B reproduce.py`.

## One of the three AdamW ResNet-20 seeds

Start each attempt in an empty directory. Keep the seed fixed after an interruption. The first command below sets the new run location. The torchvision command obtains CIFAR-10 if needed.

```bash
export PH_WORK="$PWD/work/new_training"
mkdir -p "$PH_WORK/datasets"
python -c 'import os, torchvision; torchvision.datasets.CIFAR10(os.environ["PH_WORK"]+"/datasets", download=True)'
python -B code/generation/train_resnet20.py --run-dir "$PH_WORK" --seed 19001
python -B code/generation/compact.py "$PH_WORK/19001/weights.npy" "$PH_WORK/compact"
```

Seeds 19002 and 19003 use the same commands with both seed values changed. The trainer saves 269,722 trainable parameters every tenth update for 200 epochs. Batch normalisation buffers are recorded separately. Pass only the weights to the converter. It checks six distances directly and stores one distance per unordered checkpoint pair. The new outputs are separate from the reference measurements and will not be used in a standard reproduction run.

## Four pilot runs with ten checkpoints per epoch

The pilot training script runs the MLP on MNIST and CNN on CIFAR-10, each under AdamW and SGD. It also runs its built-in replay checks. Its two panel specifications are under `training/data/panels/A/`. Run these commands from the package root in the optional training environment.

```bash
export PH_WORK="$PWD/work/archived_training"
export PH_DATASETS="$PWD/training/data"
python -B training/archive/generation/dense.py
```

The saved files are in `work/archived_training/sampling/`. Pilot run names omit the seed. The MLP used seed 171201. The CNN used seed 171202.

## Unmatched plain SGD runs (seeds 171301–171305)

Run from a clean extraction with at least 20 GB free and the GPU environment above. See the [local design](provenance/supervised/design.md) and [software record](provenance/supervised/environment.txt). The supplied training program uses the panel stored in `training/e3/out/` and reads or downloads CIFAR-10 in `training/data/`.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p training/dense/out
python training/dense/train_seeds.py
python code/verify_dense_raw.py training/dense/out
python code/check_training_plan.py training/data training/dense/out
```

* **Train or resume.** Rerun `train_seeds.py` after an interruption. The program skips completed runs.
* **Compare two training runs.** The optional `--replay` flag compares losses and epoch-end weights within the generated runs.
* **Check distances against the reference.** The raw check compares all 2,001,000 distances per run with the supplied reference. It also checks losses, panel accuracy and the 41 windows.
* **Verify initialisation and minibatch order.** The last command regenerates initial weights and all 1,000 minibatch and augmentation plans on the GPU and checks the recorded hashes. Hardware differences may change the training path even with deterministic settings.

To compute outcomes on your own new weights, run `python training/dense/seed_outcome.py training/dense/out/smallcnn_cifar10__sgd__seed17130{1,2,3,4,5}` in Bash. This reads the stored weights on first use and caches the matrices as weight_distances.npy. Keep separate directories for distinct training attempts so caches never refer to another set of weights. The [whole-run sampling comparison](README.md#reading-the-planned-comparisons) uses these five runs. Table C.2 covers sampling within individual epochs of the matched groups. The [six-row reference file](tables/seed_outcomes.csv) also includes the plain-SGD pilot, which is excluded from the reported five-run median.

## Check separately held raw records

Use a separate extraction and supply paths to the raw histories. The commands below use these locations.

| Path | Contents |
|---|---|
| `Raw_trajectories/cohort` | 12 exploratory MLPs and 18 CNNs. The optional CPU check of final test accuracy uses the CNNs |
| `Raw_trajectories/resnet20` | Three AdamW ResNet-20 runs |
| `Raw_trajectories/pilot` | Pilot records |
| `Raw_trajectories/new_cnn` | Five unmatched plain SGD CNNs |
| `followup/runs` | The 28-run study |
| `work/new_windows`, `work/new_states` | Example output locations for the extracted windows and selected model states |

```bash
python -B code/verify_raw.py /path/to/Raw_trajectories
python -B code/verify_dense_raw.py /path/to/Raw_trajectories/new_cnn
python -B code/window_data.py /path/to/Raw_trajectories work/new_windows
python -B code/recheck_cnn.py /path/to/Raw_trajectories "$CIFAR_ROOT" work/recheck
python -B code/evaluate_final.py /path/to/Raw_trajectories "$CIFAR_ROOT" work/evaluation
python -B validation/extract.py /path/to/followup/runs work/new_states
```
