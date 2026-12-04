# ENSF519-Final-Project

Static ASL alphabet classification for ENSF 519 (Fall 2026). We compare a CNN trained from
scratch with a fine-tuned ImageNet-pretrained ResNet-18 on the 24 static letters (J and Z need
motion, so they are left out).

## Data

The [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) dataset from Kaggle:
3,000 images of 200x200 pixels per letter. Kaggle's own test folder holds only one image per
letter, so we split the training folder 70/15/15 into train, val, and test. The images are
consecutive video frames, so the split uses blocks of 150 adjacent frames, and no block is
shared between splits. Kaggle's 24 test images are kept as `test_official.csv`.

| Split | Images |
|---|---|
| train | 50,400 |
| val | 10,800 |
| test | 10,800 |
| test_official | 24 |

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```
uv sync --extra cuda
```

On Windows and Linux, `uv sync --extra cuda` installs the CUDA 12.6 builds of torch and torchvision from the
PyTorch index (see `[tool.uv.sources]` in `pyproject.toml`). Plain `uv sync` installs no torch.
Check the GPU is found with:

```
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

On macOS, `uv sync --extra cpu` installs the standard PyTorch build, and the training scripts use Apple's GPU
through MPS when no CUDA GPU is present (each run prints `Device: mps`). Check it with:

```
uv run python -c "import torch; print(torch.backends.mps.is_available())"
```

Download the dataset and make the splits (needs a Kaggle account the first time):

```
uv run python data_processing.py
```

Everything below assumes the commands run from the repository root.

## ResNet-18

`train_resnet.py` fine-tunes ResNet-18 in two stages:

1. **Head** (2 epochs, lr 1e-3): only the new 24-way output layer trains. The backbone weights
   and its BatchNorm statistics stay fixed, so the random new layer can't wreck the pretrained
   features.
2. **Finetune** (5 epochs, lr 1e-4): every layer trains.

Both stages use AdamW (weight decay 1e-4) with cosine learning-rate decay, 224x224 inputs, and
batch size 64. The epoch with the lowest validation loss is saved and then evaluated once on test.

```
uv run python train_resnet.py               # train, then evaluate on test
uv run python train_resnet.py --eval-only   # evaluate the saved checkpoint without training
uv run python train_resnet.py --help        # every setting
```

`--no-pretrained` trains the same network from random weights, as a baseline for how much
ImageNet pretraining helps.

Outputs:

| Path | Contents |
|---|---|
| `output/resnet18/resnet18_best.pt` | best weights, with the class list and image size they need |
| `results/resnet18/config.json` | settings of the run |
| `results/resnet18/history.json` | loss and accuracy per epoch, and loss per training step |
| `results/resnet18/results.json` | test accuracy, macro and per-letter F1, most confused letters, speed, environment |
| `results/resnet18/test_predictions.json` | true and predicted letter of every test image |
| `results/resnet18/curves.png` | training and validation curves |
| `results/resnet18/confusion_matrix.png` | normalized test confusion matrix |

## CNN from Scratch

1. **Train & Tune (`train_scratchcnn.py`)**: Trains `ScratchCNN` from random weights on 224x224 RGB inputs using AdamW (`lr=1e-3`, `batch_size=64`) for 7 epochs, then the same with lr 1e-4 and 1e-5 and with batch size 32 and 128, logs training/validation metrics, and saves the best checkpoint of each run.
2. **Evaluate & Visualize (`test_final_scratch_model.py`)**: Loads `output/scratchcnn/bs_scratch_cnn_bs32.pt`, evaluates final test loss and accuracy on the 10,800-image test split

```
uv run python train_scratchcnn.py
uv run python test_final_scratch_model.py
```

Outputs:

| Path | Contents |
|---|---|
| `output/scratchcnn/bs_scratch_cnn_bs32.pt` | best ScratchCNN model weights |
| `results/scratch_cnn_confusion_matrix.png` | test set confusion matrix across the 24 static letters |
| `results/scratch_cnn_samples.png` | sample test images with true and predicted letter |
| `results/scratch_cnn/config.json` | settings of the run |
| `results/scratch_cnn/history.json` | loss and accuracy per epoch, and loss per training step |
| `results/scratch_cnn/results.json` | test accuracy, macro and per-letter F1, most confused letters |
| `results/scratch_cnn/test_predictions.json` | true and predicted letter of every test image |
| `output/resnet18/resnet18_<run>.pt`, `results/resnet18_<run>/` | the same files for each sweep run, see Hyperparameter sweep |
| `results/resnet18_sweep.md` | the five sweep runs ranked by validation accuracy |

## Hyperparameter sweep

`sweep_resnet.py` runs five ResNet-18 settings, laid out like the scratch CNN experiment: a
baseline (batch size 64, fine-tune lr 1e-4), fine-tune lr 1e-3 and 1e-5, and batch size 32 and
128. Only the fine-tune lr changes; the head lr stays 1e-3. Every run uses 224x224 inputs and the
same train, val and test split. The runs are ranked by validation accuracy in
`results/resnet18_sweep.md`.

```
uv run python sweep_resnet.py                    # train the runs that are not finished yet
uv run python sweep_resnet.py --only bs32 bs128  # only these runs
uv run python sweep_resnet.py --retrain          # train every run again
```

Each run goes through `train_or_load` in `train_resnet.py`. If the run's checkpoint and
`results.json` already exist, it loads the checkpoint and re-evaluates it instead of training, so
the sweep can be stopped and started again. Checkpoints are `output/resnet18/resnet18_<run>.pt`
(`resnet18_best.pt` for the baseline) and results are in `results/resnet18_<run>/`.

The baseline was trained by Hashir on an RTX 5070 (about 19 minutes). The other four runs were
trained by Arsalan on a MacBook Pro M5 Pro with 24 GB of memory (Apple MPS), about 13 minutes each,
with `train_resnet.py` and a different `--finetune-lr` or `--batch-size` for each run:

```
for lr in 1e-3 1e-5; do
  uv run python train_resnet.py --finetune-lr $lr --checkpoint output/resnet18/resnet18_lr$lr.pt --results-dir results/resnet18_lr$lr
done
for bs in 32 128; do
  uv run python train_resnet.py --batch-size $bs --checkpoint output/resnet18/resnet18_bs$bs.pt --results-dir results/resnet18_bs$bs
done
```

`sweep_resnet.py` then loaded all five finished runs and built the table. Running it on a machine
that has none of the checkpoints trains the missing runs itself. The best run by validation
accuracy is lr 1e-3, and all five checkpoints are in `output/resnet18/`:

| Run | Batch size | Fine-tune lr | Best epoch | Val accuracy | Test accuracy |
|---|---|---|---|---|---|
| lr1e-3 | 64 | 1e-3 | 7 | 0.9966 | 0.9958 |
| bs32 | 32 | 1e-4 | 6 | 0.9953 | 0.9955 |
| baseline | 64 | 1e-4 | 6 | 0.9948 | 0.9944 |
| bs128 | 128 | 1e-4 | 4 | 0.9926 | 0.9893 |
| lr1e-5 | 64 | 1e-5 | 7 | 0.9867 | 0.9803 |

## Comparing models

```
uv run python compare_models.py
```

reads every `results/<model>/results.json` and writes to `results/`:

- `comparison.md`: parameters, training time, test accuracy, macro F1, forward-pass speed, and
  `test_official` accuracy, one row per model
- `comparison_curves.png`: validation loss and accuracy per epoch
- `comparison_per_class_f1.png`: test F1 of every letter
- `comparison_confusion.png`: test confusion matrices side by side

Any model shows up in the comparison once its training script writes the same files. The
helpers in the package do this for any PyTorch model:

```python
import src.ensf519_final_project as asl

result = asl.evaluate(model, test_loader, device)
metrics = asl.classification_metrics(result.labels, result.predictions, list(asl.STATIC_LETTERS))
asl.write_history(records, step_losses, results_dir)  # records: list of asl.EpochRecord
asl.write_test_predictions(result.labels, result.predictions, list(asl.STATIC_LETTERS), results_dir)
asl.write_json({"model": "Scratch CNN", "total_parameters": asl.count_parameters(model),
                "training_minutes": minutes, "test": metrics}, results_dir / asl.RESULTS_FILE)
```

`asl.train_one_epoch` and `asl.evaluate` are the same loops `train_resnet.py` uses.

## Code

| File | Contents |
|---|---|
| `data_processing.py` | downloads the dataset and writes the split CSVs |
| `train_scratchcnn.py` | CNN training and evaluation |
| `train_resnet.py` | two-stage ResNet-18 training and evaluation |
| `test_final_scratch_model.py` | generate confusion matrix and final test loss and accuracy for CNN model |
| `train_resnet.py` | two-stage ResNet-18 training and evaluation, with `train_or_load` |
| `sweep_resnet.py` | the five-run learning rate and batch size sweep |
| `compare_models.py` | comparison table and figures across models |
| `src/ensf519_final_project/data.py` | dataset download, block split, `ASLDataset`, `get_loader` |
| `src/ensf519_final_project/transforms.py` | training augmentation and evaluation transforms |
| `src/ensf519_final_project/model.py` | CNN trained from scratch |
| `src/ensf519_final_project/resnet.py` | ResNet-18 builder and freezing helpers |
| `src/ensf519_final_project/training.py` | seeding, device choice, training and evaluation loops |
| `src/ensf519_final_project/metrics.py` | accuracy, F1, most confused letters, forward-pass speed |
| `src/ensf519_final_project/plots.py` | training curves and confusion matrix figures |
| `src/ensf519_final_project/checkpoint.py` | saving and loading checkpoints with their settings |
| `src/ensf519_final_project/run_artifacts.py` | the JSON files each run writes |

## Development

```
uv run pre-commit install
```

runs ruff, ruff format, and strict mypy on every commit. For now the hooks cover the ResNet-18
and comparison files listed in `.pre-commit-config.yaml`.

## Use of AI tools

Hashir used Claude (Anthropic) to help write the ResNet-18 and comparison code (`train_resnet.py`,
`compare_models.py`), and it refined,linted and fixed  `training.py`, `metrics.py`, `plots.py`, `checkpoint.py`,
`run_artifacts.py the tooling setup. I chose the model and the training
plan with the group, ran the training, and checked the results.

Arsalan used Claude (Anthropic) to help write `sweep_resnet.py` and the `train_or_load` change in
`train_resnet.py`. He ran the four sweep runs and checked the results.

## Authors

Halanna Le, Celina Hy, Arsalan Khaleel, Hashir Naved
