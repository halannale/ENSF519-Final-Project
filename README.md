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
uv sync
```

On Windows and Linux, `uv sync` installs the CUDA 13.0 builds of torch and torchvision from the
PyTorch index (see `[tool.uv.sources]` in `pyproject.toml`). These support the RTX 50 series.
Check the GPU is found with:

```
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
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
| `checkpoints/resnet18_best.pt` | best weights, with the class list and image size they need |
| `results/resnet18/config.json` | settings of the run |
| `results/resnet18/history.json` | loss and accuracy per epoch, and loss per training step |
| `results/resnet18/results.json` | test accuracy, macro and per-letter F1, most confused letters, speed, environment |
| `results/resnet18/test_predictions.json` | true and predicted letter of every test image |
| `results/resnet18/curves.png` | training and validation curves |
| `results/resnet18/confusion_matrix.png` | normalized test confusion matrix |

## CNN from Scratch

1. **Train & Tune (`train_scratchcnn.py`)**: Trains `ScratchCNN` from random weights on 224x224 RGB inputs using Adam (`lr=1e-3`, `batch_size=32`), logs training/validation    metrics, and saves the best checkpoint.
2. **Evaluate & Visualize (`test_final_scratch_model.py`)**: Loads `outputs/checkpoints/bs_scratch_cnn_bs32.pt`, evaluates final test loss and accuracy on the 10,800-image test split

```
uv run python train_scratchcnn.py
uv run python test_final_scratch_model.py
```

Outputs:

| Path | Contents |
|---|---|
| `checkpoints/bs_scratch_cnn_bs32.pt` | best ScratchCNN model weights |
| `assets/scratch_cnn_confusion_matrix.png` | test set confusion matrix across the 24 static letters |
| `assets/scratch_cnn_samples.png` | sample test predictions and Grad-CAM attention overlays |
| `results/scratch_cnn/config.json` | settings of the run (if exported for comparison) |
| `results/scratch_cnn/history.json` | loss and accuracy per epoch, and loss per training step |
| `results/scratch_cnn/results.json` | test accuracy, macro and per-letter F1, most confused letters, speed |
| `results/scratch_cnn/test_predictions.json` | true and predicted letter of every test image |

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
import ensf519_final_project as asl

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

## Authors

Halanna Le, Celina Hy, Arsalan Khaleel, Hashir Naved