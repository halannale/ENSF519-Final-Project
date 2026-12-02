"""Files every training run writes to its results folder, read back by compare_models.py.

A results folder holds:
    config.json            the command-line settings of the run
    history.json           {"epochs": [EpochRecord, ...], "step_train_loss": [...]}
    results.json           summary: model name, parameters, training time, test metrics, speed
    test_predictions.json  {"class_names": [...], "labels": [...], "predictions": [...]}
"""

import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

CONFIG_FILE = "config.json"
HISTORY_FILE = "history.json"
RESULTS_FILE = "results.json"
PREDICTIONS_FILE = "test_predictions.json"


@dataclass(frozen=True)
class EpochRecord:
    """Losses, accuracies, and duration of one training epoch."""

    epoch: int
    stage: str
    train_loss: float
    train_accuracy_on_augmented: float
    val_loss: float
    val_accuracy: float
    duration_s: float


def write_json(data: object, path: Path) -> None:
    """Write `data` as indented JSON, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    return json.loads(path.read_text())


def write_history(records: list[EpochRecord], step_losses: list[float], results_dir: Path) -> None:
    """Write the per-epoch records and per-step training losses to history.json."""
    write_json({"epochs": [asdict(r) for r in records], "step_train_loss": step_losses}, results_dir / HISTORY_FILE)


def read_history(results_dir: Path) -> list[EpochRecord]:
    """Read the per-epoch records from history.json."""
    return [EpochRecord(**r) for r in read_json(results_dir / HISTORY_FILE)["epochs"]]


def write_test_predictions(
    labels: npt.NDArray[np.int64], predictions: npt.NDArray[np.int64], class_names: list[str], results_dir: Path
) -> None:
    """Write the true and predicted class of every test image to test_predictions.json."""
    write_json(
        {"class_names": class_names, "labels": labels.tolist(), "predictions": predictions.tolist()},
        results_dir / PREDICTIONS_FILE,
    )


def environment_info(device: torch.device) -> dict[str, str]:
    """Return the Python, PyTorch, CUDA, and device versions used for a run."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "none",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
    }
