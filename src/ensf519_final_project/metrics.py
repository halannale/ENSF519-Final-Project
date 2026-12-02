"""Classification metrics and inference speed."""

import time
from typing import TypedDict

import numpy as np
import numpy.typing as npt
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn

WARMUP_BATCHES = 3
TIMED_BATCHES = 20
DEFAULT_TOP_CONFUSIONS = 8


class ConfusedPair(TypedDict):
    """One kind of mistake: images of `true` letter predicted as `predicted`, `count` times."""

    true: str
    predicted: str
    count: int


class ClassificationMetrics(TypedDict):
    """Accuracy, macro F1, and F1 of every class."""

    accuracy: float
    macro_f1: float
    per_class_f1: dict[str, float]


def classification_metrics(
    labels: npt.NDArray[np.int64], predictions: npt.NDArray[np.int64], class_names: list[str]
) -> ClassificationMetrics:
    """Return accuracy, macro F1, and per-class F1, counting every class even if absent from `labels`."""
    class_ids = list(range(len(class_names)))
    per_class = f1_score(labels, predictions, labels=class_ids, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(np.mean(per_class)),
        "per_class_f1": {name: float(score) for name, score in zip(class_names, per_class, strict=True)},
    }


def most_confused_pairs(
    labels: npt.NDArray[np.int64],
    predictions: npt.NDArray[np.int64],
    class_names: list[str],
    top: int = DEFAULT_TOP_CONFUSIONS,
) -> list[ConfusedPair]:
    """Return up to `top` (true, predicted) mistakes, most frequent first; correct predictions are excluded."""
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(class_names))))
    np.fill_diagonal(matrix, 0)
    pairs: list[ConfusedPair] = []
    for flat_index in np.argsort(matrix, axis=None)[::-1][:top]:
        true_id, predicted_id = np.unravel_index(flat_index, matrix.shape)
        count = int(matrix[true_id, predicted_id])
        if count == 0:
            break
        pairs.append({"true": class_names[true_id], "predicted": class_names[predicted_id], "count": count})
    return pairs


@torch.inference_mode()
def forward_pass_images_per_second(
    model: nn.Module, device: torch.device, image_size_px: int, batch_size: int
) -> float:
    """Return images per second through the model's forward pass alone, on random input.

    Image decoding and resizing are not included.
    """
    model.eval()
    images = torch.randn(batch_size, 3, image_size_px, image_size_px, device=device)
    for _ in range(WARMUP_BATCHES):
        model(images)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_s = time.perf_counter()
    for _ in range(TIMED_BATCHES):
        model(images)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return batch_size * TIMED_BATCHES / (time.perf_counter() - start_s)
