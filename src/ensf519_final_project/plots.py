"""Figures saved to files with matplotlib's object-oriented Figure API (no pyplot state)."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

from .run_artifacts import EpochRecord

FIGURE_DPI = 150
CURVES_FIGSIZE_IN = (11.0, 4.0)
CONFUSION_FIGSIZE_IN = (9.0, 8.0)
GRID_ALPHA = 0.25


def plot_history(
    records: Sequence[EpochRecord], path: Path, title: str, stage_start_epochs: Sequence[int] = ()
) -> None:
    """Save train/val loss and accuracy per epoch, with a dashed line before each `stage_start_epochs` epoch."""
    epochs = [r.epoch for r in records]
    figure = Figure(figsize=CURVES_FIGSIZE_IN)
    loss_axis, accuracy_axis = figure.subplots(1, 2)
    loss_axis.plot(epochs, [r.train_loss for r in records], "o-", label="train")
    loss_axis.plot(epochs, [r.val_loss for r in records], "o-", label="val")
    accuracy_axis.plot(epochs, [r.train_accuracy_on_augmented for r in records], "o-", label="train (augmented)")
    accuracy_axis.plot(epochs, [r.val_accuracy for r in records], "o-", label="val")
    for axis, ylabel in [(loss_axis, "Loss"), (accuracy_axis, "Accuracy")]:
        for epoch in stage_start_epochs:
            axis.axvline(epoch - 0.5, color="gray", linestyle="--")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=GRID_ALPHA)
        axis.legend()
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")


def plot_confusion_matrix(
    labels: npt.NDArray[np.int64],
    predictions: npt.NDArray[np.int64],
    class_names: list[str],
    path: Path,
    title: str,
) -> None:
    """Save the confusion matrix with every row normalized to sum to 1."""
    figure = Figure(figsize=CONFUSION_FIGSIZE_IN)
    axis = figure.subplots()
    ConfusionMatrixDisplay.from_predictions(
        labels,
        predictions,
        labels=list(range(len(class_names))),
        display_labels=class_names,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        ax=axis,
        text_kw={"fontsize": 6},
    )
    axis.set_xlabel("Predicted letter")
    axis.set_ylabel("True letter")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
