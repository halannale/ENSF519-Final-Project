"""Compare every trained model that has a results folder under --results-root.

A model is included if its folder contains results.json (see run_artifacts.py for the
file format). history.json adds it to the curves, and test_predictions.json adds its
confusion matrix and per-letter F1.

    python compare_models.py

Writes, in --results-root:
    comparison.md                 table of parameters, training time, test accuracy, macro F1, speed
    comparison_curves.png         validation loss and accuracy per epoch, one line per model
    comparison_per_class_f1.png   test F1 of every letter, one bar per model
    comparison_confusion.png      normalized test confusion matrices side by side
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

import src.ensf519_final_project as asl

FIGURE_DPI = 150
CURVES_FIGSIZE_IN = (11.0, 4.0)
PER_CLASS_FIGSIZE_IN = (14.0, 4.0)
CONFUSION_PANEL_SIZE_IN = 8.0
GROUPED_BAR_TOTAL_WIDTH = 0.8
GRID_ALPHA = 0.25


@dataclass(frozen=True)
class ModelRun:
    """One model's results folder and the files read from it."""

    name: str
    folder: Path
    summary: dict[str, Any]
    history: list[asl.EpochRecord] | None
    predictions: dict[str, Any] | None


def load_runs(results_root: Path) -> list[ModelRun]:
    """Return every folder under `results_root` that contains results.json, sorted by name."""
    runs = []
    for folder in sorted(p for p in results_root.iterdir() if (p / asl.RESULTS_FILE).is_file()):
        history_path = folder / asl.HISTORY_FILE
        predictions_path = folder / asl.PREDICTIONS_FILE
        runs.append(
            ModelRun(
                name=folder.name,
                folder=folder,
                summary=asl.read_json(folder / asl.RESULTS_FILE),
                history=asl.read_history(folder) if history_path.is_file() else None,
                predictions=asl.read_json(predictions_path) if predictions_path.is_file() else None,
            )
        )
    return runs


MISSING_CELL = "n/a"


def format_optional(value: object, spec: str) -> str:
    """Format `value` with `spec`, or return MISSING_CELL if it is None."""
    return MISSING_CELL if value is None else format(value, spec)


def comparison_table(runs: list[ModelRun]) -> str:
    """Return a Markdown table with one row per model."""
    extra_splits = sorted({s for r in runs for s in r.summary.get("extra_splits", {})})
    header = [
        "Model",
        "Description",
        "Parameters",
        "Training time (min)",
        "Test accuracy",
        "Test macro F1",
        "Forward pass (images/s)",
    ] + [f"{s} accuracy" for s in extra_splits]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for run in runs:
        summary = run.summary
        test = summary.get("test", {})
        cells = [
            run.name,
            summary.get("model", MISSING_CELL),
            format_optional(summary.get("total_parameters"), ","),
            format_optional(summary.get("training_minutes"), ".1f"),
            format_optional(test.get("accuracy"), ".4f"),
            format_optional(test.get("macro_f1"), ".4f"),
            format_optional(summary.get("forward_pass_images_per_second"), ".0f"),
        ] + [format_optional(summary.get("extra_splits", {}).get(s, {}).get("accuracy"), ".4f") for s in extra_splits]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_validation_curves(runs: list[ModelRun], path: Path) -> None:
    """Save validation loss and accuracy per epoch for every model with a history."""
    figure = Figure(figsize=CURVES_FIGSIZE_IN)
    loss_axis, accuracy_axis = figure.subplots(1, 2)
    for run in runs:
        if run.history is None:
            continue
        epochs = [r.epoch for r in run.history]
        loss_axis.plot(epochs, [r.val_loss for r in run.history], "o-", label=run.name)
        accuracy_axis.plot(epochs, [r.val_accuracy for r in run.history], "o-", label=run.name)
    for axis, ylabel in [(loss_axis, "Validation loss"), (accuracy_axis, "Validation accuracy")]:
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=GRID_ALPHA)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")


def plot_per_class_f1(runs: list[ModelRun], path: Path) -> None:
    """Save a grouped bar chart of test F1 per letter, one bar per model."""
    with_f1 = [r for r in runs if "per_class_f1" in r.summary.get("test", {})]
    if not with_f1:
        return
    letters = list(with_f1[0].summary["test"]["per_class_f1"])
    bar_width = GROUPED_BAR_TOTAL_WIDTH / len(with_f1)
    positions = np.arange(len(letters))
    figure = Figure(figsize=PER_CLASS_FIGSIZE_IN)
    axis = figure.subplots()
    for index, run in enumerate(with_f1):
        scores = [run.summary["test"]["per_class_f1"][letter] for letter in letters]
        offset = (index - (len(with_f1) - 1) / 2) * bar_width
        axis.bar(positions + offset, scores, width=bar_width, label=run.name)
    axis.set_xticks(positions, letters)
    axis.set_xlabel("Letter")
    axis.set_ylabel("Test F1")
    axis.grid(axis="y", alpha=GRID_ALPHA)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")


def plot_confusion_matrices(runs: list[ModelRun], path: Path) -> None:
    """Save the normalized test confusion matrix of every model with predictions, side by side."""
    with_predictions = [r for r in runs if r.predictions is not None]
    if not with_predictions:
        return
    figure = Figure(figsize=(CONFUSION_PANEL_SIZE_IN * len(with_predictions), CONFUSION_PANEL_SIZE_IN))
    axes = np.atleast_1d(figure.subplots(1, len(with_predictions)))
    for axis, run in zip(axes, with_predictions, strict=True):
        assert run.predictions is not None
        class_names = run.predictions["class_names"]
        ConfusionMatrixDisplay.from_predictions(
            run.predictions["labels"],
            run.predictions["predictions"],
            labels=list(range(len(class_names))),
            display_labels=class_names,
            normalize="true",
            include_values=False,
            cmap="Blues",
            colorbar=False,
            ax=axis,
        )
        axis.set_title(run.name)
        axis.set_xlabel("Predicted letter")
        axis.set_ylabel("True letter")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")


def main() -> None:
    """Write the comparison table and figures for every model under --results-root."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args()

    if not args.results_root.is_dir():
        raise SystemExit(f"No folder {args.results_root}; train a model first.")
    runs = load_runs(args.results_root)
    if not runs:
        raise SystemExit(f"No {asl.RESULTS_FILE} found in any folder under {args.results_root}.")

    table = comparison_table(runs)
    (args.results_root / "comparison.md").write_text(table + "\n")
    print(table)
    plot_validation_curves(runs, args.results_root / "comparison_curves.png")
    plot_per_class_f1(runs, args.results_root / "comparison_per_class_f1.png")
    plot_confusion_matrices(runs, args.results_root / "comparison_confusion.png")
    print(f"\nSaved comparison table and figures to {args.results_root}")


if __name__ == "__main__":
    main()
