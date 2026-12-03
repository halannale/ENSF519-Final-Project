"""Train ResNet-18 with five learning-rate and batch-size settings and pick the best by validation accuracy.

Mirrors the scratch CNN experiment: a baseline, two other learning rates, and two other batch sizes.
The learning rate varied here is the fine-tuning learning rate of stage 2; the head learning rate stays 1e-3.

Each run goes through `train_resnet.train_or_load`, so a run that already has a checkpoint and a
results.json is loaded, not trained again. That makes the sweep safe to stop and start again.

Run from the repository root after `python data_processing.py`:
    python sweep_resnet.py                    train every run that is not finished yet
    python sweep_resnet.py --only bs32 bs128  run only these
    python sweep_resnet.py --retrain          train every run again
    python sweep_resnet.py --head-epochs 1 --finetune-epochs 2    any other train_resnet.py setting

Each run writes to results/<run folder>/ and output/resnet18/<run checkpoint>.pt; the summary is
results/resnet18_sweep.md. Run `python compare_models.py` afterwards to add every run to the comparison.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import src.ensf519_final_project as asl
import train_resnet

RESULTS_ROOT = Path("results")
SUMMARY_FILE = "resnet18_sweep.md"


@dataclass(frozen=True)
class Run:
    """One setting of the sweep."""

    name: str
    batch_size: int
    finetune_lr: float

    @property
    def results_dir(self) -> Path:
        """Return the results folder; the baseline keeps the folder train_resnet.py uses by default."""
        return RESULTS_ROOT / ("resnet18" if self.name == "baseline" else f"resnet18_{self.name}")

    @property
    def checkpoint(self) -> Path:
        """Return the checkpoint path; the baseline keeps the default of train_resnet.py."""
        return Path("output/resnet18") / ("resnet18_best.pt" if self.name == "baseline" else f"resnet18_{self.name}.pt")


RUNS = [
    Run("baseline", batch_size=64, finetune_lr=1e-4),
    Run("lr1e-3", batch_size=64, finetune_lr=1e-3),
    Run("lr1e-5", batch_size=64, finetune_lr=1e-5),
    Run("bs32", batch_size=32, finetune_lr=1e-4),
    Run("bs128", batch_size=128, finetune_lr=1e-4),
]


def run_argv(run: Run, extra: list[str]) -> list[str]:
    """Return the train_resnet.py command-line settings of `run`, followed by the `extra` settings."""
    return [
        "--batch-size",
        str(run.batch_size),
        "--finetune-lr",
        str(run.finetune_lr),
        "--checkpoint",
        str(run.checkpoint),
        "--results-dir",
        str(run.results_dir),
        *extra,
    ]


def summary_table(runs: list[Run]) -> str:
    """Return a Markdown table of the finished runs, best validation accuracy first."""
    rows: list[tuple[Run, dict[str, Any]]] = []
    for run in runs:
        path = run.results_dir / asl.RESULTS_FILE
        if path.is_file():
            rows.append((run, asl.read_json(path)))
    # best = higher validation accuracy, ties broken by lower validation loss
    rows.sort(key=lambda row: (-row[1]["best_val_accuracy"], row[1]["best_val_loss"]))

    lines = [
        "| Run | Batch size | Fine-tune lr | Best epoch | Val accuracy | Val loss | Test accuracy | Training (min) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run, summary in rows:
        lines.append(
            f"| {run.name} | {run.batch_size} | {run.finetune_lr:g} | {summary['best_epoch']} "
            f"| {summary['best_val_accuracy']:.4f} | {summary['best_val_loss']:.4f} "
            f"| {summary['test']['accuracy']:.4f} | {summary['training_minutes']:.1f} |"
        )
    if rows:
        lines.append(f"\nBest by validation accuracy: **{rows[0][0].name}**.")
    return "\n".join(lines)


def main() -> None:
    """Run every selected setting through train_resnet.py, then write and print the summary table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=[r.name for r in RUNS], help="run only these settings")
    parser.add_argument("--retrain", action="store_true", help="train every selected run again")
    args, extra = parser.parse_known_args()
    if args.retrain:
        extra.append("--retrain")

    selected = [r for r in RUNS if not args.only or r.name in args.only]
    for number, run in enumerate(selected, start=1):
        settings = f"batch size {run.batch_size}, finetune lr {run.finetune_lr:g}"
        print(f"\n##### Run {number}/{len(selected)}: {run.name} ({settings})")
        train_resnet.main(run_argv(run, extra))

    table = summary_table(RUNS)
    (RESULTS_ROOT / SUMMARY_FILE).write_text(table + "\n")
    print("\n" + table)
    print(f"\nSaved to {RESULTS_ROOT / SUMMARY_FILE}")


if __name__ == "__main__":
    main()
