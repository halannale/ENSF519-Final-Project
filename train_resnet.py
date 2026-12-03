"""Fine-tune an ImageNet-pretrained ResNet-18 on the 24 static ASL letters.

Stage 1 (head) trains only the new output layer while the backbone and its BatchNorm
statistics stay frozen. Stage 2 (finetune) trains every layer at a lower learning rate.
The epoch with the lowest validation loss is checkpointed and evaluated once on test.

Run from the repository root after `python data_processing.py`:
    python train_resnet.py               train both stages, then evaluate on test
    python train_resnet.py --eval-only   evaluate the saved checkpoint on test without training

If the checkpoint and results.json of a finished run already exist, the run loads them instead of
training again (train_or_load); pass --retrain to train anyway.
"""

import argparse
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

import src.ensf519_final_project as asl

PRETRAINED_DESCRIPTION = "ResNet-18, ImageNet-pretrained, fine-tuned"
RANDOM_INIT_DESCRIPTION = "ResNet-18, random initialization"
REQUIRED_TRAINING_SPLITS = ("train", "val", "test")


class Stage(Enum):
    """The two training stages."""

    HEAD = "head"
    FINETUNE = "finetune"


@dataclass(frozen=True)
class StageConfig:
    """Settings of one training stage."""

    stage: Stage
    epochs: int
    learning_rate: float
    freeze_backbone: bool


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Return the command-line settings, read from `argv` (default: sys.argv)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/asl_alphabet"),
        help="folder containing train.csv, val.csv, and test.csv",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("output/resnet18/resnet18_best.pt"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/resnet18"))
    parser.add_argument("--image-size-px", type=int, default=224, help="square input size in pixels")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--head-epochs", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=519)
    parser.add_argument(
        "--extra-eval-splits",
        nargs="*",
        default=["test_official"],
        help="other {name}.csv files in --data-dir to evaluate after test, if they exist",
    )
    parser.add_argument("--eval-only", action="store_true", help="evaluate --checkpoint on test without training")
    parser.add_argument("--no-pretrained", action="store_true", help="start from random weights instead of ImageNet")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="train even if --checkpoint and --results-dir already hold a finished run",
    )
    return parser.parse_args(argv)


def check_inputs(args: argparse.Namespace) -> None:
    """Exit with a clear message if the data or settings cannot produce a run."""
    needed = ("test",) if args.eval_only else REQUIRED_TRAINING_SPLITS
    missing = [s for s in needed if not (args.data_dir / f"{s}.csv").is_file()]
    if missing:
        raise SystemExit(
            f"Missing {', '.join(f'{s}.csv' for s in missing)} in {args.data_dir}. "
            "Run `python data_processing.py` first."
        )
    if not args.eval_only and args.head_epochs + args.finetune_epochs < 1:
        raise SystemExit("--head-epochs plus --finetune-epochs must be at least 1.")
    if args.eval_only and not args.checkpoint.is_file():
        raise SystemExit(f"No checkpoint at {args.checkpoint}. Train first or pass --checkpoint.")


def train_stage(
    model: torch.nn.Module,
    config: StageConfig,
    *,
    loaders: tuple[DataLoader[Any], DataLoader[Any]],
    device: torch.device,
    weight_decay: float,
    first_epoch: int,
    best: asl.BestCheckpoint,
) -> tuple[list[asl.EpochRecord], list[float]]:
    """Train one stage and return its epoch records and per-step training losses."""
    train_loader, val_loader = loaders
    if config.freeze_backbone:
        asl.freeze_backbone(model)
    else:
        asl.unfreeze_all(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs * len(train_loader))
    after_train_mode = asl.set_batchnorm_eval if config.freeze_backbone else None

    print(
        f"\n=== Stage {config.stage.value}: {config.epochs} epochs, lr {config.learning_rate}, "
        f"{asl.count_parameters(model, trainable_only=True):,} trainable parameters"
    )
    records: list[asl.EpochRecord] = []
    step_losses: list[float] = []
    for epoch in range(first_epoch, first_epoch + config.epochs):
        start_s = time.perf_counter()
        train = asl.train_one_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            after_train_mode=after_train_mode,
        )
        val = asl.evaluate(model, val_loader, device)
        record = asl.EpochRecord(
            epoch=epoch,
            stage=config.stage.value,
            train_loss=train.mean_loss,
            train_accuracy_on_augmented=train.accuracy_on_augmented,
            val_loss=val.mean_loss,
            val_accuracy=val.accuracy,
            duration_s=time.perf_counter() - start_s,
        )
        records.append(record)
        step_losses.extend(train.step_losses)
        saved = best.update(model, epoch, val.mean_loss, val.accuracy)
        print(
            f"epoch {epoch:2d} [{config.stage.value:8s}] train loss {train.mean_loss:.4f} "
            f"acc {train.accuracy_on_augmented:.4f} | val loss {val.mean_loss:.4f} acc {val.accuracy:.4f} | "
            f"{record.duration_s:.0f}s" + ("  <- best, saved" if saved else "")
        )
    return records, step_losses


def train(
    model: torch.nn.Module, args: argparse.Namespace, device: torch.device, info: asl.CheckpointInfo
) -> dict[str, Any]:
    """Run both stages, write history and curves, and return the training summary."""
    train_loader = asl.get_loader(
        str(args.data_dir), "train", args.batch_size, asl.get_train_transform(args.image_size_px)
    )
    val_loader = asl.get_loader(str(args.data_dir), "val", args.batch_size, asl.get_eval_transform(args.image_size_px))
    print(f"Train {len(train_loader.dataset):,} images, val {len(val_loader.dataset):,} images")

    stages = [
        StageConfig(Stage.HEAD, args.head_epochs, args.head_lr, freeze_backbone=True),
        StageConfig(Stage.FINETUNE, args.finetune_epochs, args.finetune_lr, freeze_backbone=False),
    ]
    best = asl.BestCheckpoint(info, args.checkpoint)
    records: list[asl.EpochRecord] = []
    step_losses: list[float] = []
    stage_start_epochs: list[int] = []
    head_trainable = 0
    start_s = time.perf_counter()
    for config in stages:
        if config.epochs == 0:
            continue
        stage_start_epochs.append(len(records) + 1)
        stage_records, stage_losses = train_stage(
            model,
            config,
            loaders=(train_loader, val_loader),
            device=device,
            weight_decay=args.weight_decay,
            first_epoch=len(records) + 1,
            best=best,
        )
        if config.stage is Stage.HEAD:
            head_trainable = asl.count_parameters(model, trainable_only=True)
        records.extend(stage_records)
        step_losses.extend(stage_losses)
    training_minutes = (time.perf_counter() - start_s) / 60

    asl.write_history(records, step_losses, args.results_dir)
    asl.plot_history(
        records, args.results_dir / "curves.png", "ResNet-18: head only, then full fine-tuning", stage_start_epochs[1:]
    )
    print(
        f"\nTraining took {training_minutes:.1f} min; best epoch {best.epoch} "
        f"(val loss {best.val_loss:.4f}, val acc {best.val_accuracy:.4f})"
    )
    return {
        "training_minutes": training_minutes,
        "head_stage_trainable_parameters": head_trainable,
        "best_epoch": best.epoch,
        "best_val_loss": best.val_loss,
        "best_val_accuracy": best.val_accuracy,
    }


def evaluate_splits(model: torch.nn.Module, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    """Evaluate on test and on every existing extra split; write test predictions and the confusion matrix."""
    class_names = list(asl.STATIC_LETTERS)
    transform = asl.get_eval_transform(args.image_size_px)
    test = asl.evaluate(model, asl.get_loader(str(args.data_dir), "test", args.batch_size, transform), device)
    metrics = asl.classification_metrics(test.labels, test.predictions, class_names)
    confused = asl.most_confused_pairs(test.labels, test.predictions, class_names)
    asl.write_test_predictions(test.labels, test.predictions, class_names, args.results_dir)
    asl.plot_confusion_matrix(
        test.labels,
        test.predictions,
        class_names,
        args.results_dir / "confusion_matrix.png",
        f"ResNet-18 test confusion matrix (accuracy {metrics['accuracy']:.3f})",
    )
    print(
        f"\nTest: accuracy {metrics['accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}, "
        f"loss {test.mean_loss:.4f} ({len(test.labels):,} images)"
    )
    print(
        "Most confused (true -> predicted):",
        ", ".join(f"{p['true']}->{p['predicted']} ({p['count']})" for p in confused) or "none",
    )

    extra: dict[str, Any] = {}
    for split in args.extra_eval_splits:
        if not (args.data_dir / f"{split}.csv").is_file():
            continue
        dataset = asl.ASLDataset(str(args.data_dir), split, transform=transform)
        result = asl.evaluate(model, DataLoader(dataset, batch_size=args.batch_size, shuffle=False), device)
        extra[split] = {"accuracy": result.accuracy, "num_images": len(result.labels)}
        print(f"{split}: accuracy {result.accuracy:.4f} ({len(result.labels)} images)")

    speed = asl.forward_pass_images_per_second(model, device, args.image_size_px, args.batch_size)
    print(f"Forward pass: {speed:.0f} images/s at batch size {args.batch_size} on {device}")
    return {
        "test": {"loss": test.mean_loss, "num_images": len(test.labels), **metrics, "most_confused": confused},
        "extra_splits": extra,
        "forward_pass_images_per_second": speed,
        "forward_pass_batch_size": args.batch_size,
    }


def will_load(args: argparse.Namespace) -> bool:
    """Return whether this run loads its checkpoint instead of training.

    That is the case with --eval-only, or when --checkpoint and results.json both exist (a finished run)
    and --retrain is not given. A run that stopped early leaves a checkpoint but no results.json, so it
    trains again from the start.
    """
    finished = args.checkpoint.is_file() and (args.results_dir / asl.RESULTS_FILE).is_file()
    return bool(args.eval_only or (finished and not args.retrain))


def train_or_load(
    model: torch.nn.Module, args: argparse.Namespace, device: torch.device, info: asl.CheckpointInfo
) -> dict[str, Any]:
    """Train the model and save its best checkpoint, or load the checkpoint of a finished run.

    Returns the training summary: freshly measured when training, read from results.json when loading.
    """
    results_path = args.results_dir / asl.RESULTS_FILE
    if will_load(args):
        if not args.eval_only:
            print(f"Found a finished run in {args.results_dir}; loading {args.checkpoint} (--retrain to train again)")
        summary: dict[str, Any] = asl.read_json(results_path) if results_path.is_file() else {}
        return summary

    asl.write_json(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, args.results_dir / asl.CONFIG_FILE
    )
    description = RANDOM_INIT_DESCRIPTION if args.no_pretrained else PRETRAINED_DESCRIPTION
    return {
        "model": description,
        "architecture": info.architecture,
        "total_parameters": asl.count_parameters(model),
        **train(model, args, device, info),
    }


def main(argv: list[str] | None = None) -> None:
    """Train or load the model, evaluate the best checkpoint, and write results.json."""
    args = parse_args(argv)
    check_inputs(args)
    asl.seed_everything(args.seed)
    device = asl.get_device()
    info = asl.CheckpointInfo(asl.ARCHITECTURE_NAME, list(asl.STATIC_LETTERS), args.image_size_px)
    environment = asl.environment_info(device)
    print("Device:", environment["device"])

    model = asl.build_resnet18(len(info.class_names), pretrained=not (args.no_pretrained or will_load(args)))
    model = model.to(device)
    summary = train_or_load(model, args, device, info)

    checkpoint_epoch = asl.load_checkpoint(model, info, args.checkpoint, device)
    summary.update(evaluate_splits(model, args, device), checkpoint_epoch=checkpoint_epoch, environment=environment)
    asl.write_json(summary, args.results_dir / asl.RESULTS_FILE)
    print("Saved results to", args.results_dir)


if __name__ == "__main__":
    main()
