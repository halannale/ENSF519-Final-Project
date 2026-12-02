"""Checkpoints that store the weights together with the settings needed to load them correctly."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


@dataclass(frozen=True)
class CheckpointInfo:
    """Settings a checkpoint was trained with; loading fails if they do not match."""

    architecture: str
    class_names: list[str]
    image_size_px: int


def save_checkpoint(model: nn.Module, info: CheckpointInfo, epoch: int, val_loss: float, path: Path) -> None:
    """Save the model weights, `info`, and the epoch and validation loss they came from."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": info.architecture,
            "class_names": info.class_names,
            "image_size_px": info.image_size_px,
            "epoch": epoch,
            "val_loss": val_loss,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_checkpoint(model: nn.Module, expected: CheckpointInfo, path: Path, device: torch.device) -> int:
    """Load weights into `model` and return their epoch.

    Raises FileNotFoundError if `path` is missing, and ValueError if the checkpoint
    was trained with a different architecture, class list, or image size.
    """
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}; train first or pass --checkpoint.")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    found = CheckpointInfo(checkpoint["architecture"], checkpoint["class_names"], checkpoint["image_size_px"])
    if found != expected:
        raise ValueError(f"Checkpoint {path} was trained with {found}, but this run uses {expected}.")
    model.load_state_dict(checkpoint["state_dict"])
    return int(checkpoint["epoch"])


class BestCheckpoint:
    """Saves the model whenever its validation loss is lower than every earlier epoch's."""

    def __init__(self, info: CheckpointInfo, path: Path) -> None:
        """Track the best epoch of a run whose checkpoints are written to `path`."""
        self.info = info
        self.path = path
        self.val_loss = float("inf")
        self.val_accuracy: float | None = None
        self.epoch: int | None = None

    def update(self, model: nn.Module, epoch: int, val_loss: float, val_accuracy: float) -> bool:
        """Save the model if `val_loss` is the lowest so far; return whether it was saved."""
        if val_loss >= self.val_loss:
            return False
        self.val_loss, self.val_accuracy, self.epoch = val_loss, val_accuracy, epoch
        save_checkpoint(model, self.info, epoch, val_loss, self.path)
        return True
