"""Model-independent training and evaluation loops."""

import random
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader


class EpochStats(NamedTuple):
    """Training statistics of one epoch."""

    mean_loss: float
    accuracy_on_augmented: float
    step_losses: list[float]


class EvalResult(NamedTuple):
    """Loss, accuracy, and per-image predictions on one split, in loader order."""

    mean_loss: float
    accuracy: float
    predictions: npt.NDArray[np.int64]
    labels: npt.NDArray[np.int64]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch, and request deterministic cuDNN kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA if available, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    """Return the number of parameters, or only of those with requires_grad when trainable_only."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    *,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    device: torch.device,
    after_train_mode: Callable[[nn.Module], None] | None = None,
) -> EpochStats:
    """Train for one epoch with cross-entropy loss, stepping the scheduler after every batch.

    `after_train_mode` runs right after `model.train()`, before the first batch.
    Accuracy is measured on the augmented training images.
    """
    model.train()
    if after_train_mode is not None:
        after_train_mode(model)

    loss_sum = 0.0
    num_correct = 0
    num_images = 0
    step_losses: list[float] = []
    for batch_images, batch_labels in loader:
        images, labels = batch_images.to(device), batch_labels.to(device)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        batch_loss = loss.item()
        batch_size = labels.shape[0]
        loss_sum += batch_loss * batch_size
        num_correct += int((logits.argmax(dim=1) == labels).sum().item())
        num_images += batch_size
        step_losses.append(batch_loss)

    return EpochStats(loss_sum / num_images, num_correct / num_images, step_losses)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader[tuple[torch.Tensor, int]], device: torch.device) -> EvalResult:
    """Return the mean cross-entropy loss, accuracy, predictions, and labels over a loader."""
    model.eval()
    loss_sum = 0.0
    all_predictions: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for batch_images, batch_labels in loader:
        images, labels = batch_images.to(device), batch_labels.to(device)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        all_predictions.append(logits.argmax(dim=1).cpu())
        all_labels.append(labels.cpu())

    predictions = torch.cat(all_predictions).numpy()
    true_labels = torch.cat(all_labels).numpy()
    return EvalResult(
        mean_loss=loss_sum / len(true_labels),
        accuracy=float((predictions == true_labels).mean()),
        predictions=predictions,
        labels=true_labels,
    )
