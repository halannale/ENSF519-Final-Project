"""ResNet-18 pretrained on ImageNet, with a new output layer for the static ASL letters."""

from torch import nn
from torchvision.models import ResNet, ResNet18_Weights, resnet18

from .utils import STATIC_LETTERS

ARCHITECTURE_NAME = "resnet18"
HEAD_PARAMETER_PREFIX = "fc."


def build_resnet18(num_classes: int = len(STATIC_LETTERS), *, pretrained: bool = True) -> ResNet:
    """Return ResNet-18 with its 1000-way ImageNet layer `fc` replaced by a `num_classes`-way layer.

    With `pretrained=False` every weight is randomly initialized.
    The model maps (batch, 3, height, width) images to logits of shape (batch, num_classes).
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def freeze_backbone(model: ResNet) -> None:
    """Freeze every parameter except those of the output layer `fc`."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(HEAD_PARAMETER_PREFIX)


def unfreeze_all(model: nn.Module) -> None:
    """Make every parameter trainable."""
    for parameter in model.parameters():
        parameter.requires_grad = True


def set_batchnorm_eval(model: nn.Module) -> None:
    """Switch every BatchNorm layer to eval mode, so its running mean and variance stay fixed."""
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
