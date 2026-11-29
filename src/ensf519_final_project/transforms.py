"""Image transforms for training and evaluation."""

from torchvision import transforms
from torchvision.transforms import InterpolationMode

# ImageNet statistics, used for both models so preprocessing is identical
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(image_size=128):
    """Augmented transform for the training split (no horizontal flip)."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomRotation(10, interpolation=InterpolationMode.BILINEAR, fill=(124, 116, 104)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transform(image_size=128):
    """Deterministic transform for the val and test splits."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])