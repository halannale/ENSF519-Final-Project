"""Dataset and DataLoaders for ASL Alphabet"""

import os

from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .utils import read_rows

class ASLDataset(Dataset):
    """Loads ASL Alphabet images in {split}.csv."""

    def __init__(self, data_dir, split, transform=None):
        self.data_dir = data_dir
        self.rows = read_rows(os.path.join(data_dir, f"{split}.csv"))
        self.transform = transform

    def __len__(self):
        """Return the number of images."""
        return len(self.rows)

    def __getitem__(self, index):
        """Return image `index` and its class.

        outputs:
            image: the RGB image after self.transform (a PIL image if
                self.transform is None)
            label: int, the ClassId of the image
        """
        image, label = None, None
        row = self.rows[index]
        image = Image.open(os.path.join(self.data_dir, row["Path"])).convert('RGB')
        label = int(row["ClassId"])

        if self.transform is not None:
            image = self.transform(image)

        return image, label

def get_loader(data_dir, split, batch_size, transform):
    """Create the DataLoader.

    args:
        data_dir: directory containing train.csv, val.csv, and test.csv
        split: "train", "val", or "test"
        batch_size: number of images per batch
        transform: the transform applied to every image
    outputs:
        loader: a DataLoader that returns batches (images, labels), where
            labels has shape (batch_size,)
    """
    loader = None
    dataset = ASLDataset(
        data_dir=data_dir,
        split=split,
        transform=transform
    )
    
    if split == "train":
        loader = DataLoader(dataset, shuffle=True, batch_size=batch_size, num_workers=2, persistent_workers=True, pin_memory=True)
    if split == "val":
        loader = DataLoader(dataset, shuffle=False, batch_size=batch_size, num_workers=2, persistent_workers=True, pin_memory=True)
    if split == "test":
        loader = DataLoader(dataset, shuffle=False, batch_size=batch_size, num_workers=0, persistent_workers=False)

    return loader
