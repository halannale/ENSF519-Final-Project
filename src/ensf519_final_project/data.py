"""Dataset and DataLoaders for ASL Alphabet"""

import os

from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .utils import read_rows

class ASLDatasest(Dataset):
    """Return the (image, label) pairs listed in {split}.csv."""

    def __init__(self, data_dir, split, transform=None):
        self.data_dir = data_dir
        self.rows = read_rows(os.path.join(data_dir, f"{split}.csv"))
        self.transform = transform

    def __len__(self):
        """Return the number of images."""
        num_images = None
        ####################################
        # Your implementation starts here. #
        ####################################
        num_images = len(self.rows)
        ##################################
        # Your implementation ends here. #
        ##################################
        return num_images

    def __getitem__(self, index):
        """Return image `index` and its class.

        outputs:
            image: the RGB image after self.transform (a PIL image if
                self.transform is None)
            label: int, the ClassId of the image
        """
        image, label = None, None
        ####################################
        # Your implementation starts here. #
        ####################################
        row = self.rows[index]
        image = Image.open(os.path.join(self.data_dir, row["Path"])).convert('RGB')
        label = int(row["ClassId"])

        if self.transform is not None:
            image = self.transform(image)
        ##################################
        # Your implementation ends here. #
        ##################################
        return image, label