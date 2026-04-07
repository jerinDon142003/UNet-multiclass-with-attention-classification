# Role on dataset
# - Load your image
# - Load the matching mask
# - Convert them to Tensors
# - Return them in a format the model understands

# Read filenames, join folder paths and Navigate directories.
import os

import cv2

# Need to convert images to tensors
import torch

# we must inherit from Dataset so that PyTorch can work with our custom dataset.
from torch.utils.data import Dataset
import numpy as np


class SegamentationDataset(Dataset):
    # Points to the image_dirctory and the masks_directory.
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        # os.listdir() loads all file names only file name not file path from a directory and stores them inside your class for later use.
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        # Every time DataLoader asks for a batch, this function is called.
        # This create something like image_path= "data/images/1.png"
        # os.path.join() is used because it automatically uses correct slashes, works both on windows, linus and even mac.

        image_name = self.images[index]

        img_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, image_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, 0)
        if np.random.rand() > 0.5:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)

        if np.random.rand() > 0.5:
            alpha = 0.8 + 0.4 * np.random.rand()
            image = np.clip(image * alpha, 0, 255).astype(np.uint8)

        image = image / 255.0
        image = torch.tensor(image).permute(2, 0, 1).float()

        mask = torch.tensor(mask).long()
        # Convert the image and mask to Pytorch tensors

        return image, mask
