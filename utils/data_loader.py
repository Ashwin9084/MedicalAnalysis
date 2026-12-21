import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# The repo root is two levels up from this file: utils/data_loader.py -> utils/ -> MedicalAnalysis/
# Building paths from here means they work no matter which folder Python is started in.

ROOT = str(Path(__file__).resolve().parent.parent) # "C:\Users\ashwi\OneDrive\Documents\Scripts\MedicalAnalysis"
DATA_ROOT = os.path.join(ROOT, "data", "source")

def load_images(root=DATA_ROOT, size=None, download=True):
    """Load ChestMNIST as numpy arrays.

    Returns a dict with train_x, train_y, val_x, val_y, test_x, test_y (uint8) and LABELS (14 names).
    size=None gives the 28 x 28 version; size=64, 128 or 224 gives the larger MedMNIST+ versions.
    Downloads the file into `root` the first time if it is missing.
    """
    from medmnist import ChestMNIST, INFO

    name = "chestmnist.npz" if size in (None, 28) else f"chestmnist_{size}.npz"
    path = os.path.join(root, name)
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        os.makedirs(root, exist_ok=True)
        kwargs = {} if size in (None, 28) else {"size": size}
        ChestMNIST(split="train", download=True, root=root, **kwargs)

    data = np.load(path)
    out = {f"{split}_{k}": data[f"{split}_{'images' if k == 'x' else 'labels'}"]
           for split in ("train", "val", "test") for k in ("x", "y")}
    out["LABELS"] = list(INFO["chestmnist"]["label"].values())
    return out

class ChestXrayDataset(Dataset):
    """Images (N, H, W) uint8 and labels (N, 14) uint8 -> {"image": (1, H, W) float 0..1, "label": (14,) float}."""

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = torch.tensor(self.images[i], dtype=torch.float32).unsqueeze(0) / 255.0
        label = torch.tensor(self.labels[i], dtype=torch.float32)
        return {"image": img, "label": label}


def make_loaders(d, batch_size=128, eval_batch_size=512):
    """Train / val / test DataLoaders from the dict returned by load_images()."""
    return (
        DataLoader(ChestXrayDataset(d["train_x"], d["train_y"]), batch_size=batch_size, shuffle=True),
        DataLoader(ChestXrayDataset(d["val_x"], d["val_y"]), batch_size=eval_batch_size, shuffle=False),
        DataLoader(ChestXrayDataset(d["test_x"], d["test_y"]), batch_size=eval_batch_size, shuffle=False),
    )
    


if __name__ == "__main__":
    data = load_images()
    print(data.keys())  
    train_dataset = ChestXrayDataset(data['train_x'], data['train_y'])
    # print(train_dataset[0])
    train_loader, val_loader, test_loader = make_loaders(data)
    # print(next(iter(train_loader)))
    print(next(iter(train_loader))['image'].shape)
    
        