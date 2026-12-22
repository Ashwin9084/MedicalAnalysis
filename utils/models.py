import torch
import torch.nn as nn


### For Densenet
import torch.nn.functional as F
from torchvision import models



class LinearChestClassifier(nn.Module):
    """Lecture 5: one weighted sum of all pixels, plus a bias, per finding."""

    def __init__(self, n_pixels=28 * 28, n_labels=14):
        super().__init__()
        self.head = nn.Linear(n_pixels, n_labels)

    def forward(self, x):                        # x: (B, 1, 28, 28)
        return self.head(x.flatten(start_dim=1)) # -> (B, 14) logits
    


class SmallCNN(nn.Module):
    """Lecture 6: three convolution blocks, then a linear head."""

    def __init__(self, n_labels=14):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),   # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),   # 14 -> 7
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),                                                                         # 7x7 -> 1x1
        )
        self.head = nn.Linear(128, n_labels)

    def forward(self, x):                        # x: (B, 1, H, W)
        x = self.features(x).flatten(1)          # -> (B, 128)
        return self.head(x)                      # -> (B, 14) logits


MODELS = {
    "linear": LinearChestClassifier,
    "cnn": SmallCNN
}


def init_head_(model, prevalence):
    """Smart init (lecture 5): every output starts at its finding's prevalence.

    prevalence: tensor of shape (14,), the fraction of training X-rays with each finding.
    """
    with torch.no_grad():
        model.head.bias.copy_(torch.log(prevalence / (1 - prevalence)))

def n_params(model):
    """Number of trainable numbers in the model."""
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(model, name, path, **info): ## name = "model1"
    """Save the weights together with the model name, so load_checkpoint can rebuild it."""
    torch.save({"model": name, "state_dict": model.state_dict(), **info}, path)


def build_model(name):
    """Create a fresh model from its name in MODELS."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {list(MODELS)}")
    return MODELS[name]()

def load_checkpoint(path, device="cpu"):
    """Rebuild a model saved by save_checkpoint, in eval mode. Returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["model"])
    
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


if __name__ == "__main__":
    x = torch.rand(32, 1, 28, 28) ##3 test input
    model = LinearChestClassifier()
    logits = model(x)
    print(logits.shape)