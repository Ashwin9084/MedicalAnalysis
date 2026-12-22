import time

import numpy as np
import torch
import torch.nn as nn
from torchmetrics.classification import MultilabelAUROC

def get_device():
    """'cuda' if an NVIDIA GPU is available, else 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_amp_dtype(device):
    """Mixed precision: 16-bit numbers on GPUs, off on CPU (black box for now)."""
    if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16         # newer GPUs (RTX 30xx/40xx, A100)
    if device == "cuda":
        return torch.float16          # older GPUs (Colab's T4)
    return None                       # CPU: plain 32-bit


#@torch.no_grad()  ### decorator
def predict_probs(model, loader, device):
    """Sigmoid probabilities and true labels for a whole loader, as numpy arrays."""
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for b in loader:
            probs.append(torch.sigmoid(model(b["image"].to(device))).float().cpu())
            labels.append(b["label"])
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()

def predict(model, images, device, batch_size=1024):
    """Sigmoid probabilities for a stack of uint8 images (N, H, W), shape (N, 14). No labels needed.

    The drift lecture's helper: in deployment there is no DataLoader of labelled data, just new images.
    """
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            x = torch.tensor(images[i:i + batch_size], dtype=torch.float32).unsqueeze(1).to(device) / 255.0
            out.append(torch.sigmoid(model(x)).float().cpu())
    return torch.cat(out).numpy()

def evaluate(model, loader, device):
    """Per-finding AUROC (numpy array of 14) and their mean."""
    probs, labels = predict_probs(model, loader, device)
    per_label = MultilabelAUROC(num_labels=labels.shape[1], average=None)(
        torch.tensor(probs), torch.tensor(labels).int()
    ).numpy()
    return per_label, float(per_label.mean())



def fit(model, train_loader, val_loader, epochs, lr, device):
    """The lecture 5 training loop, plus mixed precision and a timer. Returns the minutes taken."""
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    amp_dtype = get_amp_dtype(device)
    scaler = torch.amp.GradScaler(enabled=(amp_dtype == torch.float16))   # only active with float16
    start = time.time()


    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n_seen = 0.0, 0

        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = criterion(model(x), y)              # 1. forward   2. loss

            optimizer.zero_grad(set_to_none=True)          # 3. clear old gradients
            scaler.scale(loss).backward()                  # 4. backward
            scaler.step(optimizer)                         # 5. update weights
            scaler.update()

            total_loss += loss.item() * len(x)
            n_seen += len(x)

        _, val_auroc = evaluate(model, val_loader, device)
                        
        ### if val_auroc is the biggest so far
        ## call the save_function here
        minutes = (time.time() - start) / 60
        print(f"epoch {epoch}/{epochs} | train loss {total_loss / n_seen:.4f} | val AUROC {val_auroc:.3f} | {minutes:.1f} min")

    return (time.time() - start) / 60