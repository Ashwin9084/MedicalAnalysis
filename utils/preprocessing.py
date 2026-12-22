import numpy as np
import torch


def normalize_images(images):
    """uint8 images (N, H, W) -> float tensor (N, 1, H, W) with values 0..1, ready for a model."""
    return torch.tensor(images, dtype=torch.float32).unsqueeze(1) / 255.0


def brightness(images):
    """Average pixel value of each image: one number per X-ray (the cheapest appearance signal)."""
    return images.mean(axis=(1, 2))

###

def darker(images, factor=0.7):
    """New scanner: every pixel multiplied by `factor`."""
    return np.clip(images.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def low_contrast(images, factor=0.6):
    """Washed-out images: pull every pixel towards that image's own average."""
    x = images.astype(np.float32)
    mean = x.mean(axis=(1, 2), keepdims=True)
    return np.clip(mean + (x - mean) * factor, 0, 255).astype(np.uint8)


def noisy(images, sigma=20, seed=0):
    """Grainier detector: add Gaussian noise with standard deviation `sigma`."""
    rng = np.random.default_rng(seed)
    x = images.astype(np.float32) + rng.normal(0, sigma, images.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def flipped(images):
    """Left-right mirror."""
    return images[:, :, ::-1].copy()


def patient_mix(images, labels, finding_index, rate=0.4, n=10_000, seed=0):
    """Resample so that `rate` of X-rays have the finding at `finding_index`. Images are untouched."""
    rng = np.random.default_rng(seed)
    pos = np.where(labels[:, finding_index] == 1)[0]
    neg = np.where(labels[:, finding_index] == 0)[0]
    idx = np.concatenate([rng.choice(pos, int(n * rate)), rng.choice(neg, n - int(n * rate))])
    return images[idx], labels[idx]