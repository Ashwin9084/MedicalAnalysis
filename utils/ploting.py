"""Reusable plotting functions."""
import matplotlib.pyplot as plt
import numpy as np

from utils.metrics import ecdf


def show_grid(images, labels=None, label_names=None, n=16, title=""):
    """Show the first `n` images in two rows, titled with their findings when labels are given."""
    fig, axes = plt.subplots(2, n // 2, figsize=(16, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
        if labels is not None and label_names is not None:
            names = [label_names[j] for j in np.where(labels[i] == 1)[0]]
            ax.set_title("\n".join(names) if names else "no finding", fontsize=8)
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_distributions(samples, bins=60, xlabel=""):
    """Overlaid histograms. `samples` is a dict {name: 1-D array}."""
    plt.figure(figsize=(7, 3.5))
    for name, values in samples.items():
        plt.hist(values, bins=bins, alpha=0.5, density=True, label=name)
    plt.xlabel(xlabel)
    plt.legend()
    plt.show()


def plot_ecdfs(samples, xlabel=""):
    """Empirical CDF staircases, the picture behind the KS test. `samples` is a dict {name: 1-D array}."""
    plt.figure(figsize=(7, 4))
    for name, values in samples.items():
        v, f = ecdf(values)
        plt.step(v, f, where="post", label=name)
    plt.xlabel(xlabel)
    plt.ylabel("fraction at or below")
    plt.legend()
    plt.show()