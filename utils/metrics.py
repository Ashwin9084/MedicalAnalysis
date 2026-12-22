import numpy as np
from scipy.stats import chisquare, ks_2samp
from sklearn.metrics import roc_auc_score


def mean_auroc(probs, labels):
    """Mean AUROC over the findings that have both positives and negatives in this sample."""
    keep = [k for k in range(labels.shape[1]) if 0 < labels[:, k].sum() < len(labels)]
    return float(np.mean([roc_auc_score(labels[:, k], probs[:, k]) for k in keep]))


def ecdf(values):
    """Sorted values and the fraction of the sample at or below each one (for plotting the KS picture)."""
    v = np.sort(values)
    return v, np.arange(1, len(v) + 1) / len(v)

def ks_statistic(a, b):
    """Kolmogorov-Smirnov statistic: biggest vertical gap between the two empirical CDFs."""
    return float(ks_2samp(a, b).statistic)

def top_finding_counts(probs):
    """How many X-rays have each finding as the model's single most likely one (one count per finding)."""
    return np.bincount(probs.argmax(axis=1), minlength=probs.shape[1])


def chi2_statistic(ref_counts, cur_counts):
    """Chi-squared statistic: current counts vs the counts the reference proportions predict (goodness of fit)."""
    ref_counts, cur_counts = np.asarray(ref_counts, float), np.asarray(cur_counts, float)
    keep = ref_counts > 0                                                   # categories seen in the reference
    expected = ref_counts[keep] / ref_counts[keep].sum() * cur_counts[keep].sum()
    return float(chisquare(cur_counts[keep], f_exp=expected).statistic)


