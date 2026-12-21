"""Confidence intervals and paired tests."""
import numpy as np
from scipy.stats import binomtest


def bootstrap_ci(values, patients, n_boot=1000, seed=2026):
    """Mean with a 95% bootstrap interval that resamples PATIENTS, not records."""
    values = np.asarray(values, float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    _, group = np.unique(np.asarray(patients).astype(str), return_inverse=True)
    sums, counts = np.bincount(group, values), np.bincount(group)
    draw = np.random.default_rng(seed).integers(0, len(sums), (n_boot, len(sums)))
    means = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return float(values.mean()), *map(float, np.percentile(means, [2.5, 97.5]))


def paired_bootstrap(difference, patients, rng, n_boot=100_000, chunk=5000):
    """Mean paired difference, its 95% interval and a two-sided p-value, resampling PATIENTS (in chunks, to save memory)."""
    _, group = np.unique(np.asarray(patients).astype(str), return_inverse=True)
    sums, counts = np.bincount(group, np.asarray(difference, float)), np.bincount(group)
    means = []
    for _ in range(0, n_boot, chunk):
        draw = rng.integers(0, len(sums), (chunk, len(sums)))
        means.append(sums[draw].sum(axis=1) / counts[draw].sum(axis=1))
    means = np.concatenate(means)
    p = min(1.0, 2 * (min((means <= 0).sum(), (means >= 0).sum()) + 1) / (len(means) + 1))
    return float(sums.sum() / counts.sum()), *map(float, np.percentile(means, [2.5, 97.5])), p


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on paired correct/incorrect results."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b, 0.5).pvalue)


def holm(pvalues):
    """Holm-adjusted p-values, in the original order."""
    order, adjusted, running = np.argsort(pvalues), np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    observed = (a == b).mean()
    expected = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return 1.0 if expected == 1 else float((observed - expected) / (1 - expected))
