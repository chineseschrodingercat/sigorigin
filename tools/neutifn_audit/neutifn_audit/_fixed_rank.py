"""Numerical functions from the project score_bridge/score_attribution.py."""
from math import comb
import numpy as np
from scipy.stats import rankdata

def score_panel(target_counts, sorted_other):
    """Return mean midrank over target genes, ties with all background genes included."""
    target_counts = np.atleast_2d(target_counts)
    less = np.searchsorted(sorted_other, target_counts, side="left")
    at_most = np.searchsorted(sorted_other, target_counts, side="right")
    own_ranks = rankdata(target_counts, axis=1, method="average")
    return (0.5 * (less + at_most) + own_ranks).mean(axis=1) / (len(sorted_other) + target_counts.shape[1])


def attribute(profile, target):
    whole = profile.sum(axis=0)
    target_profile = profile[:, target]
    n = len(target_profile)
    masks = (np.arange(2**n)[:, None] & (1 << np.arange(n))) != 0
    outside = np.ones(len(whole), dtype=bool)
    outside[target] = False
    sorted_other = np.sort(whole[outside])
    # Bound the temporary matrices when many targets or lineages are supplied.
    batch = max(1, 500_000 // len(target))
    scores = np.concatenate([score_panel(masks[i:i+batch] @ target_profile, sorted_other)
                             for i in range(0, len(masks), batch)])
    size = masks.sum(axis=1)
    weights = np.array([1 / (n * comb(n - 1, q)) for q in range(n)])
    components = np.zeros(n)
    for k in range(n):
        without = np.flatnonzero(~masks[:, k])
        components[k] = ((scores[without | (1 << k)] - scores[without]) * weights[size[without]]).sum()
    total_gain = scores[-1] - scores[0]
    assert np.isclose(components.sum(), total_gain, atol=1e-12) and components.min() >= -1e-12
    assert np.isclose(scores[-1], rankdata(whole)[target].mean() / len(whole), atol=1e-12)
    null = whole.copy()
    null[target] = 0
    assert np.isclose(scores[0], rankdata(null)[target].mean() / len(null), atol=1e-12)
    double_scores = score_panel(whole[target] + target_profile, sorted_other) - scores[-1]
    double_first = whole.copy()
    double_first[target] += target_profile[0]
    direct_double = rankdata(double_first)[target].mean() / len(whole) - scores[-1]
    assert np.isclose(direct_double, double_scores[0], atol=1e-12)
    return scores[0], scores[-1], components, double_scores
