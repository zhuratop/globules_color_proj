"""Paired inference on binary Macro F1 differences for a fixed test set."""

from math import comb

import numpy as np


def macro_f1_from_counts(fp, tp, n0, n1):
    tn = n0 - fp
    return tp / (n1 + tp + fp) + tn / (n0 + tn + n1 - tp)


def paired_comparison(y, model, reference, seed, draws=10_000):
    """Exact two-sided swap test and stratified paired percentile bootstrap CI."""
    y, model, reference = (np.asarray(array) for array in (y, model, reference))
    a, b = ([array[y == label] for label in (0, 1)] for array in (model, reference))
    n0, n1 = map(len, a)
    observed = float(macro_f1_from_counts(a[0].sum(), a[1].sum(), n0, n1)
                     - macro_f1_from_counts(b[0].sum(), b[1].sum(), n0, n1))
    # Among discordant pairs within each true class, the count assigned to A is
    # binomial under independent swaps. Enumerating those counts is exact.
    both = [int(np.count_nonzero(left & right)) for left, right in zip(a, b)]
    discordant = [int(np.count_nonzero(left != right)) for left, right in zip(a, b)]
    extreme = 0
    for k0 in range(discordant[0] + 1):
        for k1 in range(discordant[1] + 1):
            fa = macro_f1_from_counts(both[0] + k0, both[1] + k1, n0, n1)
            fb = macro_f1_from_counts(both[0] + discordant[0] - k0, both[1] + discordant[1] - k1, n0, n1)
            if abs(fa - fb) + 1e-12 >= abs(observed):
                extreme += comb(discordant[0], k0) * comb(discordant[1], k1)
    rng = np.random.default_rng(seed)
    ix0 = rng.integers(n0, size=(draws, n0))
    ix1 = rng.integers(n1, size=(draws, n1))
    delta = (macro_f1_from_counts(a[0][ix0].sum(1), a[1][ix1].sum(1), n0, n1)
             - macro_f1_from_counts(b[0][ix0].sum(1), b[1][ix1].sum(1), n0, n1))
    lo, hi = np.quantile(delta, [.025, .975]).tolist()
    return dict(delta_macro_f1=observed, ci_low=lo, ci_high=hi,
                p_value=extreme / (1 << sum(discordant)), n_discordant=sum(discordant))


def adjust_holm(comparisons, *, delta_key="delta_macro_f1"):
    adjusted = 0.
    for rank, row in enumerate(sorted(comparisons, key=lambda r: r["p_value"])):
        adjusted = min(1., max(adjusted, (len(comparisons) - rank) * row["p_value"]))
        row["p_holm"] = adjusted
        row["significant_improvement"] = row[delta_key] > 0 and adjusted < .05
