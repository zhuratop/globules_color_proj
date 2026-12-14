"""Classification summaries and matched permutation tests."""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from .neural_paired_stats import macro_f1_from_counts

CLASS_NAMES = ["one_color", "two_plus_colors"]
BOOTSTRAP_DRAWS = 10_000


def classification_summary(target, predicted):
    """Report binary Macro F1, Recall and specificity overall and by class."""
    matrix = confusion_matrix(target, predicted, labels=[0, 1])
    classes = classification_report(target, predicted, labels=[0, 1],
                                    target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    for label, name in enumerate(CLASS_NAMES):
        negatives = matrix[1 - label].sum()
        classes[name]["specificity"] = float(matrix[1 - label, 1 - label] / negatives) if negatives else 0.
    return {"f1_macro": classes["macro avg"]["f1-score"], "macro_recall": classes["macro avg"]["recall"],
            "macro_specificity": float(np.mean([classes[name]["specificity"] for name in CLASS_NAMES])),
            "classes": classes, "confusion_matrix": matrix.tolist()}


def fold_differences(groups, seed, permutations):
    """Compare mean fold Macro F1 by paired swaps within each fold and class."""
    perm_rng, boot_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    observed = 0.
    null = np.zeros(permutations)
    boot = np.zeros(BOOTSTRAP_DRAWS)
    discordant_total = 0
    for target, masked, full in groups:
        counts = []
        for label in (0, 1):
            in_class = target == label
            # Columns are paired predictions 00, 01, 10 and 11. Only 01 and 10
            # can change under a swap. Binomial counts reproduce independent swaps.
            counts.append(np.bincount(2 * masked[in_class] + full[in_class], minlength=4))
        sizes = [int(c.sum()) for c in counts]
        observed_a, observed_b, swapped_a, swapped_b, sampled_a, sampled_b = ([] for _ in range(6))
        for c, size in zip(counts, sizes):
            discordant = int(c[1] + c[2])
            discordant_total += discordant
            swaps = perm_rng.binomial(discordant, .5, size=permutations)
            samples = boot_rng.multinomial(size, c / size, size=BOOTSTRAP_DRAWS)
            observed_a.append(c[2] + c[3])
            observed_b.append(c[1] + c[3])
            swapped_a.append(c[3] + swaps)
            swapped_b.append(c[3] + discordant - swaps)
            sampled_a.append(samples[:, 2] + samples[:, 3])
            sampled_b.append(samples[:, 1] + samples[:, 3])
        observed += macro_f1_from_counts(*observed_a, *sizes) - macro_f1_from_counts(*observed_b, *sizes)
        null += macro_f1_from_counts(*swapped_a, *sizes) - macro_f1_from_counts(*swapped_b, *sizes)
        boot += macro_f1_from_counts(*sampled_a, *sizes) - macro_f1_from_counts(*sampled_b, *sizes)
    observed, null, boot = observed / len(groups), null / len(groups), boot / len(groups)
    extreme = int(np.count_nonzero(np.abs(null) + 1e-12 >= abs(observed)))
    lo, hi = np.quantile(boot, [.025, .975]).tolist()
    return {"delta": float(observed), "p_value": (extreme + 1) / (permutations + 1),
            "ci_low": lo, "ci_high": hi, "permutations": permutations, "extreme": extreme,
            "bootstrap_draws": BOOTSTRAP_DRAWS, "n_discordant": discordant_total}, null
