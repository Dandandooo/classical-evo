"""Paired statistics for two models evaluated on the same questions."""
import math

import numpy as np


def mcnemar_exact(n01, n10):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n, k = n01 + n10, min(n01, n10)
    if n == 0:
        return 1.0
    return min(1.0, 2 * math.exp(np.logaddexp.reduce([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                                          for i in range(k + 1)]) - n * math.log(2)))


def paired_gain(before, after):
    """Accuracy change between two runs on the SAME questions: (gain, standard error, McNemar p, fixed, broken)."""
    a, b = np.asarray(before, dtype=bool), np.asarray(after, dtype=bool)
    n01, n10, n = int((~a & b).sum()), int((a & ~b).sum()), len(a)
    se = math.sqrt(max(n01 + n10 - (n01 - n10) ** 2 / n, 0.0)) / n
    return (n01 - n10) / n, se, mcnemar_exact(n01, n10), n01, n10
