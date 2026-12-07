"""Intervals and paired tests used for the v3 and v3.1 tables.

Wilson uses ``Z = 1.959964``, the four-decimal rounding of the standard
normal 97.5% quantile that the offline scripts used. ``eval_e2e.wilson_interval``
uses the unrounded ``NormalDist`` quantile and is a different function, so
these tables do not call it. This Wilson interval is also not clamped when
the count is 0 or n.

Bootstrap draws one index matrix from ``numpy.random.default_rng(seed)`` and
reuses it for every paired difference and for the accuracy ratio.
"""

from __future__ import annotations

import math

import numpy as np

Z_95 = 1.959964
BOOTSTRAP_SEED = 20261207
BOOTSTRAP_RESAMPLES = 10_000
LABELS = ("yes", "no", "maybe")
PAIRS = (("v1", "dense"), ("medcpt", "dense"), ("v1", "medcpt"))


def wilson_interval(correct: int, n: int) -> tuple[float, float] | tuple[None, None]:
    """Unclamped Wilson 95% interval. ``n == 0`` has no interval."""
    if isinstance(correct, bool) or isinstance(n, bool):
        raise ValueError("correct and n must be integers")
    if not isinstance(correct, int) or not isinstance(n, int):
        raise ValueError("correct and n must be integers")
    if n < 0 or correct < 0 or correct > n:
        raise ValueError("correct must be between 0 and n")
    if n == 0:
        return (None, None)
    z = Z_95
    proportion = correct / n
    denominator = 1.0 + z * z / n
    center = (proportion + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(proportion * (1.0 - proportion) / n + z * z / (4.0 * n * n)) / denominator
    return (center - half, center + half)


def newcombe_method10(both: int, only_a: int, only_b: int, neither: int) -> dict[str, float | None]:
    """Newcombe 1998 method 10 for the paired difference p(A) - p(B).

    ``both`` is correct on both, ``only_a`` / ``only_b`` are the discordant
    cells, and ``neither`` is wrong on both. Phi uses the continuity
    correction from the offline scripts: a positive ``ad - bc`` at most
    ``n / 2`` is set to 0, and a larger value is reduced by ``n / 2``.
    """
    a, b, c, d = both, only_a, only_b, neither
    for name, value in (("both", a), ("only_a", b), ("only_b", c), ("neither", d)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    n = a + b + c + d
    if n == 0:
        return {"diff": None, "low": None, "high": None}
    p1 = (a + b) / n
    p2 = (a + c) / n
    low_1, high_1 = wilson_interval(a + b, n)
    low_2, high_2 = wilson_interval(a + c, n)
    if low_1 is None or high_1 is None or low_2 is None or high_2 is None:
        return {"diff": None, "low": None, "high": None}
    weight = (a + b) * (c + d) * (a + c) * (b + d)
    if weight == 0:
        phi = 0.0
    else:
        corrected = a * d - b * c
        if corrected > n / 2:
            corrected -= n / 2
        elif corrected >= 0:
            corrected = 0
        phi = corrected / math.sqrt(weight)
    diff = p1 - p2
    left = (p1 - low_1) ** 2 + (high_2 - p2) ** 2 - 2 * phi * (p1 - low_1) * (high_2 - p2)
    right = (high_1 - p1) ** 2 + (p2 - low_2) ** 2 - 2 * phi * (high_1 - p1) * (p2 - low_2)
    return {
        "diff": diff,
        "low": diff - math.sqrt(_nonnegative(left)),
        "high": diff + math.sqrt(_nonnegative(right)),
    }


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    for name, value in (("only_a", only_a), ("only_b", only_b)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    n = only_a + only_b
    if n == 0:
        return 1.0
    smaller = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(smaller + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm_three(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm adjustment for exactly v1−dense, MedCPT−dense, and v1−MedCPT."""
    expected = {f"{left}-{right}" for left, right in PAIRS}
    if set(pvalues) != expected:
        raise ValueError(f"Holm requires exactly {sorted(expected)}")
    order = sorted(expected, key=lambda name: (pvalues[name], name))
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(order):
        value = min(1.0, float(pvalues[name]) * (len(order) - rank))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def paired_counts(left, right) -> dict[str, int]:
    """Count both-correct, only-left, only-right, and neither."""
    left_ok = np.asarray(left, dtype=bool)
    right_ok = np.asarray(right, dtype=bool)
    if left_ok.shape != right_ok.shape or left_ok.ndim != 1:
        raise ValueError("paired counts need two equal 1-d boolean arrays")
    return {
        "both": int(np.count_nonzero(left_ok & right_ok)),
        "only_a": int(np.count_nonzero(left_ok & ~right_ok)),
        "only_b": int(np.count_nonzero(~left_ok & right_ok)),
        "neither": int(np.count_nonzero(~left_ok & ~right_ok)),
    }


def bootstrap_paired(
    correct_by_run: dict[str, np.ndarray],
    *,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """Percentile intervals for the three accuracy differences and their ratio.

    Question order is the array order. One generator and one draw are shared
    by every contrast, matching the offline scripts.
    """
    if resamples < 1:
        raise ValueError("resamples must be positive")
    arrays = {name: np.asarray(correct_by_run[name], dtype=float) for name in ("v1", "dense", "medcpt")}
    n = arrays["v1"].shape[0]
    if n < 1 or any(array.shape != (n,) for array in arrays.values()):
        raise ValueError("each run needs the same non-empty correctness vector")
    generator = np.random.default_rng(seed)
    drawn = generator.integers(0, n, size=(resamples, n))
    means = {name: arrays[name][drawn].mean(axis=1) for name in arrays}
    pairs = {}
    for left, right in PAIRS:
        diff = means[left] - means[right]
        low, high = np.percentile(diff, [2.5, 97.5])
        pairs[f"{left}-{right}"] = {"bootstrap_ci95": [float(low), float(high)]}
    numerator = means["medcpt"] - means["dense"]
    denominator = means["v1"] - means["dense"]
    positive = denominator > 0
    ratio = numerator[positive] / denominator[positive]
    point_den = float(arrays["v1"].mean() - arrays["dense"].mean())
    point_num = float(arrays["medcpt"].mean() - arrays["dense"].mean())
    if ratio.size:
        low, high = np.percentile(ratio, [2.5, 97.5])
        ci = [float(low), float(high)]
        frac_gt_1 = float((ratio > 1).mean())
        n_gt_1 = int((ratio > 1).sum())
    else:
        ci = [None, None]
        frac_gt_1 = None
        n_gt_1 = 0
    return {
        "seed": seed,
        "resamples": resamples,
        "ci": "percentile",
        "pairs": pairs,
        "ratio": {
            "point": None if point_den == 0 else point_num / point_den,
            "ci95": ci,
            "resamples_used": int(positive.sum()),
            "denominator_nonpositive": int((~positive).sum()),
            "n_gt_1": n_gt_1,
            "frac_gt_1": frac_gt_1,
        },
    }


def label_prf(golds: list[str], preds: list[str], label: str) -> dict[str, float | int]:
    """Precision, recall, and F1 for one label. An unused label has F1 0."""
    if len(golds) != len(preds):
        raise ValueError("golds and preds must have the same length")
    tp = sum(gold == label and pred == label for gold, pred in zip(golds, preds))
    fp = sum(gold != label and pred == label for gold, pred in zip(golds, preds))
    fn = sum(gold == label and pred != label for gold, pred in zip(golds, preds))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}


def macro_f1(golds: list[str], preds: list[str]) -> float:
    """Unweighted mean of yes, no, and maybe F1."""
    return sum(float(label_prf(golds, preds, label)["f1"]) for label in LABELS) / len(LABELS)


def _nonnegative(value: float) -> float:
    """Treat a tiny negative sqrt argument as zero. Larger values still raise."""
    if value < 0:
        if value > -1e-12:
            return 0.0
        raise ValueError(f"Newcombe variance term is negative: {value}")
    return value
