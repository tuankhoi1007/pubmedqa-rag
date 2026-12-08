"""Statistic tests. No GPU, no network, no artifacts."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import eval_e2e

from scripts.analysis.stats import (
    Z_95,
    bootstrap_paired,
    holm_three,
    label_prf,
    macro_f1,
    mcnemar_exact,
    newcombe_method10,
    wilson_interval,
)


def test_wilson_uses_the_rounded_z_from_the_v3_scripts():
    # Z = 1.959964 is the four-decimal form of the normal 97.5% quantile
    # used by the throwaway v3 scripts. eval_e2e.wilson_interval keeps the
    # full NormalDist quantile, so the two intervals are not required to match.
    assert Z_95 == 1.959964
    correct, n = 352, 497
    z = 1.959964
    proportion = correct / n
    denominator = 1 + z * z / n
    center = (proportion + z * z / (2 * n)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n)) / denominator
    low, high = wilson_interval(correct, n)
    assert low == pytest.approx(center - half)
    assert high == pytest.approx(center + half)
    assert f"{low:.6f}" == "0.666810"
    assert f"{high:.6f}" == "0.746495"


def test_newcombe_method10_on_a_small_table():
    # Hand expansion of method 10 for both=8, only A=3, only B=1, neither=4 (n=16).
    result = newcombe_method10(8, 3, 1, 4)
    z = 1.959964
    n = 16
    p1, p2 = 11 / 16, 9 / 16

    def wilson(k):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return c - h, c + h

    l1, u1 = wilson(11)
    l2, u2 = wilson(9)
    weight = 11 * 5 * 9 * 7
    corrected = 8 * 4 - 3 * 1
    assert corrected > n / 2
    phi = (corrected - n / 2) / math.sqrt(weight)
    diff = p1 - p2
    low = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    high = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2))
    assert result["diff"] == pytest.approx(diff)
    assert result["low"] == pytest.approx(low)
    assert result["high"] == pytest.approx(high)
    assert f"{result['diff']:.4f}" == "0.1250"


def test_mcnemar_and_holm_cover_the_three_named_contrasts():
    # n=6, smaller cell=1: 2 * (C(6,0)+C(6,1)) / 64 = 14/64.
    assert mcnemar_exact(5, 1) == pytest.approx(14 / 64)
    assert mcnemar_exact(0, 0) == 1.0
    adjusted = holm_three({"v1-dense": 0.04, "medcpt-dense": 0.01, "v1-medcpt": 0.03})
    assert adjusted == {"medcpt-dense": 0.03, "v1-medcpt": 0.06, "v1-dense": 0.06}


def test_bootstrap_reuses_one_seeded_draw():
    correct = {
        "v1": np.array([1, 1, 0, 1, 0], dtype=float),
        "dense": np.array([1, 0, 0, 0, 1], dtype=float),
        "medcpt": np.array([1, 1, 1, 0, 0], dtype=float),
    }
    first = bootstrap_paired(correct, seed=20261207, resamples=1000)
    second = bootstrap_paired(correct, seed=20261207, resamples=1000)
    assert first == second
    assert first["seed"] == 20261207
    assert first["resamples"] == 1000
    generator = np.random.default_rng(20261207)
    drawn = generator.integers(0, 5, size=(1000, 5))
    means = {name: correct[name][drawn].mean(axis=1) for name in correct}
    diff = means["v1"] - means["dense"]
    low, high = np.percentile(diff, [2.5, 97.5])
    assert first["pairs"]["v1-dense"]["bootstrap_ci95"] == [float(low), float(high)]
    denominator = means["v1"] - means["dense"]
    ratio = (means["medcpt"] - means["dense"])[denominator > 0] / denominator[denominator > 0]
    assert first["ratio"]["n_gt_1"] == int((ratio > 1).sum())


def test_macro_f1_matches_the_repo_function_including_an_unpredicted_label():
    golds = ["yes", "yes", "no", "no", "maybe"]
    preds = ["yes", "no", "no", "yes", "no"]
    for label in ("yes", "no", "maybe"):
        got = label_prf(golds, preds, label)
        expected = eval_e2e._prf(golds, preds, label)
        assert got == expected
    # maybe is gold once and never predicted: tp = fp = 0, so F1 is 0.
    assert label_prf(golds, preds, "maybe") == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 1,
    }
    # yes: tp=1, fp=1, fn=1 -> F1 0.5. no: tp=1, fp=2, fn=1 -> F1 0.4.
    assert macro_f1(golds, preds) == pytest.approx((0.5 + 0.4 + 0.0) / 3)
