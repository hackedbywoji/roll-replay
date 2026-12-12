"""Tests for the v4 step 0 metrics (evaluate.macro_f1_metrics)."""

import pytest
from phase2.data import NUM_CLASSES
from phase2.evaluate import legacy_macro_f1, macro_f1_metrics, rounded_metrics


def test_perfect_predictions():
    labels = [0, 1, 2, 2]
    m = macro_f1_metrics(labels, labels)
    assert m["macro_f1_present"] == pytest.approx(1.0)
    assert m["macro_f1_all18"] == pytest.approx(3 / NUM_CLASSES)
    assert m["sink_rate"] == 0.0


def test_present_ignores_absent_class_but_counts_the_error():
    # class 5 is absent from the labels; one prediction sinks into it.
    labels = [0, 0, 1, 1]
    preds = [0, 0, 1, 5]
    m = macro_f1_metrics(labels, preds)
    # class 0: F1 1.0; class 1: P=1, R=0.5 -> F1 2/3. Absent 5 adds no 0.
    assert m["macro_f1_present"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert m["sink_rate"] == pytest.approx(0.25)
    # legacy union average adds a zero for class 5 -> lower and model-dependent
    assert legacy_macro_f1(labels, preds) == pytest.approx((1.0 + 2 / 3) / 3)
    assert m["macro_f1_all18"] == pytest.approx((1.0 + 2 / 3) / NUM_CLASSES)


def test_present_denominator_is_independent_of_predictions():
    labels = [0, 1, 2, 3]
    a = macro_f1_metrics(labels, [0, 1, 2, 9])
    b = macro_f1_metrics(labels, [0, 1, 2, 17])
    assert a["macro_f1_present"] == b["macro_f1_present"] == pytest.approx(0.75)


def test_empty_and_rounded():
    assert macro_f1_metrics([], [])["macro_f1_present"] == 0.0
    r = rounded_metrics([0, 1, 1], [0, 1, 0], digits=2)
    assert set(r) == {"macro_f1_present", "macro_f1_all18", "sink_rate"}
    assert all(round(v, 2) == v for v in r.values())
