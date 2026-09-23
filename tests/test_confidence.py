# tests/test_confidence.py
import math

from src.jevulator.confidence import confidence, renormalize


def test_renormalize_basic():
    top = [{"token": "A", "prob": 0.6}, {"token": "B", "prob": 0.4}]
    probs = renormalize(top, ["A", "B"])
    assert math.isclose(sum(probs.values()), 1.0)
    assert math.isclose(probs["A"], 0.6)


def test_confidence_one_hot_is_max():
    assert confidence({"A": 1.0, "B": 0.0}) == 1.0


def test_confidence_uniform_is_zero():
    assert math.isclose(confidence({"A": 0.5, "B": 0.5}), 0.0, abs_tol=1e-9)
