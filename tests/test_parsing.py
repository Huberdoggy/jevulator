# tests/test_parsing.py
import pytest

from src.jevulator.parsing import extract_top_probs


def test_current_shape():
    resp = {"completion_probabilities": [{"top_probs": [{"token": "A", "prob": 0.9}]}]}
    assert extract_top_probs(resp) == [{"token": "A", "prob": 0.9}]


def test_legacy_key_names():
    resp = {"probs": [{"top_logprobs": [{"token": "A", "logprob": -0.1}]}]}
    assert extract_top_probs(resp) == [{"token": "A", "logprob": -0.1}]


def test_raises_with_helpful_message_on_unknown_shape():
    with pytest.raises(KeyError):
        extract_top_probs({"nonsense": True})
