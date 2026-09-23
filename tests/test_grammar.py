# tests/test_grammar.py
from src.jevulator.grammar import build_label_grammar, option_labels, verify_single_token


def test_option_labels_small():
    assert option_labels(3) == ["A", "B", "C"]


def test_option_labels_wraps_to_two_letters():
    labels = option_labels(30)
    assert labels[25] == "Z"
    assert labels[26] == "AA"


def test_build_label_grammar():
    assert build_label_grammar(["A", "B"]) == 'root ::= "A" | "B"\n'


def test_verify_single_token_raises_on_multi_token_label():
    def fake_tokenize(text):
        return [1, 2] if text == "BAD" else [1]

    try:
        verify_single_token(fake_tokenize, ["A", "BAD"])
        assert False, "expected ValueError"
    except ValueError as e:
        assert "BAD" in str(e)
