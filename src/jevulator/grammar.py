"""GBNF grammar construction and tokenizer-backed label verification.
Turns an option count into letter labels, builds the GBNF that restricts sampling to exactly those labels,
and verifies each label is a single token for the live tokenizer (mandatory)
"""

from __future__ import annotations

import string


def option_labels(count: int) -> list[str]:
    """A-Z, then AA, AB, ... for more than 26 options."""
    labels = list(string.ascii_uppercase)
    if count <= 26:
        return labels[:count]
    labels += [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]
    return labels[:count]


def build_label_grammar(labels: list[str]) -> str:
    """Restrict output to exactly one whitelisted label.

    Only ever called with our own generated letters (never with free-text criteria
    descriptions), so there's no GBNF-escaping concern here.
    """
    if not labels:
        raise ValueError("need at least one label")
    return "root ::= " + " | ".join(f'"{lab}"' for lab in labels) + "\n"


def verify_single_token(tokenize_fn, labels: list[str]) -> None:
    """tokenize_fn(text) -> list[int]; typically LlamaServerClient.tokenize."""
    bad = {}
    for lab in labels:
        ids = tokenize_fn(lab)
        if len(ids) != 1:
            bad[lab] = ids
    if bad:
        raise ValueError(f"labels are not single tokens for this tokenizer: {bad}")
