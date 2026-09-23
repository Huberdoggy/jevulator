"""Renormalization over valid labels and OpenJev's entropy-based confidence."""

from __future__ import annotations

import math


def renormalize(top_probs: list[dict], labels: list[str]) -> dict[str, float]:
    by_label = {p["token"].strip(): p["prob"] for p in top_probs}
    raw = {lab: by_label.get(lab, 0.0) for lab in labels}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("no probability mass on any valid label — check grammar/labels")
    return {lab: v / total for lab, v in raw.items()}


def confidence(probs: dict[str, float]) -> float:
    n = len(probs)
    if n < 2:
        return 1.0
    h = -sum(p * math.log(p) for p in probs.values() if p > 0)
    return max(0.0, min(1.0, 1 - h / math.log(n)))
