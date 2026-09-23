# tests/test_engine_offline.py
import math

from src.jevulator.engine import evaluate


class FakeClient:
    """No live server — canned responses keyed by a substring of the sent prompt."""

    def __init__(self, canned: dict):
        self.canned = canned

    def apply_template(self, messages):
        return "<PREFIX>"

    def tokenize(self, text):
        return [0] * max(1, len(text) // 4)

    def completion(self, prompt, grammar, n_probs):
        for marker, top in self.canned.items():
            if marker in prompt:
                return {"completion_probabilities": [{"top_probs": top}]}
        raise AssertionError(f"no canned response for prompt: {prompt!r}")


def test_evaluate_assembles_all_three_types():
    client = FakeClient(
        {
            "Is it urgent": [{"token": "A", "prob": 0.9}, {"token": "B", "prob": 0.1}],
            "Which team": [{"token": "A", "prob": 0.7}, {"token": "B", "prob": 0.3}],
            "How severe": [
                {"token": "A", "prob": 0.1},
                {"token": "B", "prob": 0.3},
                {"token": "C", "prob": 0.6},
            ],
        }
    )
    questions = {
        "urgent": {"type": "noul", "instructions": "Is it urgent?"},
        "team": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "x", "tech": "y"},
        },
        "severity": {
            "type": "score",
            "instructions": "How severe?",
            "criteria": ["low", "mid", "high"],
        },
    }
    result = evaluate(client, "some state", questions)

    assert result["answers"]["urgent"]["type"] == "noul"
    assert result["answers"]["team"]["choice"] in {"billing", "tech"}
    # assert result["answers"]["severity"]["score"] >= 1.0  # weighted toward "mid"/"high"
    assert math.isclose(result["answers"]["severity"]["score"], 1.5)
