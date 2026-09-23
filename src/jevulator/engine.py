"""Orchestration: prefix construction (including the reasoning-block fix below), the label↔semantic-key mapping, and top-level response assembly.

Qwen3.6's chat template auto-opens a <think> block on the assistant turn.
Left alone, an n_predict=1 call right after the template would read out the first token of a reasoning chain, not an answer.
The fix is to immediately close an empty think block before appending the question.
"""

from __future__ import annotations

from .client import LlamaServerClient
from .confidence import confidence, renormalize
from .grammar import build_label_grammar, option_labels, verify_single_token
from .parsing import extract_top_probs

THINK_CLOSE = "\n</think>\n\n"  # force an empty reasoning block so the very next
# token is the answer, not the start of a <think> chain


def _render_prefix(client: LlamaServerClient, state) -> str:
    if isinstance(state, str):
        messages = [{"role": "user", "content": state}]
    elif isinstance(state, list):
        messages = state  # already chat-message shaped
    else:
        messages = [{"role": "user", "content": str(state)}]
    prompt = client.apply_template(messages)
    if prompt.rstrip().endswith("<think>"):
        prompt += THINK_CLOSE
    return prompt


def _render_suffix(instructions: str, options: list[tuple[str, str]]) -> str:
    lines = [instructions, ""]
    lines += [f"{lab}: {desc}" for lab, desc in options]
    lines.append("Answer:")
    return "\n".join(lines) + "\n"


def _build_options(qtype: str, q: dict):
    """-> (options, label_to_key)

    `options` is [(letter_label, description), ...] for suffix rendering.
    `label_to_key` maps a sampled letter back to the caller's semantic key —
    identity for noul/score, the `criteria` dict key for choice; grammar constrains on LETTERS, never on
    `criteria.keys()` directly, so key text never has to survive tokenization.
    """
    if qtype == "noul":
        return [("A", "yes"), ("B", "no")], {"A": "A", "B": "B"}
    if qtype == "choice":
        keys = list(q["criteria"].keys())
        descs = list(q["criteria"].values())
        labels = option_labels(len(keys))
        return list(zip(labels, descs)), dict(zip(labels, keys))
    if qtype == "score":
        levels = q["criteria"]
        labels = option_labels(len(levels))
        return list(zip(labels, levels)), dict(zip(labels, labels))
    raise ValueError(f"unknown question type: {qtype!r}")


def evaluate(client: LlamaServerClient, state, questions: dict) -> dict:
    prefix = _render_prefix(client, state)
    input_tokens = len(client.tokenize(prefix))
    answers: dict = {}
    branch_calls = 0

    for key, q in questions.items():
        qtype = q["type"]
        options, label_to_key = _build_options(qtype, q)
        labels = [lab for lab, _ in options]

        verify_single_token(client.tokenize, labels)
        suffix = _render_suffix(q["instructions"], options)
        grammar = build_label_grammar(labels)

        resp = client.completion(prefix + suffix, grammar, n_probs=len(labels))
        branch_calls += 1
        probs = renormalize(extract_top_probs(resp), labels)
        conf = confidence(probs)

        if qtype == "noul":
            answers[key] = {"type": "noul", "noul": probs["A"]}
        elif qtype == "choice":
            chosen = max(probs, key=probs.get)
            answers[key] = {
                "type": "choice",
                "choice": label_to_key[chosen],
                "confidence": conf,
                "probabilities": {label_to_key[lab]: p for lab, p in probs.items()},
            }
        else:  # score
            expected = sum(i * probs[lab] for i, lab in enumerate(labels))
            answers[key] = {
                "type": "score",
                "score": expected,
                "confidence": conf,
                "legend": {str(i): desc for i, (_, desc) in enumerate(options)},
                "probabilities": {str(i): probs[lab] for i, lab in enumerate(labels)},
            }

    return {
        "model": "jevulator",
        "answers": answers,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": branch_calls,
            "branch_calls": branch_calls,
        },
    }
