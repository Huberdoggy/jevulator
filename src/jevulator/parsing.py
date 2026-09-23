"""Pull per-label candidate probabilities out of a /completion response.
Post_sampling_probs field names have moved across llama.cpp server versions
(logprob↔prob, top_logprobs↔top_probs, and the array's home key isn't fixed either).
This checks both shapes and fails loudly with the actual keys it saw. Before implementation, verify with a raw call:

    curl 127.0.0.1:9931/completion -H 'Content-Type: application/json' -d '{
      "prompt": "A or B? Answer:\n", "n_predict": 1, "grammar": "root ::= \"A\" | \"B\"",
      "n_probs": 2, "post_sampling_probs": true
    }' | jq
"""

from __future__ import annotations


def extract_top_probs(response_json: dict) -> list[dict]:
    candidates = response_json.get("completion_probabilities") or response_json.get("probs") or []
    if not candidates:
        raise KeyError(
            "no per-token probability list found in the /completion response; "
            "run the raw curl above and adjust extract_top_probs()"
        )
    first_token = candidates[0]
    top = first_token.get("top_probs") or first_token.get("top_logprobs")
    if top is None:
        raise KeyError(
            f"no top_probs/top_logprobs on the first token entry; "
            f"got keys: {list(first_token.keys())}"
        )
    return top
