# Jevulator

A no-API-key emulation of [TypeSafe's Jev](https://docs.typesafe.ai/introduction) decision contract, served entirely by `llama-server` + Qwen3.6-35B-A3B.

---

## 0. Grounding: what Jev actually is

- Jev is TypeSafe's "System One" model — it returns a **typed, calibrated decision**
  per question instead of generated text. Three question shapes: `noul` (yes/no,
  returned as `P(yes)`), `choice` (pick one key from `criteria`, with a full
  probability distribution), and `score` (rate against an ordered list of levels,
  returned as a possibly-fractional expected level).
- The real Jev is reportedly non-autoregressive — a parallel decision head, not a
  transformer doing next-token generation. What's built here emulates the **HTTP
  contract and behavior**, not the internal architecture.
- An open project, [openjev-sglang](https://github.com/ekzhang/openjev-sglang) already emulates this contract on the same base
  model, Qwen3.6-35B-A3B. The trick is to render
  the chat template once, split a shared prefix from per-question suffixes, warm the
  cache on the prefix, then fire one `max_new_tokens=1` call per question and read out
  logprobs for the candidate answer tokens instead of generating anything. That's the
  mechanism ported here.

---

## 1. Local Target Contract

```json
// Request
{
  "model": "jevulator",
  "state": "<string | chat-message array | JSON object>",
  "questions": {
    "<key>": { "type": "noul", "instructions": "Does this convey urgency?" },
    "<key>": { "type": "choice", "instructions": "Which team should handle this?",
               "criteria": { "billing": "Payments, refunds", "technical": "Bugs, outages" } },
    "<key>": { "type": "score", "instructions": "How frustrated is the customer?",
               "criteria": ["Calm", "Frustrated", "Very angry"] }
  }
}
```

```json
// Response
{
  "model": "jevulator (Qwen3.6-35B-A3B, GGUF)",
  "answers": {
    "<key>": { "type": "noul", "noul": 0.87 },
    "<key>": { "type": "choice", "choice": "billing", "confidence": 0.94,
               "probabilities": { "billing": 0.95, "technical": 0.05 } },
    "<key>": { "type": "score", "score": 1.2, "confidence": 0.61,
               "legend": { "0": "Calm", "1": "Frustrated", "2": "Very angry" },
               "probabilities": { "0": 0.05, "1": 0.7, "2": 0.25 } }
  },
  "usage": { "input_tokens": 0, "output_tokens": 0, "branch_calls": 0 }
}
```

---

## 2. Architecture

### 2.1 Inference backend — `llama-server`, annotated

```
-np "${NP:-1}"           # sequential branch calls into ONE slot
--cache-reuse 256        # ⚠️ likely does little for this model's SSM layers — see below
--ctx-checkpoints 32     # the actual load-bearing flag for prefix reuse here
-fa on -ctk q8_0 -ctv q8_0   # fine, unrelated to this path
--spec-type draft-mtp    # ⚠️ pure overhead for this workload — see below
```

Every branch call below is `n_predict = 1`, so speculative decoding has nothing to
speculate *ahead of* — the draft model still runs, for zero benefit. Drop
`--spec-type`/`--spec-draft-n-max` if this server is dedicated to jevulator; leave it
if the server is shared, the waste per call is small.

Qwen3.6-35B-A3B is a hybrid stack — full attention only every 4th layer, Gated
DeltaNet (linear/recurrent-state attention) everywhere else. `--cache-reuse` finds a
matching token subsequence in a prior prompt and re-points into existing KV — a trick
that only applies cleanly to standard-attention KV entries. DeltaNet layers instead
carry one fused recurrent state with no per-token entries to search and splice; it's
only valid replayed in order from a real starting point. `--ctx-checkpoints` does
exactly that — exact positional rollback to a saved state — and is very likely the
flag actually doing the work of reusing the shared prefix across branch calls here,
independent of whether `--cache-reuse` fires at all. If reuse turns out to be
happening nowhere, the effect is a latency regression only (full prefix recompute per
branch) — labels and probabilities are unaffected, just slower. Confirm via
`Server-Timing` / prompt-eval tokens-per-second across successive branch calls rather
than assuming either flag is doing its job.


## 3. Determinism & validation strategy

"Deterministic" needs scoping honestly: this is bit-reproducible only up to ordinary
GPU floating-point batching nondeterminism. What's actually testable:

1. **Label stability** — argmax `choice`/`noul` shouldn't flip across N reruns of the
   same fixture.
2. **Distribution stability** — `probabilities` should vary by less than a small
   epsilon run-to-run, not swing wildly.
3. **Calibration sanity** — against a small hand-labeled set, does confidence track
   actual correctness at all, even loosely?

Two layers of tests, both under `tests/`:

- **Offline, no live server** (`test_grammar.py`, `test_confidence.py`,
  `test_parsing.py`, `test_engine_offline.py`) — a fake client returns canned
  probability tables, proving the library's own logic is correct. These are the ones
  worth running before you ever point anything at a real model.
- **Live, against server** — a small script running each real fixture N=20 times
  through `evaluate()`, asserting (1) and (2) above, with (3) as a slower separate
  pass once you have a hand-labeled set.


**Wiring checklist, in order:**

1. `curl 127.0.0.1:9931/apply-template ...` — confirm the rendered prompt shape, and whether it
   ends in `<think>` for deployed template.
2. The raw `n_predict=1`/`grammar`/`post_sampling_probs` curl shown in `parsing.py`'s
   docstring — confirm the response shape matches, adjust `extract_top_probs()` if not.
3. `python scripts/run_fixture.py fixtures/<chosen-fixture>.json --url http://127.0.0.1:9931`

---

## 4. Fixtures — Populating Additional Questions

### 4.1 Shape

Every fixture is one JSON file matching the request half of §1's contract:

```json
{
  "state": "",
  "questions": {
    "your_noul_key":   { "type": "noul",   "instructions": "" },
    "your_choice_key": { "type": "choice", "instructions": "", "criteria": {} },
    "your_score_key":  { "type": "score",  "instructions": "", "criteria": [] }
  }
}
```

`state` can be a plain string, a JSON object (serialized as-is into the user turn), or
a full chat-message array if you want multi-turn context. `criteria` is a `{key:
description}` object for `choice`, an ordered list (lowest first) for `score`.

Good candidates for a determinism fixture: a small, fixed answer space, and a
"correct" answer you (or a domain expert) can check by inspection.

### 4.2 Worked example (`./fixtures/opengl_hardware_benchmark_triage.json`) 

**Additonal Fixtures:** Copy §4.1's blank template, apply the "small answer space + checkable ground
truth" guidance above, and they'll run through the exact same `evaluate()` call with
no code changes.

---

## 5. Known risks / Honest Caveats

- **Interface parity, not architectural parity.** Real Jev is reportedly
  non-autoregressive; this is a prefill-and-readout trick on top of a regular
  transformer.
- **Single-token label verification is mandatory.** The tokenizer will happily split
  some letters/digits into multiple tokens depending on context; `verify_single_token`
  must run before every branch call, not just once at startup, if labels ever vary.
- **Speculative decoding overhead** — see §2.1.
- **Context-rot is a real risk if `state` gets large.** Instructional adherence on
  long local contexts degrades well before the advertised context window is full —
  if this ever gets pointed at large `state` payloads, add a regression fixture at
  the size you actually intend to use, don't assume it scales.