"""Deterministic synthetic forward-pass emulator for Jevulator & decode streams."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import AsyncIterator
from typing import Any

from .confidence import confidence, renormalize
from .engine import THINK_CLOSE, _build_options, _render_suffix
from .grammar import build_label_grammar
from .telemetry import FixturePayload, ForwardPassEvent, QuestionSpec

TOTAL_LAYERS = 36
CHUNK_SIZE = 4
FULL_ATTENTION_LAYERS = [idx for idx in range(TOTAL_LAYERS) if (idx + 1) % 4 == 0]

_DECODE_VOCAB = [
    "Observing",
    " frame",
    " delta",
    " across",
    " 4K",
    " render",
    " tier",
    ":",
    " weighted",
    " score",
    " dropped",
    " by",
    " 2.1%",
    " due",
    " to",
    " transient",
    " shader",
    " pipeline",
    " stall",
    " and",
    " sustained",
    " thermal",
    " clock",
    " throttle",
    " under",
    " raytracing",
    " load",
    ".",
]


def _stable_unit_float(seed_key: str) -> float:
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big")
    return raw / float(1 << 64)


def _canonical_state(state: str | list[dict[str, Any]] | dict[str, Any]) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, sort_keys=True, separators=(",", ":"))


def _render_mock_prefix(state: str | list[dict[str, Any]] | dict[str, Any]) -> str:
    body = _canonical_state(state)
    return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n<think>{THINK_CLOSE}"


def _layer_kind(layer_idx: int) -> str:
    return "full_attention" if (layer_idx + 1) % 4 == 0 else "gated_deltanet"


def _build_layer_slice(layer_start: int, layer_end: int, seed_key: str) -> list[dict[str, Any]]:
    layers = []
    for idx in range(layer_start, layer_end + 1):
        base = _stable_unit_float(f"{seed_key}:layer:{idx}")
        kind = _layer_kind(idx)
        boost = 0.18 if kind == "full_attention" else 0.05
        layers.append(
            {
                "layer": idx,
                "kind": kind,
                "activation": round(min(1.0, 0.25 + base * 0.65 + boost), 4),
            }
        )
    return layers


def _synthetic_probs(
    state_key: str,
    qkey: str,
    qtype: str,
    labels: list[str],
    perturbation_seed: int,
) -> dict[str, float]:
    winner_idx = int(
        _stable_unit_float(f"{state_key}:{qkey}:winner:{perturbation_seed}") * len(labels)
    )
    winner_idx = min(winner_idx, len(labels) - 1)
    top_probs: list[dict[str, Any]] = []
    for idx, lab in enumerate(labels):
        noise = _stable_unit_float(f"{state_key}:{qkey}:{qtype}:{lab}:{perturbation_seed}")
        logit = (2.1 if idx == winner_idx else 0.2) + (noise - 0.5) * 1.4
        top_probs.append({"token": lab, "prob": math.exp(logit)})
    return renormalize(top_probs, labels)


def _format_answer(
    qtype: str,
    options: list[tuple[str, str]],
    label_to_key: dict[str, str],
    probs: dict[str, float],
    conf: float,
) -> dict[str, Any]:
    if qtype == "noul":
        return {"type": "noul", "noul": round(probs["A"], 6)}
    if qtype == "choice":
        chosen = max(probs, key=probs.get)
        return {
            "type": "choice",
            "choice": label_to_key[chosen],
            "confidence": round(conf, 6),
            "probabilities": {label_to_key[lab]: round(p, 6) for lab, p in probs.items()},
        }
    expected = sum(i * probs[lab] for i, lab in enumerate(label_to_key))
    return {
        "type": "score",
        "score": round(expected, 6),
        "confidence": round(conf, 6),
        "legend": {str(i): desc for i, (_, desc) in enumerate(options)},
        "probabilities": {str(i): round(probs[lab], 6) for i, lab in enumerate(label_to_key)},
    }


def _normalize_questions(
    questions: dict[str, dict[str, Any] | QuestionSpec],
) -> dict[str, dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    for key, spec in questions.items():
        if isinstance(spec, QuestionSpec):
            normalized[key] = spec.model_dump()
        elif isinstance(spec, dict):
            normalized[key] = QuestionSpec.model_validate(spec).model_dump()
        else:
            raise ValueError(f"invalid question spec for {key!r}")
    return normalized


class _EventClock:
    """Tracks monotonic sequence index and simulated elapsed milliseconds."""

    def __init__(self) -> None:
        self.seq = 0
        self.elapsed_ms = 0.0

    def emit(self, kind: str, delta_ms: float, data: dict[str, Any]) -> ForwardPassEvent:
        self.elapsed_ms = round(self.elapsed_ms + max(0.0, delta_ms), 3)
        event = ForwardPassEvent(
            seq=self.seq,
            timestamp_ms=self.elapsed_ms,
            kind=kind,  # type: ignore[arg-type]
            data=data,
        )
        self.seq += 1
        return event


async def _sleep_step(step_delay_ms: float) -> None:
    if step_delay_ms > 0:
        await asyncio.sleep(step_delay_ms / 1000.0)


def _validate_stream_args(step_delay_ms: float) -> None:
    if step_delay_ms < 0:
        raise ValueError("step_delay_ms must be >= 0")


def _build_prefix_chunks(
    clock: _EventClock,
    input_tokens: int,
    seed_key: str,
) -> tuple[list[ForwardPassEvent], float]:
    chunk_ms = round(input_tokens * 0.14 + 3.5, 2)
    events: list[ForwardPassEvent] = []
    prefill_ms = 0.0
    for start in range(0, TOTAL_LAYERS, CHUNK_SIZE):
        end = min(TOTAL_LAYERS - 1, start + CHUNK_SIZE - 1)
        prefill_ms += chunk_ms
        events.append(
            clock.emit(
                "prefill_chunk",
                chunk_ms,
                {
                    "phase": "prefix",
                    "layer_start": start,
                    "layer_end": end,
                    "layers": _build_layer_slice(start, end, f"{seed_key}:prefix:{start}"),
                    "tokens_processed": input_tokens,
                    "chunk_ms": chunk_ms,
                },
            )
        )
    return events, round(prefill_ms, 3)


def _branch_prefix_events(
    clock: _EventClock,
    qkey: str,
    input_tokens: int,
    suffix_tokens: int,
    prefix_ms: float,
    ctx_checkpoints: bool,
    seed_key: str,
) -> tuple[list[ForwardPassEvent], float, int, int]:
    suffix_ms = round(suffix_tokens * 0.22 + 1.8, 2)
    events: list[ForwardPassEvent] = []
    if ctx_checkpoints:
        events.append(
            clock.emit(
                "checkpoint_event",
                0.8,
                {
                    "action": "rollback",
                    "checkpoint_id": "ckpt_prefix_0",
                    "question_key": qkey,
                    "reused_tokens": input_tokens,
                    "recomputed_tokens": 0,
                    "penalty_ms": 0.0,
                    "saved_ms": prefix_ms,
                },
            )
        )
        events.append(
            clock.emit(
                "stdout_line",
                0.2,
                {
                    "stream": "stdout",
                    "level": "info",
                    "line": (
                        f"slot restore_ckpt: id  0 | q={qkey} | "
                        f"reused {input_tokens} prefix tokens (ctx_checkpoints=on)"
                    ),
                },
            )
        )
        events.append(
            clock.emit(
                "prefill_chunk",
                suffix_ms,
                {
                    "phase": "branch_suffix",
                    "question_key": qkey,
                    "layer_start": 0,
                    "layer_end": TOTAL_LAYERS - 1,
                    "layers": _build_layer_slice(0, TOTAL_LAYERS - 1, f"{seed_key}:sfx:{qkey}"),
                    "tokens_processed": suffix_tokens,
                    "chunk_ms": suffix_ms,
                },
            )
        )
        return events, suffix_ms, input_tokens, 0

    recompute_ms = round(prefix_ms + suffix_ms, 2)
    events.append(
        clock.emit(
            "checkpoint_event",
            1.2,
            {
                "action": "miss",
                "checkpoint_id": "ckpt_prefix_0",
                "question_key": qkey,
                "reason": "ctx_checkpoints_disabled_deltanet_state_invalidated",
                "reused_tokens": 0,
                "recomputed_tokens": input_tokens,
                "penalty_ms": prefix_ms,
            },
        )
    )
    events.append(
        clock.emit(
            "stdout_line",
            0.2,
            {
                "stream": "stdout",
                "level": "warn",
                "line": (
                    f"slot update_slots: id  0 | q={qkey} | checkpoint miss; "
                    f"recomputing {input_tokens} prefix tokens across DeltaNet layers"
                ),
            },
        )
    )
    events.append(
        clock.emit(
            "prefill_chunk",
            recompute_ms,
            {
                "phase": "full_recompute",
                "question_key": qkey,
                "layer_start": 0,
                "layer_end": TOTAL_LAYERS - 1,
                "layers": _build_layer_slice(0, TOTAL_LAYERS - 1, f"{seed_key}:re:{qkey}"),
                "tokens_processed": input_tokens + suffix_tokens,
                "chunk_ms": recompute_ms,
            },
        )
    )
    return events, recompute_ms, 0, input_tokens


async def stream_jevulator_mock(
    state: str | list[dict[str, Any]] | dict[str, Any],
    questions: dict[str, dict[str, Any] | QuestionSpec],
    *,
    ctx_checkpoints: bool = True,
    step_delay_ms: float = 35.0,
    perturbation_seed: int = 0,
) -> AsyncIterator[ForwardPassEvent]:
    """Stream deterministic mock forward-pass events for a Jevulator evaluation."""
    _validate_stream_args(step_delay_ms)
    normalized_questions = _normalize_questions(questions)
    FixturePayload(state=state, questions=normalized_questions)

    prefix_text = _render_mock_prefix(state)
    state_key = _canonical_state(state)
    input_tokens = max(24, len(prefix_text) // 4)
    seed_key = f"{state_key}:{perturbation_seed}"
    clock = _EventClock()

    yield clock.emit(
        "run_started",
        0.5,
        {
            "execution_mode": "jevulator",
            "model": "Qwen3.6-35B-A3B",
            "layers": TOTAL_LAYERS,
            "full_attention_layers": FULL_ATTENTION_LAYERS,
            "ctx_checkpoints": ctx_checkpoints,
            "perturbation_seed": perturbation_seed,
            "input_tokens": input_tokens,
            "question_keys": list(normalized_questions.keys()),
            "think_close": THINK_CLOSE,
        },
    )
    await _sleep_step(step_delay_ms)

    yield clock.emit(
        "stdout_line",
        0.4,
        {
            "stream": "stdout",
            "level": "info",
            "line": (
                f"slot launch_slot_: id  0 | n_ctx = 8192, n_past = 0, "
                f"ctx_checkpoints = {int(ctx_checkpoints)}, input_tokens = {input_tokens}"
            ),
        },
    )
    await _sleep_step(step_delay_ms)

    prefix_events, prefix_ms = _build_prefix_chunks(clock, input_tokens, seed_key)
    for event in prefix_events:
        yield event
        await _sleep_step(step_delay_ms)

    prefill_ms = prefix_ms
    if ctx_checkpoints:
        yield clock.emit(
            "checkpoint_event",
            1.1,
            {
                "action": "save",
                "checkpoint_id": "ckpt_prefix_0",
                "n_tokens": input_tokens,
                "reused_tokens": 0,
                "recomputed_tokens": 0,
                "penalty_ms": 0.0,
            },
        )
        await _sleep_step(step_delay_ms)

    answers: dict[str, Any] = {}
    total_reused = 0
    total_recomputed = 0
    branch_ms_total = 0.0

    for qkey, qdict in normalized_questions.items():
        qtype = qdict["type"]
        options, label_to_key = _build_options(qtype, qdict)
        labels = [lab for lab, _ in options]
        suffix = _render_suffix(qdict["instructions"], options)
        grammar = build_label_grammar(labels)
        suffix_tokens = max(8, len(suffix) // 4)

        b_events, b_prefill_ms, reused, recomputed = _branch_prefix_events(
            clock, qkey, input_tokens, suffix_tokens, prefix_ms, ctx_checkpoints, seed_key
        )
        prefill_ms += b_prefill_ms
        total_reused += reused
        total_recomputed += recomputed
        for event in b_events:
            yield event
            await _sleep_step(step_delay_ms)

        probs = _synthetic_probs(state_key, qkey, qtype, labels, perturbation_seed)
        conf = confidence(probs)
        answer = _format_answer(qtype, options, label_to_key, probs, conf)
        answers[qkey] = answer
        sample_ms = round(2.5 + len(labels) * 0.35, 2)
        branch_ms_total += sample_ms

        yield clock.emit(
            "branch_probe",
            sample_ms,
            {
                "question_key": qkey,
                "question_type": qtype,
                "grammar": grammar,
                "suffix_preview": suffix,
                "labels": labels,
                "label_to_key": label_to_key,
                "probabilities": probs,
                "confidence": round(conf, 6),
                "answer": answer,
                "branch_ms": round(b_prefill_ms + sample_ms, 2),
                "tokens_reused": reused,
                "tokens_recomputed": recomputed,
            },
        )
        await _sleep_step(step_delay_ms)

        eval_tokens = suffix_tokens if ctx_checkpoints else input_tokens + suffix_tokens
        yield clock.emit(
            "stdout_line",
            0.2,
            {
                "stream": "stdout",
                "level": "info",
                "line": (
                    f"prompt eval time = {b_prefill_ms:7.2f} ms / {eval_tokens} tokens | "
                    f"eval time = {sample_ms:5.2f} ms / 1 token (q={qkey})"
                ),
            },
        )
        await _sleep_step(step_delay_ms)

    branch_calls = len(normalized_questions)
    yield clock.emit(
        "run_completed",
        0.3,
        {
            "model": "jevulator",
            "answers": answers,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": branch_calls,
                "branch_calls": branch_calls,
                "reused_tokens": total_reused,
                "recomputed_tokens": total_recomputed,
            },
            "timings": {
                "prefill_ms": round(prefill_ms, 3),
                "branch_ms": round(branch_ms_total, 3),
                "total_ms": round(clock.elapsed_ms, 3),
                "reused_tokens": total_reused,
                "recomputed_tokens": total_recomputed,
                "ctx_checkpoints": ctx_checkpoints,
            },
        },
    )


def _decode_top_candidates(
    token: str, step: int, seed_key: str
) -> tuple[list[dict[str, Any]], float]:
    alt_a = _DECODE_VOCAB[(step + 3) % len(_DECODE_VOCAB)]
    alt_b = _DECODE_VOCAB[(step + 7) % len(_DECODE_VOCAB)]
    labels = [token, alt_a if alt_a != token else " also", alt_b if alt_b != token else " then"]
    raw_weights = [
        math.exp(1.8 + _stable_unit_float(f"{seed_key}:d0:{step}")),
        math.exp(0.3 + _stable_unit_float(f"{seed_key}:d1:{step}")),
        math.exp(-0.2 + _stable_unit_float(f"{seed_key}:d2:{step}")),
    ]
    total = sum(raw_weights)
    probs = [round(w / total, 6) for w in raw_weights]
    candidates = [{"token": tok, "prob": p} for tok, p in zip(labels, probs)]
    conf = confidence({str(i): p for i, p in enumerate(probs)})
    return candidates, round(conf, 6)


async def stream_decode_mock(
    prompt: str,
    *,
    max_tokens: int = 28,
    ctx_checkpoints: bool = True,
    step_delay_ms: float = 35.0,
    perturbation_seed: int = 0,
) -> AsyncIterator[ForwardPassEvent]:
    """Stream deterministic autoregressive token-by-token mock decode events."""
    _validate_stream_args(step_delay_ms)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")

    prompt_tokens = max(12, len(prompt) // 4)
    seed_key = f"{prompt}:{perturbation_seed}"
    clock = _EventClock()

    yield clock.emit(
        "run_started",
        0.5,
        {
            "execution_mode": "decode",
            "model": "Qwen3.6-35B-A3B",
            "layers": TOTAL_LAYERS,
            "full_attention_layers": FULL_ATTENTION_LAYERS,
            "ctx_checkpoints": ctx_checkpoints,
            "perturbation_seed": perturbation_seed,
            "prompt_tokens": prompt_tokens,
            "max_tokens": max_tokens,
        },
    )
    await _sleep_step(step_delay_ms)

    prefix_events, prefill_ms = _build_prefix_chunks(clock, prompt_tokens, seed_key)
    for event in prefix_events:
        yield event
        await _sleep_step(step_delay_ms)

    yield clock.emit(
        "checkpoint_event",
        1.0,
        {
            "action": "save" if ctx_checkpoints else "miss",
            "checkpoint_id": "ckpt_decode_0",
            "n_tokens": prompt_tokens,
            "reused_tokens": prompt_tokens if ctx_checkpoints else 0,
            "recomputed_tokens": 0 if ctx_checkpoints else prompt_tokens,
            "penalty_ms": 0.0 if ctx_checkpoints else round(prefill_ms * 0.25, 2),
        },
    )
    await _sleep_step(step_delay_ms)

    offset = int(_stable_unit_float(seed_key) * len(_DECODE_VOCAB))
    pieces: list[str] = []
    decode_ms_total = 0.0

    for step in range(max_tokens):
        token = _DECODE_VOCAB[(offset + step) % len(_DECODE_VOCAB)]
        pieces.append(token)
        candidates, conf = _decode_top_candidates(token, step, seed_key)
        tok_ms = round(14.0 + _stable_unit_float(f"{seed_key}:ms:{step}") * 6.0, 2)
        decode_ms_total += tok_ms

        yield clock.emit(
            "decode_token",
            tok_ms,
            {
                "token_index": step,
                "token": token,
                "text_so_far": "".join(pieces),
                "top_probs": candidates,
                "confidence": conf,
                "decode_ms": tok_ms,
                "layers": _build_layer_slice(0, TOTAL_LAYERS - 1, f"{seed_key}:tok:{step}"),
            },
        )
        await _sleep_step(step_delay_ms)

    yield clock.emit(
        "stdout_line",
        0.2,
        {
            "stream": "stdout",
            "level": "info",
            "line": (
                f"eval time = {decode_ms_total:7.2f} ms / {max_tokens} runs "
                f"({decode_ms_total / max_tokens:5.2f} ms per token)"
            ),
        },
    )
    await _sleep_step(step_delay_ms)

    yield clock.emit(
        "run_completed",
        0.3,
        {
            "model": "jevulator-decode-mock",
            "text": "".join(pieces),
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": max_tokens,
                "reused_tokens": prompt_tokens if ctx_checkpoints else 0,
                "recomputed_tokens": 0 if ctx_checkpoints else prompt_tokens,
            },
            "timings": {
                "prefill_ms": round(prefill_ms, 3),
                "decode_ms": round(decode_ms_total, 3),
                "total_ms": round(clock.elapsed_ms, 3),
                "reused_tokens": prompt_tokens if ctx_checkpoints else 0,
                "recomputed_tokens": 0 if ctx_checkpoints else prompt_tokens,
                "ctx_checkpoints": ctx_checkpoints,
            },
        },
    )
