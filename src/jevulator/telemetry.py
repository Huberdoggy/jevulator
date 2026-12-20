"""Telemetry schemas, safe `.jevtrace` persistence, and counterfactual A/B trace diffing."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .confidence import confidence

TRACE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

EventKind = Literal[
    "run_started",
    "stdout_line",
    "prefill_chunk",
    "checkpoint_event",
    "branch_probe",
    "decode_token",
    "run_completed",
    "run_error",
]


class QuestionSpec(BaseModel):
    """Validated Jevulator question definition (`noul`, `choice`, or `score`)."""

    type: Literal["noul", "choice", "score"]
    instructions: str
    criteria: dict[str, str] | list[str] | None = None

    @field_validator("instructions")
    @classmethod
    def _validate_instructions(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("instructions must be a non-empty string")
        return value

    @model_validator(mode="after")
    def _validate_criteria_for_type(self) -> QuestionSpec:
        if self.type == "noul":
            if self.criteria is not None:
                raise ValueError("noul questions must not define criteria")
            return self
        if self.type == "choice":
            _validate_choice_criteria(self.criteria)
            return self
        _validate_score_criteria(self.criteria)
        return self


def _validate_choice_criteria(criteria: Any) -> None:
    if not isinstance(criteria, dict) or not criteria:
        raise ValueError("choice questions require criteria as a non-empty dict")
    for key, desc in criteria.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("choice criteria keys must be non-empty strings")
        if not isinstance(desc, str) or not desc.strip():
            raise ValueError("choice criteria descriptions must be non-empty strings")


def _validate_score_criteria(criteria: Any) -> None:
    if not isinstance(criteria, list) or len(criteria) < 2:
        raise ValueError("score questions require criteria as a list of at least 2 strings")
    for item in criteria:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("score criteria entries must be non-empty strings")


class FixturePayload(BaseModel):
    """Validated request/fixture bundle containing state and >=1 question."""

    name: str | None = None
    description: str | None = None
    state: str | list[dict[str, Any]] | dict[str, Any]
    questions: dict[str, QuestionSpec]

    @field_validator("state")
    @classmethod
    def _validate_state(
        cls, value: str | list[dict[str, Any]] | dict[str, Any]
    ) -> str | list[dict[str, Any]] | dict[str, Any]:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("state string must not be empty")
            return value
        if not value:
            raise ValueError("state must not be empty")
        return value

    @field_validator("questions")
    @classmethod
    def _validate_questions(cls, value: dict[str, QuestionSpec]) -> dict[str, QuestionSpec]:
        if not value:
            raise ValueError("questions must contain at least one question")
        for key in value:
            if not isinstance(key, str) or not key.strip():
                raise ValueError("question keys must be non-empty strings")
        return value


class ForwardPassEvent(BaseModel):
    """Single timestamped telemetry frame emitted during a forward pass."""

    seq: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0.0)
    kind: EventKind
    data: dict[str, Any] = Field(default_factory=dict)


class JevTrace(BaseModel):
    """Self-contained `.jevtrace` replay and counterfactual diff bundle."""

    trace_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_mode: str = "mock"
    execution_mode: str = "jevulator"
    ctx_checkpoints: bool = True
    model_meta: dict[str, Any] = Field(default_factory=dict)
    request: dict[str, Any] = Field(default_factory=dict)
    events: list[ForwardPassEvent] = Field(default_factory=list)
    result: dict[str, Any] = Field(default_factory=dict)

    @field_validator("trace_id")
    @classmethod
    def _validate_trace_id(cls, value: str) -> str:
        return sanitize_trace_id(value)


def sanitize_trace_id(trace_id: str) -> str:
    """Validate a trace identifier and reject path-traversal or unsafe characters."""
    if not isinstance(trace_id, str):
        raise ValueError("trace_id must be a string")
    cleaned = trace_id.strip()
    if cleaned.endswith(".jevtrace"):
        cleaned = cleaned[: -len(".jevtrace")]
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"invalid trace_id: {trace_id!r}")
    if not TRACE_ID_PATTERN.match(cleaned):
        raise ValueError(f"invalid trace_id: {trace_id!r}")
    return cleaned


def _resolve_trace_path(trace_id: str, traces_dir: Path | str) -> Path:
    safe_id = sanitize_trace_id(trace_id)
    base = Path(traces_dir).resolve()
    target = (base / f"{safe_id}.jevtrace").resolve()
    if target.parent != base:
        raise ValueError(f"trace path escapes traces_dir: {trace_id!r}")
    return target


def save_trace(trace: JevTrace, traces_dir: Path | str) -> Path:
    """Persist a `JevTrace` to `<traces_dir>/<trace_id>.jevtrace`."""
    base = Path(traces_dir)
    base.mkdir(parents=True, exist_ok=True)
    target = _resolve_trace_path(trace.trace_id, base)
    target.write_text(trace.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return target


def load_trace(trace_id: str, traces_dir: Path | str) -> JevTrace:
    """Load and validate a `.jevtrace` file by `trace_id`."""
    target = _resolve_trace_path(trace_id, traces_dir)
    if not target.is_file():
        raise FileNotFoundError(f"trace not found: {trace_id!r}")
    return JevTrace.model_validate_json(target.read_text(encoding="utf-8"))


def list_traces(traces_dir: Path | str) -> list[dict[str, Any]]:
    """Return summary metadata for all valid `.jevtrace` files in `traces_dir`."""
    base = Path(traces_dir)
    if not base.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.jevtrace")):
        summary = _summarize_trace_file(path)
        if summary is not None:
            summaries.append(summary)
    summaries.sort(key=lambda item: item["created_at"], reverse=True)
    return summaries


def _summarize_trace_file(path: Path) -> dict[str, Any] | None:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    try:
        trace = JevTrace.model_validate_json(raw)
    except Exception:
        return None
    timings = _extract_timing_metrics(trace)
    return {
        "trace_id": trace.trace_id,
        "created_at": trace.created_at,
        "source_mode": trace.source_mode,
        "execution_mode": trace.execution_mode,
        "ctx_checkpoints": trace.ctx_checkpoints,
        "event_count": len(trace.events),
        "question_count": len(trace.result.get("answers", {})),
        "total_ms": timings["total_ms"],
        "prefill_ms": timings["prefill_ms"],
        "reused_tokens": timings["reused_tokens"],
    }


def _extract_answer_profile(answer: dict[str, Any] | None) -> dict[str, Any]:
    if not answer:
        return {"type": None, "probs": {}, "confidence": None, "score": None, "winner": None}
    qtype = answer.get("type")
    if qtype == "noul":
        p_yes = float(answer["noul"])
        p_no = max(0.0, 1.0 - p_yes)
        probs = {"yes": p_yes, "no": p_no}
        return {
            "type": "noul",
            "probs": probs,
            "confidence": confidence({"A": p_yes, "B": p_no}),
            "score": None,
            "winner": "yes" if p_yes >= 0.5 else "no",
        }
    probs = {str(k): float(v) for k, v in answer.get("probabilities", {}).items()}
    winner = answer.get("choice")
    if winner is None and probs:
        winner = max(probs, key=probs.get)
    return {
        "type": qtype,
        "probs": probs,
        "confidence": float(answer["confidence"]) if "confidence" in answer else None,
        "score": float(answer["score"]) if "score" in answer else None,
        "winner": winner,
    }


def _diff_question(ans_a: dict[str, Any] | None, ans_b: dict[str, Any] | None) -> dict[str, Any]:
    prof_a = _extract_answer_profile(ans_a)
    prof_b = _extract_answer_profile(ans_b)
    all_labels = list(dict.fromkeys([*prof_a["probs"].keys(), *prof_b["probs"].keys()]))
    prob_deltas = {
        lab: round(prof_b["probs"].get(lab, 0.0) - prof_a["probs"].get(lab, 0.0), 6)
        for lab in all_labels
    }
    conf_a, conf_b = prof_a["confidence"], prof_b["confidence"]
    conf_delta = round(conf_b - conf_a, 6) if conf_a is not None and conf_b is not None else None
    score_a, score_b = prof_a["score"], prof_b["score"]
    score_delta = (
        round(score_b - score_a, 6) if score_a is not None and score_b is not None else None
    )
    return {
        "type": prof_b["type"] or prof_a["type"],
        "winner_a": prof_a["winner"],
        "winner_b": prof_b["winner"],
        "winner_changed": prof_a["winner"] != prof_b["winner"],
        "prob_deltas": prob_deltas,
        "confidence_a": conf_a,
        "confidence_b": conf_b,
        "confidence_delta": conf_delta,
        "score_a": score_a,
        "score_b": score_b,
        "score_delta": score_delta,
    }


def _extract_timing_metrics(trace: JevTrace) -> dict[str, float | int]:
    timings = trace.result.get("timings", {})
    usage = trace.result.get("usage", {})
    prefill_ms = timings.get("prefill_ms")
    total_ms = timings.get("total_ms")
    reused_tokens = timings.get("reused_tokens", usage.get("reused_tokens"))

    if prefill_ms is None:
        prefill_ms = sum(
            float(ev.data.get("chunk_ms", 0.0)) for ev in trace.events if ev.kind == "prefill_chunk"
        )
    if total_ms is None:
        total_ms = trace.events[-1].timestamp_ms if trace.events else 0.0
    if reused_tokens is None:
        reused_tokens = sum(
            int(ev.data.get("reused_tokens", 0))
            for ev in trace.events
            if ev.kind == "checkpoint_event"
        )

    return {
        "prefill_ms": round(float(prefill_ms), 3),
        "total_ms": round(float(total_ms), 3),
        "reused_tokens": int(reused_tokens),
    }


def diff_traces(trace_a: JevTrace, trace_b: JevTrace) -> dict[str, Any]:
    """Compute per-question probability/confidence/score deltas and timing deltas (B - A)."""
    answers_a = trace_a.result.get("answers", {})
    answers_b = trace_b.result.get("answers", {})
    keys = list(dict.fromkeys([*answers_a.keys(), *answers_b.keys()]))
    per_question = {k: _diff_question(answers_a.get(k), answers_b.get(k)) for k in keys}

    metrics_a = _extract_timing_metrics(trace_a)
    metrics_b = _extract_timing_metrics(trace_b)
    prefill_delta = round(float(metrics_b["prefill_ms"]) - float(metrics_a["prefill_ms"]), 3)
    total_delta = round(float(metrics_b["total_ms"]) - float(metrics_a["total_ms"]), 3)
    reused_delta = int(metrics_b["reused_tokens"]) - int(metrics_a["reused_tokens"])

    return {
        "trace_a_id": trace_a.trace_id,
        "trace_b_id": trace_b.trace_id,
        "questions": per_question,
        "prefill_ms_delta": prefill_delta,
        "total_ms_delta": total_delta,
        "reused_tokens_delta": reused_delta,
        "timing": {
            "prefill_ms_a": metrics_a["prefill_ms"],
            "prefill_ms_b": metrics_b["prefill_ms"],
            "prefill_ms_delta": prefill_delta,
            "total_ms_a": metrics_a["total_ms"],
            "total_ms_b": metrics_b["total_ms"],
            "total_ms_delta": total_delta,
            "reused_tokens_a": metrics_a["reused_tokens"],
            "reused_tokens_b": metrics_b["reused_tokens"],
            "reused_tokens_delta": reused_delta,
        },
    }
