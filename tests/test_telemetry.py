"""Unit tests for telemetry schemas, safe `.jevtrace` I/O, and A/B trace diffing."""

import math

import pytest
from pydantic import ValidationError

from src.jevulator.telemetry import (
    FixturePayload,
    ForwardPassEvent,
    JevTrace,
    QuestionSpec,
    diff_traces,
    list_traces,
    load_trace,
    sanitize_trace_id,
    save_trace,
)


def test_question_spec_valid_and_invalid_cases():
    noul = QuestionSpec(type="noul", instructions="Is it urgent?")
    assert noul.type == "noul"

    choice = QuestionSpec(
        type="choice",
        instructions="Pick team",
        criteria={"billing": "Payments", "tech": "Bugs"},
    )
    assert choice.criteria == {"billing": "Payments", "tech": "Bugs"}

    score = QuestionSpec(
        type="score",
        instructions="Rate severity",
        criteria=["Low", "High"],
    )
    assert len(score.criteria) == 2

    invalid_payloads = [
        {"type": "unknown", "instructions": "Bad type"},
        {"type": "noul", "instructions": "   "},
        {"type": "noul", "instructions": "Valid", "criteria": ["extra"]},
        {"type": "choice", "instructions": "No criteria"},
        {"type": "choice", "instructions": "Empty dict", "criteria": {}},
        {"type": "choice", "instructions": "List criteria", "criteria": ["a", "b"]},
        {"type": "choice", "instructions": "Blank desc", "criteria": {"a": "  "}},
        {"type": "score", "instructions": "Too short", "criteria": ["Only one"]},
        {"type": "score", "instructions": "Dict criteria", "criteria": {"0": "a", "1": "b"}},
        {"type": "score", "instructions": "Blank item", "criteria": ["ok", ""]},
    ]
    for bad in invalid_payloads:
        with pytest.raises(ValidationError):
            QuestionSpec.model_validate(bad)


def test_fixture_payload_validation():
    valid = FixturePayload(
        name="demo",
        state=[{"role": "user", "content": "hello"}],
        questions={"q1": QuestionSpec(type="noul", instructions="Valid?")},
    )
    assert valid.name == "demo"

    with pytest.raises(ValidationError):
        FixturePayload(state="   ", questions={"q1": {"type": "noul", "instructions": "x"}})
    with pytest.raises(ValidationError):
        FixturePayload(state={}, questions={"q1": {"type": "noul", "instructions": "x"}})
    with pytest.raises(ValidationError):
        FixturePayload(state="ok", questions={})


def test_sanitize_trace_id_rejects_traversal_and_unsafe_names():
    assert sanitize_trace_id("run-01_a.jevtrace") == "run-01_a"
    assert sanitize_trace_id("baseline_1") == "baseline_1"

    bad_ids = [
        "",
        "   ",
        "../secret",
        "..\\secret",
        "dir/trace",
        "a..b",
        ".hidden",
        "bad id with spaces",
        "trace$name",
    ]
    for bad in bad_ids:
        with pytest.raises(ValueError):
            sanitize_trace_id(bad)


def test_save_load_and_list_traces(tmp_path):
    trace = JevTrace(
        trace_id="trace_alpha",
        created_at="2026-12-13T10:00:00+00:00",
        events=[
            ForwardPassEvent(seq=0, timestamp_ms=0.5, kind="run_started", data={"layers": 36}),
            ForwardPassEvent(seq=1, timestamp_ms=12.5, kind="run_completed", data={}),
        ],
        result={
            "answers": {"q1": {"type": "noul", "noul": 0.8}},
            "timings": {"prefill_ms": 8.0, "total_ms": 12.5, "reused_tokens": 64},
        },
    )
    saved_path = save_trace(trace, tmp_path)
    assert saved_path == tmp_path.resolve() / "trace_alpha.jevtrace"

    loaded = load_trace("trace_alpha", tmp_path)
    assert loaded.trace_id == "trace_alpha"
    assert len(loaded.events) == 2

    # Empty or corrupt files should be ignored by list_traces without raising
    (tmp_path / "empty.jevtrace").write_text("", encoding="utf-8")
    (tmp_path / "corrupt.jevtrace").write_text("{not json", encoding="utf-8")

    listed = list_traces(tmp_path)
    assert len(listed) == 1
    assert listed[0]["trace_id"] == "trace_alpha"
    assert listed[0]["reused_tokens"] == 64

    with pytest.raises(FileNotFoundError):
        load_trace("does_not_exist", tmp_path)
    assert list_traces(tmp_path / "nonexistent") == []


def test_diff_traces_computes_question_and_timing_deltas():
    trace_a = JevTrace(
        trace_id="trace_a",
        ctx_checkpoints=True,
        result={
            "answers": {
                "urgent": {"type": "noul", "noul": 0.4},
                "team": {
                    "type": "choice",
                    "choice": "billing",
                    "confidence": 0.6,
                    "probabilities": {"billing": 0.8, "tech": 0.2},
                },
                "severity": {
                    "type": "score",
                    "score": 1.0,
                    "confidence": 0.5,
                    "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2},
                },
            },
            "timings": {"prefill_ms": 40.0, "total_ms": 60.0, "reused_tokens": 120},
        },
    )
    trace_b = JevTrace(
        trace_id="trace_b",
        ctx_checkpoints=False,
        result={
            "answers": {
                "urgent": {"type": "noul", "noul": 0.75},
                "team": {
                    "type": "choice",
                    "choice": "tech",
                    "confidence": 0.7,
                    "probabilities": {"billing": 0.15, "tech": 0.85},
                },
                "severity": {
                    "type": "score",
                    "score": 1.6,
                    "confidence": 0.65,
                    "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
                },
            },
            "timings": {"prefill_ms": 140.0, "total_ms": 175.0, "reused_tokens": 0},
        },
    )

    diff = diff_traces(trace_a, trace_b)
    assert diff["prefill_ms_delta"] == 100.0
    assert diff["total_ms_delta"] == 115.0
    assert diff["reused_tokens_delta"] == -120

    q_urgent = diff["questions"]["urgent"]
    assert q_urgent["winner_changed"] is True
    assert math.isclose(q_urgent["prob_deltas"]["yes"], 0.35)
    assert math.isclose(q_urgent["prob_deltas"]["no"], -0.35)

    q_team = diff["questions"]["team"]
    assert q_team["winner_changed"] is True
    assert math.isclose(q_team["prob_deltas"]["billing"], -0.65)
    assert math.isclose(q_team["prob_deltas"]["tech"], 0.65)
    assert math.isclose(q_team["confidence_delta"], 0.1)

    q_sev = diff["questions"]["severity"]
    assert q_sev["winner_changed"] is True
    assert math.isclose(q_sev["score_delta"], 0.6)
    assert math.isclose(q_sev["confidence_delta"], 0.15)
