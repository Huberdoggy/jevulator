"""Tests for deterministic mock forward-pass emulator."""

import asyncio

import pytest
from pydantic import ValidationError

from src.jevulator.mock_emulator import (
    FULL_ATTENTION_LAYERS,
    TOTAL_LAYERS,
    stream_decode_mock,
    stream_jevulator_mock,
)

SAMPLE_STATE = "GPU 4K avg fps dropped from 250.46 to 245.30 (-2.06%) under thermal load."
SAMPLE_QUESTIONS = {
    "regression": {
        "type": "noul",
        "instructions": "Is there a frame-rate regression?",
    },
    "cause": {
        "type": "choice",
        "instructions": "Likely cause?",
        "criteria": {
            "thermal": "Thermal clock throttling",
            "driver": "Driver pipeline stall",
            "noise": "Run-to-run variance",
        },
    },
    "severity": {
        "type": "score",
        "instructions": "Severity level?",
        "criteria": ["Negligible", "Noticeable", "Blocking"],
    },
}


async def _collect(agen):
    return [ev async for ev in agen]


def test_jevulator_mock_is_deterministic_and_sensitive_to_seed():
    run1 = asyncio.run(
        _collect(
            stream_jevulator_mock(
                SAMPLE_STATE, SAMPLE_QUESTIONS, ctx_checkpoints=True, step_delay_ms=0.0
            )
        )
    )
    run2 = asyncio.run(
        _collect(
            stream_jevulator_mock(
                SAMPLE_STATE, SAMPLE_QUESTIONS, ctx_checkpoints=True, step_delay_ms=0.0
            )
        )
    )
    assert [e.model_dump() for e in run1] == [e.model_dump() for e in run2]

    perturbed = asyncio.run(
        _collect(
            stream_jevulator_mock(
                SAMPLE_STATE,
                SAMPLE_QUESTIONS,
                ctx_checkpoints=True,
                step_delay_ms=0.0,
                perturbation_seed=42,
            )
        )
    )
    ans1 = run1[-1].data["answers"]
    ans_p = perturbed[-1].data["answers"]
    assert ans1 != ans_p


def test_jevulator_mock_hybrid_layers_and_checkpoint_reuse_deltas():
    on_events = asyncio.run(
        _collect(
            stream_jevulator_mock(
                SAMPLE_STATE, SAMPLE_QUESTIONS, ctx_checkpoints=True, step_delay_ms=0.0
            )
        )
    )
    off_events = asyncio.run(
        _collect(
            stream_jevulator_mock(
                SAMPLE_STATE, SAMPLE_QUESTIONS, ctx_checkpoints=False, step_delay_ms=0.0
            )
        )
    )

    # Verify 36-layer hybrid topology (every 4th layer full_attention, others gated_deltanet)
    prefix_chunks = [
        e for e in on_events if e.kind == "prefill_chunk" and e.data["phase"] == "prefix"
    ]
    seen_layers = {
        layer["layer"]: layer["kind"] for chunk in prefix_chunks for layer in chunk.data["layers"]
    }
    assert len(seen_layers) == TOTAL_LAYERS == 36
    assert [idx for idx, k in seen_layers.items() if k == "full_attention"] == FULL_ATTENTION_LAYERS
    assert all(
        seen_layers[idx] == "gated_deltanet"
        for idx in range(TOTAL_LAYERS)
        if idx not in FULL_ATTENTION_LAYERS
    )

    # Verify stdout parity lines and branch probes
    assert any(e.kind == "stdout_line" for e in on_events)
    probes = [e for e in on_events if e.kind == "branch_probe"]
    assert len(probes) == 3
    assert all(probe.data["grammar"].startswith("root ::=") for probe in probes)

    # Checkpoint actions & latency/reuse comparison
    on_ckpts = [e.data["action"] for e in on_events if e.kind == "checkpoint_event"]
    off_ckpts = [e.data["action"] for e in off_events if e.kind == "checkpoint_event"]
    assert on_ckpts[0] == "save"
    assert on_ckpts.count("rollback") == 3
    assert off_ckpts.count("miss") == 3

    on_done = on_events[-1].data
    off_done = off_events[-1].data
    assert on_done["model"] == "jevulator"
    assert on_done["usage"]["branch_calls"] == 3
    assert on_done["timings"]["reused_tokens"] > 0
    assert off_done["timings"]["reused_tokens"] == 0
    assert off_done["timings"]["recomputed_tokens"] > 0
    assert off_done["timings"]["prefill_ms"] > on_done["timings"]["prefill_ms"]
    assert off_done["timings"]["total_ms"] > on_done["timings"]["total_ms"]

    # Predictions remain identical when only ctx_checkpoints changes
    assert on_done["answers"] == off_done["answers"]


def test_decode_mock_streams_expected_tokens():
    events = asyncio.run(
        _collect(
            stream_decode_mock(
                "Summarize the GPU frame delta.",
                max_tokens=10,
                ctx_checkpoints=True,
                step_delay_ms=0.0,
            )
        )
    )
    decode_events = [e for e in events if e.kind == "decode_token"]
    assert len(decode_events) == 10
    assert events[0].kind == "run_started"
    assert events[-1].kind == "run_completed"
    assert events[-1].data["usage"]["output_tokens"] == 10
    assert events[-1].data["text"] == decode_events[-1].data["text_so_far"]


def test_mock_emulator_rejects_invalid_inputs():
    with pytest.raises(ValidationError):
        asyncio.run(_collect(stream_jevulator_mock("   ", SAMPLE_QUESTIONS, step_delay_ms=0.0)))
    with pytest.raises(ValidationError):
        asyncio.run(_collect(stream_jevulator_mock(SAMPLE_STATE, {}, step_delay_ms=0.0)))
    with pytest.raises(ValueError):
        asyncio.run(
            _collect(stream_jevulator_mock(SAMPLE_STATE, SAMPLE_QUESTIONS, step_delay_ms=-1.0))
        )
    with pytest.raises(ValueError):
        asyncio.run(_collect(stream_decode_mock("   ", max_tokens=5, step_delay_ms=0.0)))
    with pytest.raises(ValueError):
        asyncio.run(_collect(stream_decode_mock("hello", max_tokens=0, step_delay_ms=0.0)))
