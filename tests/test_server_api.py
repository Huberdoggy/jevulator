"""Integration tests for FastAPI REST & WebSocket endpoints."""

import json

from fastapi.testclient import TestClient

from src.jevulator.server import create_app


def _sample_fixture_payload():
    return {
        "name": "Custom Triage",
        "description": "Custom test fixture",
        "state": "CPU usage spiked to 99% during shader compile.",
        "questions": {
            "urgent": {"type": "noul", "instructions": "Is this urgent?"},
            "owner": {
                "type": "choice",
                "instructions": "Assign owner",
                "criteria": {"gfx": "Graphics team", "sys": "Systems team"},
            },
        },
    }


def test_health_and_fixtures_skip_empty_template(tmp_path):
    fixtures_dir = tmp_path / "fixtures"
    fixtures_dir.mkdir()
    (fixtures_dir / "TEMPLATE.json").write_text("", encoding="utf-8")
    (fixtures_dir / "broken.json").write_text("{bad json", encoding="utf-8")
    (fixtures_dir / "valid_sample.json").write_text(
        json.dumps(_sample_fixture_payload()), encoding="utf-8"
    )

    app = create_app(traces_dir=tmp_path / "traces", fixtures_dir=fixtures_dir)
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.get("/api/fixtures")
    assert resp.status_code == 200
    fixtures = resp.json()["fixtures"]
    assert len(fixtures) == 1
    assert fixtures[0]["id"] == "valid_sample"
    assert fixtures[0]["question_count"] == 2


def test_create_fixture_validation_and_persistence(tmp_path):
    fixtures_dir = tmp_path / "fixtures"
    app = create_app(traces_dir=tmp_path / "traces", fixtures_dir=fixtures_dir)
    client = TestClient(app)

    # Reject TEMPLATE overwrites and invalid schemas
    for bad_id in ["TEMPLATE", "TEMPLATE.json", "../escape", ""]:
        bad_payload = {**_sample_fixture_payload(), "id": bad_id}
        res = client.post("/api/fixtures", json=bad_payload)
        assert res.status_code == 422

    bad_schema = {"state": "   ", "questions": {}}
    assert client.post("/api/fixtures", json=bad_schema).status_code == 422

    # Save valid custom fixture
    ok = client.post("/api/fixtures", json={**_sample_fixture_payload(), "id": "shader_spike"})
    assert ok.status_code == 201
    assert ok.json()["id"] == "shader_spike"
    assert (fixtures_dir / "shader_spike.json").is_file()


def test_preview_traces_and_diff_endpoints(tmp_path):
    app = create_app(traces_dir=tmp_path / "traces", fixtures_dir=tmp_path / "fixtures")
    client = TestClient(app)

    # Empty traces initially
    assert client.get("/api/traces").json()["traces"] == []
    assert client.get("/api/traces/missing_id").status_code == 404
    assert client.get("/api/traces/bad..id").status_code == 422

    # Run two preview evaluations (checkpoints on vs off)
    payload_a = {
        "trace_id": "run_ckpt_on",
        "state": _sample_fixture_payload()["state"],
        "questions": _sample_fixture_payload()["questions"],
        "ctx_checkpoints": True,
        "perturbation_seed": 0,
    }
    payload_b = {
        "trace_id": "run_ckpt_off",
        "state": _sample_fixture_payload()["state"],
        "questions": _sample_fixture_payload()["questions"],
        "ctx_checkpoints": False,
        "perturbation_seed": 7,
    }

    res_a = client.post("/api/run/preview", json=payload_a)
    res_b = client.post("/api/run/preview", json=payload_b)
    assert res_a.status_code == 200
    assert res_b.status_code == 200
    assert res_a.json()["result"]["answers"]["urgent"]["type"] == "noul"

    # Invalid preview input rejected with 422
    assert client.post("/api/run/preview", json={"execution_mode": "decode"}).status_code == 422

    # Trace list & fetch
    traces = client.get("/api/traces").json()["traces"]
    assert {t["trace_id"] for t in traces} == {"run_ckpt_on", "run_ckpt_off"}
    fetched = client.get("/api/traces/run_ckpt_on")
    assert fetched.status_code == 200
    assert fetched.json()["trace_id"] == "run_ckpt_on"

    # Import trace
    imported_trace = {**fetched.json(), "trace_id": "imported_copy"}
    imp = client.post("/api/traces/import", json=imported_trace)
    assert imp.status_code == 201
    assert client.get("/api/traces/imported_copy").status_code == 200

    # Diff endpoints
    diff_res = client.post(
        "/api/traces/diff",
        json={"trace_a_id": "run_ckpt_on", "trace_b_id": "run_ckpt_off"},
    )
    assert diff_res.status_code == 200
    diff_body = diff_res.json()
    assert diff_body["reused_tokens_delta"] < 0
    assert diff_body["prefill_ms_delta"] > 0

    missing_diff = client.post(
        "/api/traces/diff",
        json={"trace_a_id": "run_ckpt_on", "trace_b_id": "nope"},
    )
    assert missing_diff.status_code == 404


def test_websocket_forward_pass_and_static_mount(tmp_path):
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>Jevulator</body></html>", encoding="utf-8")

    app = create_app(
        traces_dir=tmp_path / "traces",
        fixtures_dir=tmp_path / "fixtures",
        static_dir=static_dir,
    )
    client = TestClient(app)

    # Static fallback works without shadowing API
    assert client.get("/").status_code == 200
    assert "Jevulator" in client.get("/").text
    assert client.get("/api/health").status_code == 200

    # End-to-end Jevulator WS run
    events = []
    with client.websocket_connect("/ws/forward-pass") as ws:
        ws.send_json(
            {
                "execution_mode": "jevulator",
                "trace_id": "ws_jev_run",
                "state": _sample_fixture_payload()["state"],
                "questions": _sample_fixture_payload()["questions"],
                "step_delay_ms": 0.0,
            }
        )
        while True:
            try:
                events.append(ws.receive_json())
            except Exception:
                break

    kinds = [ev["kind"] for ev in events]
    assert kinds[0] == "run_started"
    assert kinds[-1] == "run_completed"
    assert "prefill_chunk" in kinds
    assert "checkpoint_event" in kinds
    assert "branch_probe" in kinds
    assert events[-1]["data"]["trace_id"] == "ws_jev_run"
    assert client.get("/api/traces/ws_jev_run").status_code == 200

    # End-to-end Decode WS run
    decode_events = []
    with client.websocket_connect("/ws/forward-pass") as ws:
        ws.send_json(
            {
                "mode": "decode",
                "prompt": "Analyze GPU thermal drift.",
                "max_tokens": 6,
                "step_delay_ms": 0.0,
                "save": False,
            }
        )
        while True:
            try:
                decode_events.append(ws.receive_json())
            except Exception:
                break
    assert [e["kind"] for e in decode_events].count("decode_token") == 6

    # Invalid WS payload sends run_error
    with client.websocket_connect("/ws/forward-pass") as ws:
        ws.send_json({"execution_mode": "jevulator", "state": "", "questions": {}})
        err = ws.receive_json()
        assert err["kind"] == "run_error"
