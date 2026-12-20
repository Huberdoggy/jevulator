"""FastAPI + WebSocket backend server for Jevulator telemetry, fixtures, and traces."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from .mock_emulator import stream_decode_mock, stream_jevulator_mock
from .telemetry import (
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

FIXTURE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class CreateFixtureRequest(FixturePayload):
    """Request payload for saving a custom fixture JSON file."""

    id: str | None = None


class DiffTracesRequest(BaseModel):
    """Request payload for A/B diffing two traces by ID or inline object."""

    trace_a_id: str | None = None
    trace_b_id: str | None = None
    trace_a: JevTrace | None = None
    trace_b: JevTrace | None = None


class RunRequest(BaseModel):
    """Shared request schema for preview runs and WebSocket forward-pass streams."""

    execution_mode: Literal["jevulator", "decode"] = "jevulator"
    state: str | list[dict[str, Any]] | dict[str, Any] | None = None
    questions: dict[str, QuestionSpec] | None = None
    prompt: str | None = None
    max_tokens: int = Field(default=28, ge=1, le=512)
    ctx_checkpoints: bool = True
    step_delay_ms: float = Field(default=35.0, ge=0.0, le=5000.0)
    perturbation_seed: int = 0
    trace_id: str | None = None
    save: bool = True


def _sanitize_fixture_id(raw_id: str | None, payload: FixturePayload) -> str:
    if raw_id is not None:
        candidate = raw_id.strip()
        if candidate.lower().endswith(".json"):
            candidate = candidate[:-5]
    elif payload.name and payload.name.strip():
        candidate = re.sub(r"[^A-Za-z0-9._-]+", "_", payload.name.strip()).strip("_")
    else:
        digest = hashlib.sha256(payload.model_dump_json().encode("utf-8")).hexdigest()[:10]
        candidate = f"custom_{digest}"

    if (
        not candidate
        or candidate.upper() == "TEMPLATE"
        or ".." in candidate
        or "/" in candidate
        or "\\" in candidate
        or not FIXTURE_ID_PATTERN.match(candidate)
    ):
        raise HTTPException(status_code=422, detail=f"invalid or reserved fixture id: {raw_id!r}")
    return candidate


def _load_fixture_item(path: Path) -> dict[str, Any] | None:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        payload = FixturePayload.model_validate(parsed)
    except Exception:
        return None
    return {
        "id": path.stem,
        "filename": path.name,
        "name": payload.name or path.stem,
        "description": payload.description,
        "state": payload.state,
        "questions": {k: v.model_dump(exclude_none=True) for k, v in payload.questions.items()},
        "question_count": len(payload.questions),
    }


def _build_trace_id(requested_id: str | None, mode: str) -> str:
    if requested_id is not None:
        return sanitize_trace_id(requested_id)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    return f"trace_{mode}_{stamp}"


def _resolve_stream(req: RunRequest, *, delay_override: float | None = None):
    delay = req.step_delay_ms if delay_override is None else delay_override
    if req.execution_mode == "jevulator":
        if req.state is None or req.questions is None:
            raise ValueError("jevulator mode requires non-empty state and questions")
        FixturePayload(state=req.state, questions=req.questions)
        return stream_jevulator_mock(
            req.state,
            req.questions,
            ctx_checkpoints=req.ctx_checkpoints,
            step_delay_ms=delay,
            perturbation_seed=req.perturbation_seed,
        )
    if not req.prompt or not req.prompt.strip():
        raise ValueError("decode mode requires a non-empty prompt")
    return stream_decode_mock(
        req.prompt,
        max_tokens=req.max_tokens,
        ctx_checkpoints=req.ctx_checkpoints,
        step_delay_ms=delay,
        perturbation_seed=req.perturbation_seed,
    )


def _assemble_trace(
    req: RunRequest,
    trace_id: str,
    events: list[ForwardPassEvent],
    result: dict[str, Any],
) -> JevTrace:
    request_payload: dict[str, Any] = {
        "execution_mode": req.execution_mode,
        "ctx_checkpoints": req.ctx_checkpoints,
        "perturbation_seed": req.perturbation_seed,
    }
    if req.execution_mode == "jevulator":
        request_payload["state"] = req.state
        request_payload["questions"] = (
            {k: v.model_dump(exclude_none=True) for k, v in req.questions.items()}
            if req.questions
            else {}
        )
    else:
        request_payload["prompt"] = req.prompt
        request_payload["max_tokens"] = req.max_tokens

    return JevTrace(
        trace_id=trace_id,
        source_mode="mock",
        execution_mode=req.execution_mode,
        ctx_checkpoints=req.ctx_checkpoints,
        model_meta={"model": "Qwen3.6-35B-A3B", "layers": 36},
        request=request_payload,
        events=events,
        result=result,
    )


def _resolve_trace_pair(req: DiffTracesRequest, traces_path: Path) -> tuple[JevTrace, JevTrace]:
    trace_a = _resolve_one_trace(req.trace_a, req.trace_a_id, "trace_a", traces_path)
    trace_b = _resolve_one_trace(req.trace_b, req.trace_b_id, "trace_b", traces_path)
    return trace_a, trace_b


def _resolve_one_trace(
    inline: JevTrace | None, trace_id: str | None, label: str, traces_path: Path
) -> JevTrace:
    if inline is not None:
        return inline
    if trace_id is None:
        raise HTTPException(status_code=422, detail=f"missing {label} or {label}_id")
    try:
        return load_trace(trace_id, traces_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _register_fixture_routes(app: FastAPI, fixtures_path: Path) -> None:
    @app.get("/api/fixtures")
    def get_fixtures() -> dict[str, Any]:
        if not fixtures_path.is_dir():
            return {"fixtures": []}
        items = []
        for path in sorted(fixtures_path.glob("*.json")):
            item = _load_fixture_item(path)
            if item is not None:
                items.append(item)
        return {"fixtures": items}

    @app.post("/api/fixtures", status_code=201)
    def create_fixture(req: CreateFixtureRequest) -> dict[str, Any]:
        safe_id = _sanitize_fixture_id(req.id, req)
        fixtures_path.mkdir(parents=True, exist_ok=True)
        target = (fixtures_path.resolve() / f"{safe_id}.json").resolve()
        if target.parent != fixtures_path.resolve():
            raise HTTPException(status_code=422, detail="fixture path escapes fixtures_dir")
        payload = FixturePayload(
            name=req.name or safe_id,
            description=req.description,
            state=req.state,
            questions=req.questions,
        )
        target.write_text(
            json.dumps(payload.model_dump(exclude_none=True), indent=2) + "\n",
            encoding="utf-8",
        )
        return {
            "id": safe_id,
            "filename": target.name,
            "fixture": payload.model_dump(exclude_none=True),
        }


def _register_trace_routes(app: FastAPI, traces_path: Path) -> None:
    @app.get("/api/traces")
    def get_traces() -> dict[str, Any]:
        return {"traces": list_traces(traces_path)}

    @app.get("/api/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, Any]:
        try:
            trace = load_trace(trace_id, traces_path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return trace.model_dump()

    @app.post("/api/traces/import", status_code=201)
    def import_trace(trace: JevTrace) -> dict[str, Any]:
        path = save_trace(trace, traces_path)
        return {
            "status": "imported",
            "trace_id": trace.trace_id,
            "path": str(path),
            "event_count": len(trace.events),
        }

    @app.post("/api/traces/diff")
    def diff_trace_pair(req: DiffTracesRequest) -> dict[str, Any]:
        trace_a, trace_b = _resolve_trace_pair(req, traces_path)
        return diff_traces(trace_a, trace_b)


def _register_run_routes(app: FastAPI, traces_path: Path) -> None:
    @app.post("/api/run/preview")
    async def run_preview(req: RunRequest) -> dict[str, Any]:
        return await _execute_preview(req, traces_path)

    @app.websocket("/ws/forward-pass")
    async def ws_forward_pass(websocket: WebSocket) -> None:
        await _handle_ws_session(websocket, traces_path)


async def _execute_preview(req: RunRequest, traces_path: Path) -> dict[str, Any]:
    try:
        trace_id = _build_trace_id(req.trace_id, req.execution_mode)
        stream = _resolve_stream(req, delay_override=0.0)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    events: list[ForwardPassEvent] = []
    result: dict[str, Any] = {}
    async for event in stream:
        events.append(event)
        if event.kind == "run_completed":
            result = dict(event.data)

    trace = _assemble_trace(req, trace_id, events, result)
    if req.save:
        save_trace(trace, traces_path)
    return {"trace_id": trace_id, "trace": trace.model_dump(), "result": result}


async def _handle_ws_session(websocket: WebSocket, traces_path: Path) -> None:
    await websocket.accept()
    try:
        raw = await websocket.receive_json()
        if "mode" in raw and "execution_mode" not in raw:
            raw["execution_mode"] = raw.pop("mode")
        req = RunRequest.model_validate(raw)
        trace_id = _build_trace_id(req.trace_id, req.execution_mode)
        stream = _resolve_stream(req)
    except WebSocketDisconnect:
        return
    except (ValueError, ValidationError, json.JSONDecodeError) as exc:
        err = ForwardPassEvent(seq=0, timestamp_ms=0.0, kind="run_error", data={"error": str(exc)})
        await websocket.send_json(err.model_dump())
        await websocket.close(code=1008)
        return

    await _stream_ws_events(websocket, req, trace_id, stream, traces_path)


async def _stream_ws_events(
    websocket: WebSocket,
    req: RunRequest,
    trace_id: str,
    stream: Any,
    traces_path: Path,
) -> None:
    events: list[ForwardPassEvent] = []
    result: dict[str, Any] = {}
    try:
        async for event in stream:
            events.append(event)
            if event.kind == "run_completed":
                result = dict(event.data)
                trace = _assemble_trace(req, trace_id, events, result)
                if req.save:
                    save_trace(trace, traces_path)
                payload = event.model_dump()
                payload["data"] = {**payload["data"], "trace_id": trace_id}
                await websocket.send_json(payload)
            else:
                await websocket.send_json(event.model_dump())
        await websocket.close()
    except WebSocketDisconnect:
        return


DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def create_app(
    traces_dir: Path | str = Path("traces"),
    fixtures_dir: Path | str = Path("fixtures"),
    static_dir: Path | str | None = DEFAULT_STATIC_DIR,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    app = FastAPI(title="Jevulator Visualizer API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    traces_path = Path(traces_dir)
    fixtures_path = Path(fixtures_dir)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "jevulator",
            "mode": "mock",
            "model": "Qwen3.6-35B-A3B",
        }

    _register_fixture_routes(app, fixtures_path)
    _register_trace_routes(app, traces_path)
    _register_run_routes(app, traces_path)

    if static_dir is not None:
        static_path = Path(static_dir)
        if static_path.is_dir():
            app.mount("/", StaticFiles(directory=static_path, html=True), name="static")

    return app


app = create_app()


def main() -> None:
    """Run the Jevulator 3D visualizer server on http://127.0.0.1:8000."""
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
