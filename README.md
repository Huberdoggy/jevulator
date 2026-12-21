<p align="center">
  <img src="./assets/banner.png" alt="Jevulator Banner" width="1280px" height="320px">
</p>

# Overview

**Jevulator** is a no-API-key local emulation of [TypeSafe's Jev](https://docs.typesafe.ai/introduction) "System One" typed decision contract, backed by `llama-server` + **Qwen3.6-35B-A3B** and paired with an interactive 3D forward-pass telemetry visualizer.

Instead of generating free-form prose for every decision, Jevulator evaluates structured questions against a shared context prefix (`state`) using single-token (`n_predict = 1`), GBNF-constrained logprob readouts. By warming the prefix once and branching each question off the saved slot state, it reproduces Jev's typed decision outputs (`noul`, `choice`, `score`) with calibrated probability distributions and entropy-based confidence.

### Key Features

- **Typed Decision Contract (`src/jevulator/`)**: Supports `noul` (`P(yes)`), `choice` (keyed categorical winner + probability distribution + confidence), and `score` (ordered levels + expected fractional score + confidence).
- **Single-Token Grammar & Logprob Readout**: Constructs GBNF label grammars (`grammar.py`), enforces single-token label verification via `/tokenize`, strips Qwen3.6's auto-opened `<think>` block (`engine.py`), and renormalizes `post_sampling_probs` (`confidence.py`, `parsing.py`).
- **Interactive 3D Forward-Pass Visualizer (`frontend/` + `src/jevulator/server.py`)**: Milestone 1 FastAPI + WebSocket server and React/Three.js WebGL visualizer showing the 36-layer hybrid Gated DeltaNet / full-attention compute core, Checkpoint State Nucleus, Verlet neural filaments, branch satellites, and live stdout parity HUD.
- **`.jevtrace` Replay & Counterfactual A/B Diff (`src/jevulator/telemetry.py`)**: Self-contained JSON trace bundles supporting timeline scrubbing and quantitative A/B comparison (e.g., `--ctx-checkpoints` ON vs OFF).
- **Build-Time SwarmUI PBR Asset Pipeline (`scripts/swarmui_asset_pipeline.py`)**: Pre-bakes tileable PBR texture maps and skybox assets into `frontend/public/assets/textures/` strictly at build time so image diffusion never competes for GPU VRAM with 35B `llama-server` inference.

---

## Setup

### Prerequisites

- **Python**: `3.11+` (tested on `3.11.13`; `.python-version` is `venv-jevulator`).
- **Node.js & npm**: Required only if building or developing `frontend/` (tested with Node `v24.9.0`).
- **Live Inference Backend (for CLI fixture evaluation)**: A running `llama-server` instance serving Qwen3.6-35B-A3B (default `http://127.0.0.1:9931`).
- **SwarmUI (optional, asset-prep only)**: Only needed if regenerating diffusion textures via `scripts/swarmui_asset_pipeline.py`; pre-baked textures are already checked into `frontend/public/assets/textures/`.

### Environment Setup

1. **Create/activate a Python virtual environment and install dependencies:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Build the 3D visualizer frontend (optional unless editing `frontend/` or regenerating `frontend/dist/`):**

   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```

### Runtime Commands

#### 1. Milestone 1 3D Visualizer (Mock Parity Mode)

Start the FastAPI + WebSocket server, which serves the built frontend from `frontend/dist/` on `http://127.0.0.1:8000`:

```bash
python -m src.jevulator.server --host 127.0.0.1 --port 8000
```

For frontend hot-reload during UI development, run the backend on port `8000` and start Vite's dev server in a second terminal (proxies `/api` and `/ws` to `127.0.0.1:8000`):

```bash
cd frontend
npm run dev
```

> [!NOTE]
> Milestone 1's 3D visualizer streams deterministic mock parity telemetry from `src/jevulator/mock_emulator.py` (`/api/health` reports `"mode": "mock"`). Live `llama-server` evaluation currently runs via `scripts/run_fixture.py` below; wiring live `llama-server` stdout/HTTP streaming into the 3D server is planned for Milestone 2.

#### 2. Live `llama-server` Fixture Evaluation (CLI)

With `llama-server` listening (for example on `http://127.0.0.1:9931`), evaluate any fixture directly against the live model:

```bash
python scripts/run_fixture.py fixtures/opengl_benchmark_triage.json --url http://127.0.0.1:9931
```

---

## Architecture

### Decision Contract & Prefix-Split Mechanism

Jevulator follows the prefix-split pattern used in [openjev-sglang](https://github.com/ekzhang/openjev-sglang):

1. Render the chat template once via `POST /apply-template` for `state` (plain string, JSON object, or chat-message array).
2. If the rendered prompt ends with `<think>`, immediately append `\n</think>\n\n` (`THINK_CLOSE` in `src/jevulator/engine.py`) so `n_predict = 1` samples an answer token rather than the start of a reasoning chain.
3. For each question, map options to single-token uppercase letter labels (`A`, `B`, ...), verify single-tokenization via `POST /tokenize`, constrain sampling with a GBNF grammar (`root ::= "A" | "B" | ...`), and fire `POST /completion` with `n_predict: 1`, `post_sampling_probs: true`, and `cache_prompt: true`.
4. Renormalize candidate probabilities and compute normalized entropy confidence `1 - H(p) / log(N)`.

#### Request & Response Contract

```json
// Request / Fixture Shape
{
  "state": "<string | chat-message array | JSON object>",
  "questions": {
    "<key>": { "type": "noul", "instructions": "Does this convey urgency?" },
    "<key>": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": { "billing": "Payments, refunds", "technical": "Bugs, outages" }
    },
    "<key>": {
      "type": "score",
      "instructions": "How frustrated is the customer?",
      "criteria": ["Calm", "Frustrated", "Very angry"]
    }
  }
}
```

```json
// Response Shape (from src/jevulator/engine.py)
{
  "model": "jevulator",
  "answers": {
    "<key>": { "type": "noul", "noul": 0.87 },
    "<key>": {
      "type": "choice",
      "choice": "billing",
      "confidence": 0.94,
      "probabilities": { "billing": 0.95, "technical": 0.05 }
    },
    "<key>": {
      "type": "score",
      "score": 1.2,
      "confidence": 0.61,
      "legend": { "0": "Calm", "1": "Frustrated", "2": "Very angry" },
      "probabilities": { "0": 0.05, "1": 0.7, "2": 0.25 }
    }
  },
  "usage": { "input_tokens": 0, "output_tokens": 0, "branch_calls": 0 }
}
```

### Inference Backend (`llama-server`)

Recommended `llama-server` flags and their behavior with Qwen3.6-35B-A3B:

```text
-np "${NP:-1}"              # sequential branch calls into ONE slot
--ctx-checkpoints 32        # load-bearing flag for prefix reuse across branches
--cache-reuse 256           # limited utility on hybrid SSM / DeltaNet layers
-fa on -ctk q8_0 -ctv q8_0  # flash attention + quantized KV cache
--spec-type draft-mtp       # pure overhead for n_predict=1 branch calls
```

- **Why `--ctx-checkpoints` matters**: Qwen3.6-35B-A3B is a hybrid stack — full attention every 4th layer and Gated DeltaNet (recurrent-state attention) everywhere else. `--cache-reuse` splices KV entries for standard attention, whereas DeltaNet layers maintain fused recurrent state that must be rolled back to an exact saved positional checkpoint (`--ctx-checkpoints`). If checkpoint reuse does not trigger, labels and probabilities remain valid, but each branch pays full prefix recompute latency. Confirm reuse via prompt-eval timings across successive branch calls.
- **Speculative decoding**: Every Jevulator branch call uses `n_predict = 1`, so `--spec-type draft-mtp` has nothing to speculate ahead of and adds small per-call overhead if enabled.

### Milestone 1 3D Telemetry Visualizer

The visualizer (`frontend/src/`) pairs a React HUD with a Three.js scene (`NeuralSpindleScene.ts`, `AnatomyBuilder.ts`, `VerletPhysics.ts`, `wetMembrane.ts`) driven by `src/jevulator/server.py`:

- **3D Neural Anatomy**:
  - **Prefill Intake Spine**: Spiraling token intake and streaming packet swarm.
  - **36-Layer Hybrid Compute Core**: Every 4th layer rendered as a full-attention lattice ring, interleaved with Gated DeltaNet cortical rings.
  - **Checkpoint State Nucleus**: Central icosahedral core with custom Fresnel aura and rollback shockwave ring reacting to `save`, `rollback`, and `miss` events.
  - **Branch Satellites & Autoregressive Decode Mode**: Compare Jevulator parallel branch probes (`noul`, `choice`, `score` probability orbs) against token-by-token `decode` mode.
- **Backend Endpoints (`src/jevulator/server.py`)**:
  - `GET /api/health` — Service health and active mode (`"mock"` in Milestone 1).
  - `GET /api/fixtures`, `POST /api/fixtures` — List and save validated fixture JSON files in `fixtures/`.
  - `GET /api/traces`, `GET /api/traces/{trace_id}`, `POST /api/traces/import`, `POST /api/traces/diff` — List, inspect, import, and A/B diff `.jevtrace` files in `traces/`.
  - `POST /api/run/preview` — Synchronous mock forward-pass execution returning a complete trace and result.
  - `WS /ws/forward-pass` — Real-time event stream for `jevulator` and `decode` modes.

---

## Trace Replay & Counterfactual A/B Diff (`.jevtrace`)

Runs executed through the visualizer server are persisted as self-contained JSON bundles under `traces/` (`<trace_id>.jevtrace`), including `traces/demo_chk_on.jevtrace` and `traces/demo_chk_off.jevtrace`.

- **Streamed Event Kinds (`src/jevulator/telemetry.py`)**: `run_started`, `stdout_line`, `prefill_chunk`, `checkpoint_event`, `branch_probe`, `decode_token`, `run_completed`, `run_error`.
- **Timeline Scrubbing**: Select any `.jevtrace` bundle in the bottom scrubber bar to step event-by-event or play back the full forward pass in 3D and in the stdout parity HUD.
- **Counterfactual A/B Diff**: `POST /api/traces/diff` (via `diff_traces()`) computes per-question probability deltas, confidence deltas, score deltas, winner changes, and timing deltas (`prefill_ms_delta`, `total_ms_delta`, `reused_tokens_delta`) between Trace A and Trace B, rendering delta halos directly on branch candidate orbs.

---

## SwarmUI Pre-Baked Asset Pipeline

Textures in `frontend/public/assets/textures/` are pre-baked at build time using `scripts/swarmui_asset_pipeline.py` and `scripts/asset_backlog.json`:

- **Why Build-Time Only**: SwarmUI (`z_image_turbo-Q6_K.gguf`) is never invoked during inference so 35B `llama-server` evaluation never shares GPU VRAM with image diffusion.
- **Generated Components**: `attention_lattice`, `cortical_membrane`, `checkpoint_nucleus` (each baked into tileable `albedo`, `height`, `normal`, `roughness`, and `emissive` PNGs), plus `neural_void_skybox.png` (equirectangular environment map).
- **Useful Flags**:

  ```bash
  # Validate backlog and emit assets/staging/dry_run_manifest.json without rendering
  python scripts/swarmui_asset_pipeline.py --dry-run

  # Re-bake PBR maps from existing assets/staging/*.png without SwarmUI
  python scripts/swarmui_asset_pipeline.py --bake-only

  # Generate deterministic offline procedural fallback textures
  python scripts/swarmui_asset_pipeline.py --fallback-only

  # Generate via a running SwarmUI instance (or pass --launch-headless)
  python scripts/swarmui_asset_pipeline.py --url http://localhost:7801
  ```

---

## Fixtures

Fixtures are JSON files in `fixtures/` matching the request contract (`state` + `questions`, plus optional `name` and `description`):

- **Included Example**: `fixtures/opengl_benchmark_triage.json` evaluates a 720p/1080p/4K GPU raytracing benchmark delta across `noul` (`regression`), `choice` (`likely_cause`), and `score` (`severity`) questions.
- **Authoring New Fixtures**: Copy the request shape above (note `fixtures/TEMPLATE.json` is currently an empty placeholder file) or create and save custom fixtures directly from the **Dynamic Fixture & Prompt Studio** drawer (`POST /api/fixtures`).
- **Tips**: Prefer a small, fixed answer space with checkable ground truth; `state` may be a plain string, a JSON object, or a list of chat messages.

---

## Testing

### Offline Backend & API Test Suite

Run all offline tests (no live `llama-server` required):

```bash
pytest
```

Test modules under `tests/`:

- `test_grammar.py` — Option label generation, GBNF grammar construction, and single-token verification.
- `test_confidence.py` — Label probability renormalization and normalized entropy confidence.
- `test_parsing.py` — `top_probs` / `top_logprobs` extraction across `llama-server` response variants.
- `test_engine_offline.py` — Full `evaluate()` orchestration with mocked `LlamaServerClient`.
- `test_mock_emulator.py` — Deterministic parity for `stream_jevulator_mock` and `stream_decode_mock`.
- `test_telemetry.py` — `.jevtrace` validation, path-traversal protection, persistence, and `diff_traces()`.
- `test_server_api.py` — FastAPI REST endpoints and `/ws/forward-pass` WebSocket streaming.

### Frontend Typecheck & Production Build

```bash
cd frontend
npm run typecheck
npm run build
```

### Live `llama-server` Verification Checklist

1. Confirm prompt rendering and whether the deployed chat template ends in `<think>`:

   ```bash
   curl -s http://127.0.0.1:9931/apply-template \
     -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello"}]}' | jq
   ```

2. Confirm raw `n_predict = 1` / `grammar` / `post_sampling_probs` response shape matches `extract_top_probs()` in `src/jevulator/parsing.py`.
3. Run a fixture end-to-end via `scripts/run_fixture.py`:

   ```bash
   python scripts/run_fixture.py fixtures/opengl_benchmark_triage.json --url http://127.0.0.1:9931
   ```

4. For determinism checks against a live GPU server, rerun a fixture `N = 20` times and assert argmax label stability and bounded probability drift (accounting for ordinary GPU floating-point batching variance).

---

## Honest Scope & Caveats

- **Interface parity, not architectural parity**: Real Jev is reportedly non-autoregressive; Jevulator is a prefill-and-readout emulation on top of an autoregressive hybrid transformer.
- **Milestone 1 vs. Milestone 2**: The 3D visualizer server (`src/jevulator/server.py`) currently runs in deterministic `"mock"` parity mode (`mock_emulator.py`). Live `llama-server` evaluation is currently CLI-only (`scripts/run_fixture.py`); live stdout/HTTP streaming into the 3D visualizer is planned for Milestone 2.
- **Mandatory single-token label verification**: Tokenizers can split letters/digits depending on context; `verify_single_token` must run before branch calls whenever labels vary.
- **Speculative decoding overhead**: Disable `--spec-type` / `--spec-draft-n-max` on a dedicated Jevulator `llama-server`, as `n_predict = 1` cannot benefit from draft tokens.
- **Context-rot risk on large `state` payloads**: Instructional adherence on local models degrades well before the nominal context limit; validate with size-matched regression fixtures before scaling `state`.
