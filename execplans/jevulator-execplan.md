# Jevulator Execution Plan & Reproducible Engineering Ledger

> **Purpose:** Self-contained, end-to-end engineering ledger enabling any competent human or agent to reconstruct, build, verify, and extend the Jevulator 3D Forward-Pass & Decision Visualizer from scratch without prior project history.

## 0. Project Baseline & Architectural Commitments

- **Origin:** `jevulator` began as a Python 3.11 CLI emulation of TypeSafe's Jev decision contract (`noul`, `choice`, `score`) built over `llama-server` + Qwen3.6-35B-A3B (`src/jevulator/engine.py`, `client.py`, `grammar.py`, `confidence.py`, `parsing.py`), using shared prefix prefill + empty `<think>` closure (`THINK_CLOSE = "\n</think>\n\n"`) + grammar-constrained `n_predict=1` per-question logprobs.
- **Target Architecture (Decoupled into 2 Milestones):**
  - **Backend:** Python 3.11 (`pyenv` env `venv-jevulator`) FastAPI + WebSocket server wrapping `src/jevulator/`. Formatting/linting conventions in `.vscode/settings.json`: `black --line-length 100 --skip-string-normalization`, `flake8 --max-line-length=100 --extend-ignore=E203,W503 --max-complexity=10`.
  - **Frontend:** Vite + React + TypeScript + Three.js (`WebGL2`, `EffectComposer` + `UnrealBloomPass`) + custom GLSL wet-membrane/pulse shaders + Verlet/spring-damper graph physics.
  - **Pre-Baked Asset Pipeline:** SwarmUI (`http://localhost:7801`, `z_image_turbo-Q6_K.gguf`) runs **strictly at build/prep time** (headless `launch_mode=none`, never concurrently with 35B `llama-server` to avoid GPU OOM). Staged renders land in `assets/staging/` with `render_manifest.json`, then bake into tileable PBR maps (`albedo`, `normal`, `roughness`, `height`, `emissive`) and an equirectangular skybox in `frontend/public/assets/textures/`.
  - **Core Enriching Feature:** Portable `.jevtrace` trace bundles with frame-by-frame time-scrubbing and Counterfactual A/B Perturbation Diff Lens (`ΔP`, `Δconfidence`, `Δscore`, `--ctx-checkpoints` reuse latency delta).

---

*Validated milestone logs are appended below upon completion of each phase.*

---

## 1. Milestone 1 — 3D Graphics Engine, Physics, Pre-Baked SwarmUI Assets & UI (Validated)

**Branch:** `feature/3d-visualizer-m1` -> merged into `master`
**Status:** Complete & Verified (Mock Parity Mode; zero runtime dependency on SwarmUI or `llama-server`)

### 1.1 Reproduction Setup (Clean Machine)
1. **Python (`3.11.13`, pyenv `venv-jevulator`):**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Frontend (`Node v24.9.0`):**
   ```bash
   npm --prefix frontend install
   npm --prefix frontend run build
   ```
3. **Run the Integrated App:**
   ```bash
   python -m src.jevulator.server --host 127.0.0.1 --port 8000
   # Open http://127.0.0.1:8000 or http://localhost:8000 in a WebGL2 browser
   ```
   *(For external LAN/host access, launch with `--host 0.0.0.0`; all frontend REST/WS URLs derive from `window.location` and FastAPI CORS allows `*`.)*

### 1.2 Implemented Backend Components (`src/jevulator/`)
- **`src/jevulator/telemetry.py`**:
  - Pydantic v2 schemas: `QuestionSpec` (enforces `noul` no-criteria, `choice` non-empty dict, `score` list of >=2 strings), `FixturePayload`, `ForwardPassEvent` (`run_started`, `stdout_line`, `prefill_chunk`, `checkpoint_event`, `branch_probe`, `decode_token`, `run_completed`, `run_error`), and `JevTrace`.
  - Safe `.jevtrace` persistence (`sanitize_trace_id`, `save_trace`, `load_trace`, `list_traces`) rejecting path traversal and skipping corrupt/empty files.
  - `diff_traces(trace_a, trace_b)` computing `B - A` timing/reuse deltas (`prefill_ms_delta`, `total_ms_delta`, `reused_tokens_delta`) and per-question deltas (`prob_deltas`, `confidence_delta`, `score_delta`, `winner_changed`).
- **`src/jevulator/mock_emulator.py`**:
  - Deterministic SHA-256 seeded async generators `stream_jevulator_mock(...)` and `stream_decode_mock(...)`.
  - Reuses `engine.py` (`_build_options`, `_render_suffix`, `THINK_CLOSE`), `grammar.py` (`build_label_grammar`), and `confidence.py` (`renormalize`, `confidence`).
  - Models the 36-layer hybrid Qwen3.6-35B-A3B topology (`full_attention` every 4th layer `3,7,...,35`, `gated_deltanet` elsewhere) and `--ctx-checkpoints` `save`/`rollback` vs `miss` full-prefix recompute timing penalties, emitting llama.cpp-shaped `stdout_line` telemetry.
- **`src/jevulator/server.py`**:
  - FastAPI + WebSocket app (`create_app`, default `static_dir=frontend/dist`, CLI `python -m src.jevulator.server`).
  - REST routes: `GET /api/health`, `GET /api/fixtures`, `POST /api/fixtures`, `GET /api/traces`, `GET /api/traces/{trace_id}`, `POST /api/traces/import`, `POST /api/traces/diff`, `POST /api/run/preview`.
  - WebSocket route: `WS /ws/forward-pass` streaming `ForwardPassEvent` frames and persisting `.jevtrace` bundles on `run_completed`.

### 1.3 Build-Time SwarmUI Asset Pipeline (`scripts/swarmui_asset_pipeline.py`)
- **Design Rule:** SwarmUI (`http://localhost:7801`, `/home/huberdoggy/projects/SwarmUI/launch-linux.sh --launch_mode none`) runs **strictly at build/prep time** when `llama-server` is not resident in GPU VRAM.
- **Model & Parameters Used:** `z_image_turbo-Q6_K.gguf`, `vae: "Flux/UltraFlux-vae"`, `cliplmodel` & `clipgmodel: "Qwen3-4B-UD-Q6_K_XL.gguf"`, `cfgscale: 1.0`, `steps: 10`, `sampler: "euler_ancestral_cfg_pp"`, `scheduler: "beta"`, `sigmashift: 3.0`, `images: 1`.
- **Staged & Baked Assets (`scripts/asset_backlog.json` -> `assets/staging/render_manifest.json` -> `frontend/public/assets/textures/`):**
  - `attention_lattice` (768×768), `cortical_membrane` (768×768), `checkpoint_nucleus` (768×768) -> each periodically tiled and baked via finite-difference normal derivation into `_albedo`, `_height`, `_normal`, `_roughness`, and `_emissive` PNGs.
  - `neural_void_skybox` (1024×512 equirectangular) -> horizontally tiled into `neural_void_skybox.png`.
  - Offline modes preserved: `--dry-run`, `--bake-only`, `--fallback-only` (procedural NumPy/Pillow generator).

### 1.4 Frontend 3D Engine & UI (`frontend/src/`)
- **`engine/NeuralSpindleScene.ts` & `engine/AnatomyBuilder.ts`**: Three.js `WebGLRenderer` + `EffectComposer`/`UnrealBloomPass` + `OrbitControls` (`minDistance: 0.45`, `maxDistance: 42.0`) rendering the Prefill Intake Spine (160 instanced token packets), 36-layer Hybrid Compute Core, Checkpoint State Nucleus + shockwave ring, radial Jevulator Branch Satellites + Candidate Orbs (with emerald/rose A/B diff halos), and Streaming Decode Axon Tail. Core meshes initialize synchronously so `animate()` never races texture loads; SwarmUI PBR textures bind asynchronously via `applyTextureSet()`.
- **`engine/VerletPhysics.ts` & `engine/shaders/wetMembrane.ts`**: 3D Verlet spring-damper filament solver reacting to prefill impulses, checkpoint rollback snaps, and entropy jitter, paired with `onBeforeCompile` wet clearcoat Fresnel ripple shaders and additive action-potential pulse tube shaders.
- **UI Panels**: `FixtureStudio.tsx` (dynamic `state` + `noul`/`choice`/`score` editor, mode switch, `--ctx-checkpoints` toggle, fixture save), `TelemetryHud.tsx` (stdout parity console, throughput/checkpoint gauges, calibrated decision cards, decode stream), `TraceScrubberBar.tsx` (`.jevtrace` replay slider + A/B diff lens).

### 1.5 Verified Checks & Hygiene Audit
- **Backend & Lint:** `pytest -q` -> **24 passed** (`test_grammar.py`, `test_confidence.py`, `test_parsing.py`, `test_engine_offline.py`, `test_telemetry.py`, `test_mock_emulator.py`, `test_server_api.py`); `black --check --line-length 100 --skip-string-normalization src tests scripts` passed (19 files); `flake8` passed with 0 issues across all new/modified Python files.
- **Frontend Build & Interactive WebGL Verification:** `tsc --noEmit` & `vite build` passed (0 errors). Verified live in `/usr/bin/google-chrome` via CDP against `python -m src.jevulator.server` on both `http://127.0.0.1:8766` and `http://localhost:8766` (0 console/page errors, all 16 texture requests `200 OK`, Jevulator ON/OFF runs, `.jevtrace` scrub & A/B diff halos, camera presets, dynamic question add, Streaming Decode mode). *(Headless Chrome requires `--use-gl=angle --use-angle=swiftshader --enable-webgl --enable-unsafe-swiftshader --ignore-gpu-blocklist`; interactive desktop Chrome uses standard GPU WebGL2 with no flags.)*
- **Git & Deduplication Hygiene:** Untracked and gitignored `assets/staging/_raw/` (byte-for-byte raw copies of `assets/staging/*.png`) and `*.tsbuildinfo`; removed duplicate `neural_void_skybox_albedo.png` and updated `bake_pbr_maps()` to skip `_albedo.png` when `is_skybox=True`; reconciled `README.md` to match `readme_structure.md`.
- **Minor Deferred Refactoring Candidates (for Milestone 2):** Extract shared answer-formatting helper between `engine.py` and `mock_emulator.py`, share ID-sanitization utility between `telemetry.py` and `server.py`, and extract the prefill spiral coordinate curve in `AnatomyBuilder.ts`.
