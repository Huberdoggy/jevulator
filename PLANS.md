# Active Phase Plan — Milestone 1: 3D Graphics Engine, Physics, SwarmUI Assets & UI

**Branch:** `feature/3d-visualizer-m1`
**Goal:** Establish the full 3D forward-pass & decision-readout visualizer, SwarmUI pre-baked PBR assets, Verlet/GLSL organic physics, dynamic fixture studio, stdout parity console, and `.jevtrace` time-scrubber + A/B diff lens on top of a deterministic mock emulator (zero runtime dependency on SwarmUI or `llama-server`).

## Active Checklist
- [x] Checkout `feature/3d-visualizer-m1` and initialize `./PLANS.md` + `./execplans/jevulator-execplan.md`
- [ ] Update `requirements.txt` and `.gitignore`; install backend & asset-prep Python packages
- [ ] Implement `src/jevulator/telemetry.py` (`ForwardPassEvent` schema, `.jevtrace` I/O, `diff_traces`) + `tests/test_telemetry.py`
- [ ] Implement `src/jevulator/mock_emulator.py` (deterministic synthetic prefill/checkpoint/branch/decode + stdout parity stream) + `tests/test_mock_emulator.py`
- [ ] Implement `src/jevulator/server.py` (FastAPI + REST + `WS /ws/forward-pass`) + `tests/test_server_api.py`
- [ ] Build `scripts/swarmui_asset_pipeline.py` (headless SwarmUI staging + manifest + PBR Sobel normal/roughness/height/emissive baking + procedural fallback) and generate pre-baked textures into `frontend/public/assets/textures/`
- [ ] Scaffold and implement `frontend/` (Vite + React + TS + Three.js Neural Spindle & Organelle Chamber, Verlet physics, GLSL wet-membrane/pulse shaders, panoramic/macro camera, FixtureStudio, TelemetryHud, TraceScrubberBar + A/B diff lens)
- [ ] Verify Milestone 1 end-to-end (`pytest`, `black`, `flake8`, `tsc`, `npm run build`, headless Chromium visual/interaction verification)
- [ ] Append validated Milestone 1 notes to `./execplans/jevulator-execplan.md` and clear `./PLANS.md` for Milestone 2
