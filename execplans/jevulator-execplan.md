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
