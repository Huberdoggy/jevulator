#!/usr/bin/env python3
"""Build-time SwarmUI asset staging and PBR map baking pipeline for Jevulator.

Adapted from ~/.agents/kb/swarmui/scripts/orchestrator_template.py.
SwarmUI is invoked strictly at build/asset-prep time (never at runtime) so
35B llama-server inference never shares GPU VRAM with image diffusion.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np
import requests
from PIL import Image, ImageFilter
from websocket import WebSocketTimeoutException, create_connection

DEFAULT_SWARM_URL = "http://localhost:7801"
DEFAULT_SWARM_DIR = Path("/home/huberdoggy/projects/SwarmUI")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKLOG = PROJECT_ROOT / "scripts" / "asset_backlog.json"
DEFAULT_STAGING = PROJECT_ROOT / "assets" / "staging"
DEFAULT_OUTPUT = PROJECT_ROOT / "frontend" / "public" / "assets" / "textures"


@dataclass(frozen=True)
class AssetTask:
    task_id: str
    component: str
    destination_filename: str
    width: int
    height: int
    prompt: str
    seed: int | None = None
    is_skybox: bool = False


class AssetProvider(Protocol):
    def generate(self, task: AssetTask, work_dir: Path) -> tuple[Path, str]:
        """Generate one candidate asset and return (local_path, source_label)."""


def parse_backlog(path: Path) -> list[AssetTask]:
    """Deterministically parse asset_backlog.json into ordered AssetTask entries."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Backlog {path} must be a non-empty JSON array")
    tasks: list[AssetTask] = []
    for item in raw:
        tasks.append(
            AssetTask(
                task_id=str(item["task_id"]),
                component=str(item["component"]),
                destination_filename=str(item["destination_filename"]),
                width=int(item["width"]),
                height=int(item["height"]),
                prompt=str(item["prompt"]),
                seed=int(item["seed"]) if item.get("seed") is not None else None,
                is_skybox=bool(item.get("is_skybox", False)),
            )
        )
    return tasks


def _to_ws_url(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.startswith("https://"):
        return "wss://" + clean[len("https://") :]
    if clean.startswith("http://"):
        return "ws://" + clean[len("http://") :]
    return clean


class SwarmUIProvider:
    """SwarmUI HTTP+WebSocket text-to-image provider (images=1, Z-Image Turbo)."""

    def __init__(self, base_url: str = DEFAULT_SWARM_URL, timeout: float = 240.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session_id: str | None = None

    def _get_session(self) -> str:
        resp = requests.post(f"{self.base_url}/API/GetNewSession", json={}, timeout=15)
        resp.raise_for_status()
        sid = resp.json().get("session_id")
        if not sid:
            raise RuntimeError(f"SwarmUI GetNewSession missing session_id: {resp.text}")
        self._session_id = sid
        return sid

    def _build_payload(self, task: AssetTask, session_id: str) -> dict:
        return {
            "session_id": session_id,
            "images": 1,
            "prompt": task.prompt,
            "model": "z_image_turbo-Q6_K.gguf",
            "vae": "Flux/UltraFlux-vae",
            "cliplmodel": "Qwen3-4B-UD-Q6_K_XL.gguf",
            "clipgmodel": "Qwen3-4B-UD-Q6_K_XL.gguf",
            "width": task.width,
            "height": task.height,
            "cfgscale": 1.0,
            "steps": 10,
            "sampler": "euler_ancestral_cfg_pp",
            "scheduler": "beta",
            "sigmashift": 3.0,
            "seed": task.seed if task.seed is not None else -1,
            "extra_metadata": {"project": "jevulator", "task_id": task.task_id},
        }

    def _download_image(self, image_ref: str, dest: Path) -> Path:
        if image_ref.startswith("data:image/"):
            _, b64 = image_ref.split(",", 1)
            dest.write_bytes(base64.b64decode(b64))
            return dest
        url = f"{self.base_url}/{image_ref.lstrip('/')}"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        im = Image.open(io.BytesIO(resp.content))
        im.verify()
        dest.write_bytes(resp.content)
        return dest

    def _run_ws_once(self, task: AssetTask, dest: Path) -> Path:
        sid = self._session_id or self._get_session()
        ws_url = f"{_to_ws_url(self.base_url)}/API/GenerateText2ImageWS"
        ws = create_connection(ws_url, timeout=self.timeout)
        try:
            ws.send(json.dumps(self._build_payload(task, sid)))
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                raw = ws.recv()
                if not raw:
                    continue
                msg = json.loads(raw)
                if msg.get("error_id") == "invalid_session_id":
                    raise PermissionError("invalid_session_id")
                if "error" in msg:
                    raise RuntimeError(f"SwarmUI error: {msg['error']}")
                img_ev = msg.get("image")
                if img_ev is not None:
                    ref = img_ev["image"] if isinstance(img_ev, dict) else str(img_ev)
                    return self._download_image(ref, dest)
            raise TimeoutError(f"SwarmUI generation timed out for {task.task_id}")
        except WebSocketTimeoutException as exc:
            raise TimeoutError(f"SwarmUI websocket timeout for {task.task_id}") from exc
        finally:
            ws.close()

    def generate(self, task: AssetTask, work_dir: Path) -> tuple[Path, str]:
        work_dir.mkdir(parents=True, exist_ok=True)
        dest = work_dir / f"raw_{task.destination_filename}"
        try:
            return self._run_ws_once(task, dest), "swarmui:z_image_turbo-Q6_K.gguf"
        except PermissionError:
            self._get_session()
            return self._run_ws_once(task, dest), "swarmui:z_image_turbo-Q6_K.gguf"


class ProceduralFallbackProvider:
    """Deterministic offline organic wet-neural texture synthesizer."""

    def generate(self, task: AssetTask, work_dir: Path) -> tuple[Path, str]:
        work_dir.mkdir(parents=True, exist_ok=True)
        dest = work_dir / f"raw_{task.destination_filename}"
        rng = np.random.default_rng(task.seed or 42)
        w, h = task.width, task.height
        y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (x_grid / w) * 2.0 * np.pi
        ny = (y_grid / h) * 2.0 * np.pi

        field = np.zeros((h, w), dtype=np.float32)
        for freq, amp in [(2, 0.45), (4, 0.3), (8, 0.17), (16, 0.08)]:
            px, py = rng.uniform(0, 2 * np.pi, size=2)
            wave = np.sin(freq * nx + px) * np.cos(freq * ny + py)
            ridge = 1.0 - np.abs(wave)
            field += amp * (ridge**2)
        field = (field - field.min()) / max(1e-6, field.max() - field.min())

        rgb = _palette_for_component(task.component, field, y_grid / h)
        Image.fromarray(rgb, mode="RGB").save(dest)
        return dest, "procedural-fallback"


def _palette_for_component(component: str, field: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
    if component == "neural_void_skybox":
        horizon = np.exp(-((v_norm - 0.5) ** 2) / 0.04)
        base = np.stack(
            [
                6 + 18 * horizon * field,
                10 + 38 * horizon * (field**1.4),
                20 + 54 * horizon * (field**1.2),
            ],
            axis=-1,
        )
        return np.clip(base, 0, 255).astype(np.uint8)
    if component == "attention_lattice":
        vein = np.clip((field - 0.62) / 0.38, 0.0, 1.0) ** 1.6
        r = 12 + 28 * field + 185 * vein * 0.65
        g = 16 + 34 * field + 165 * vein * 0.85
        b = 26 + 44 * field + 145 * vein
        return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
    if component == "checkpoint_nucleus":
        vein = np.clip((field - 0.55) / 0.45, 0.0, 1.0) ** 1.4
        r = 10 + 30 * field + 205 * vein * 0.45
        g = 20 + 48 * field + 210 * vein * 0.9
        b = 24 + 42 * field + 190 * vein
        return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
    # cortical_membrane default
    vein = np.clip((field - 0.58) / 0.42, 0.0, 1.0) ** 1.7
    r = 9 + 18 * field + 45 * vein
    g = 14 + 28 * field + 185 * vein
    b = 28 + 46 * field + 225 * vein
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def make_tileable(arr: np.ndarray, *, horizontal_only: bool = False) -> np.ndarray:
    """Cross-fade shifted wrap edges so textures tile without visible UV seams."""
    h, w, _ = arr.shape
    out = arr.astype(np.float32)
    wx = np.cos(np.linspace(-np.pi, np.pi, w, dtype=np.float32)) * 0.5 + 0.5
    wx = wx[None, :, None]
    rolled_x = np.roll(out, w // 2, axis=1)
    blended = out * wx + rolled_x * (1.0 - wx)
    if horizontal_only:
        return np.clip(blended, 0, 255).astype(np.uint8)
    wy = np.cos(np.linspace(-np.pi, np.pi, h, dtype=np.float32)) * 0.5 + 0.5
    wy = wy[:, None, None]
    rolled_y = np.roll(blended, h // 2, axis=0)
    blended = blended * wy + rolled_y * (1.0 - wy)
    return np.clip(blended, 0, 255).astype(np.uint8)


def bake_pbr_maps(source_path: Path, output_dir: Path, component: str, *, is_skybox: bool) -> dict:
    """Derive tileable PBR maps (albedo, height, normal, roughness, emissive) from one render."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = Image.open(source_path).convert("RGB")
    arr = np.asarray(raw)
    tile = make_tileable(arr, horizontal_only=is_skybox)

    if is_skybox:
        sky_path = output_dir / f"{component}.png"
        Image.fromarray(tile, mode="RGB").save(sky_path)
        return {"skybox": str(sky_path.name)}

    albedo_path = output_dir / f"{component}_albedo.png"
    Image.fromarray(tile, mode="RGB").save(albedo_path)

    lum = np.dot(tile.astype(np.float32), np.array([0.299, 0.587, 0.114], dtype=np.float32))
    lum_norm = (lum - lum.min()) / max(1e-6, lum.max() - lum.min())
    height_img = Image.fromarray((lum_norm * 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=1.0)
    )
    h_arr = np.asarray(height_img, dtype=np.float32) / 255.0

    dx = np.roll(h_arr, -1, axis=1) - np.roll(h_arr, 1, axis=1)
    dy = np.roll(h_arr, -1, axis=0) - np.roll(h_arr, 1, axis=0)
    strength = 4.5
    nx, ny, nz = -dx * strength, -dy * strength, np.ones_like(h_arr)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    n_rgb = np.stack(
        [(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5], -1
    )

    rough = np.clip(0.38 - 0.30 * h_arr, 0.06, 0.45)
    emissive_mask = np.clip((lum_norm - 0.48) / 0.52, 0.0, 1.0) ** 1.6
    emissive = np.clip(tile.astype(np.float32) * emissive_mask[..., None] * 1.4, 0, 255)

    height_img.save(output_dir / f"{component}_height.png")
    Image.fromarray((n_rgb * 255).astype(np.uint8), mode="RGB").save(
        output_dir / f"{component}_normal.png"
    )
    Image.fromarray((rough * 255).astype(np.uint8), mode="L").save(
        output_dir / f"{component}_roughness.png"
    )
    Image.fromarray(emissive.astype(np.uint8), mode="RGB").save(
        output_dir / f"{component}_emissive.png"
    )
    return {
        "albedo": f"{component}_albedo.png",
        "height": f"{component}_height.png",
        "normal": f"{component}_normal.png",
        "roughness": f"{component}_roughness.png",
        "emissive": f"{component}_emissive.png",
    }


def stage_asset(source: Path, task: AssetTask, staging_dir: Path) -> Path:
    staging_dir.mkdir(parents=True, exist_ok=True)
    destination = staging_dir / task.destination_filename
    shutil.copy2(source, destination)
    return destination


def write_manifest(entries: list[dict[str, object]], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def _wait_for_swarm(base_url: str, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = requests.post(f"{base_url.rstrip('/')}/API/GetNewSession", json={}, timeout=3)
            if resp.status_code == 200 and resp.json().get("session_id"):
                return
        except requests.RequestException:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"SwarmUI did not become ready at {base_url} within {timeout_s}s")


def _launch_headless_swarm(swarm_dir: Path, base_url: str) -> subprocess.Popen:
    script = swarm_dir / "launch-linux.sh"
    if not script.exists():
        raise FileNotFoundError(f"SwarmUI launcher not found: {script}")
    proc = subprocess.Popen(
        ["bash", str(script), "--launch_mode", "none"],
        cwd=str(swarm_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    _wait_for_swarm(base_url)
    return proc


def _stop_headless_swarm(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_pipeline(
    backlog_path: Path,
    staging_dir: Path,
    output_dir: Path,
    *,
    dry_run: bool = False,
    fallback_only: bool = False,
    bake_only: bool = False,
    swarm_url: str = DEFAULT_SWARM_URL,
    launch_headless: bool = False,
    swarm_dir: Path = DEFAULT_SWARM_DIR,
) -> list[dict[str, object]]:
    """Run dry-run, fallback, live SwarmUI staging, and/or PBR map baking."""
    tasks = parse_backlog(backlog_path)
    if dry_run:
        entries = [{**asdict(t), "staged_path": None} for t in tasks]
        write_manifest(entries, staging_dir / "dry_run_manifest.json")
        return entries

    proc: subprocess.Popen | None = None
    manifest: list[dict[str, object]] = []
    try:
        if launch_headless and not fallback_only and not bake_only:
            proc = _launch_headless_swarm(swarm_dir, swarm_url)
        provider: AssetProvider = (
            ProceduralFallbackProvider() if fallback_only else SwarmUIProvider(swarm_url)
        )
        work_dir = staging_dir / "_raw"
        for task in tasks:
            staged = staging_dir / task.destination_filename
            source_label = "existing-staged"
            if not bake_only:
                candidate, source_label = provider.generate(task, work_dir)
                staged = stage_asset(candidate, task, staging_dir)
            maps = bake_pbr_maps(staged, output_dir, task.component, is_skybox=task.is_skybox)
            manifest.append(
                {
                    "source": source_label,
                    "task_id": task.task_id,
                    "component": task.component,
                    "filename": task.destination_filename,
                    "width": task.width,
                    "height": task.height,
                    "seed": task.seed,
                    "prompt": task.prompt,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "baked_maps": maps,
                }
            )
        write_manifest(manifest, staging_dir / "render_manifest.json")
        return manifest
    finally:
        _stop_headless_swarm(proc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backlog", type=Path, default=DEFAULT_BACKLOG)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--url", default=DEFAULT_SWARM_URL)
    parser.add_argument("--swarm-dir", type=Path, default=DEFAULT_SWARM_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fallback-only", action="store_true")
    parser.add_argument("--bake-only", action="store_true")
    parser.add_argument("--launch-headless", action="store_true")
    args = parser.parse_args()

    entries = run_pipeline(
        args.backlog,
        args.staging_dir,
        args.output_dir,
        dry_run=args.dry_run,
        fallback_only=args.fallback_only,
        bake_only=args.bake_only,
        swarm_url=args.url,
        launch_headless=args.launch_headless,
        swarm_dir=args.swarm_dir,
    )
    print(json.dumps(entries, indent=2))


if __name__ == "__main__":
    main()
