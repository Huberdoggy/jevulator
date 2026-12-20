import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { AnatomyBuilder } from './AnatomyBuilder';
import { VerletGraph } from './VerletPhysics';
import type { CameraPreset, ForwardPassEvent, TraceDiff } from '../types/telemetry';

export interface HoverInfo {
  label: string;
  kind: string;
  x: number;
  y: number;
}

const CAMERA_PRESETS: Record<CameraPreset, { pos: [number, number, number]; target: [number, number, number] }> = {
  panorama: { pos: [0, 3.8, 18.5], target: [0, 1.5, 0] },
  prefill: { pos: [5.5, -5.2, 7.5], target: [0, -6.2, 0] },
  nucleus: { pos: [3.2, 1.8, 5.2], target: [0, 0.7, 0] },
  branches: { pos: [0, 10.2, 11.0], target: [0, 6.5, 0] },
  decode: { pos: [6.5, 9.0, 8.5], target: [0, 7.2, 0] },
  micro: { pos: [1.3, 1.1, 2.2], target: [0, 0.7, 0] },
};

export class NeuralSpindleScene {
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly renderer: THREE.WebGLRenderer;
  readonly composer: EffectComposer;
  readonly controls: OrbitControls;
  readonly verlet = new VerletGraph();
  readonly anatomy: AnatomyBuilder;

  private readonly wetUniforms = {
    uTime: { value: 0 },
    uPulse: { value: 0.2 },
    uEntropy: { value: 0.15 },
    uAccentColor: { value: new THREE.Color('#22d3ee') },
  };
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private readonly clock = new THREE.Clock();

  private animFrameId = 0;
  private tweenPos: THREE.Vector3 | null = null;
  private tweenTarget: THREE.Vector3 | null = null;
  private currentDiff: TraceDiff | null = null;
  private branchOrder: string[] = [];

  onHover?: (info: HoverInfo | null) => void;
  onSelect?: (focusId: string, label: string) => void;

  constructor(private readonly container: HTMLElement) {
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);

    this.scene.fog = new THREE.FogExp2('#04070e', 0.022);
    this.camera = new THREE.PerspectiveCamera(48, w / h, 0.08, 160);
    this.camera.position.set(...CAMERA_PRESETS.panorama.pos);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.minDistance = 0.45; // granular macro zoom
    this.controls.maxDistance = 42.0; // full panoramic overview
    this.controls.target.set(...CAMERA_PRESETS.panorama.target);

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    const bloom = new UnrealBloomPass(new THREE.Vector2(w, h), 0.55, 0.42, 0.38);
    this.composer.addPass(bloom);

    this.setupLighting();
    this.anatomy = new AnatomyBuilder(this.scene, this.verlet, this.wetUniforms);
    this.anatomy.init();

    this.bindEvents();
    this.animate();
  }

  private setupLighting(): void {
    const ambient = new THREE.AmbientLight('#16243b', 0.9);
    const key = new THREE.DirectionalLight('#bae6fd', 2.4);
    key.position.set(8, 12, 10);
    const rim = new THREE.DirectionalLight('#f59e0b', 1.45);
    rim.position.set(-10, -4, -8);
    const corePoint = new THREE.PointLight('#22d3ee', 4.5, 18, 1.6);
    corePoint.position.set(0, 0.7, 0);
    this.scene.add(ambient, key, rim, corePoint);
  }

  private bindEvents(): void {
    const el = this.renderer.domElement;
    el.addEventListener('pointermove', this.handlePointerMove);
    el.addEventListener('click', this.handleClick);
    window.addEventListener('resize', this.handleResize);
  }

  private handleResize = (): void => {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
  };

  private handlePointerMove = (ev: PointerEvent): void => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.anatomy.interactiveMeshes, false);
    if (hits.length > 0 && hits[0].object.userData?.label) {
      const ud = hits[0].object.userData;
      this.renderer.domElement.style.cursor = 'pointer';
      this.onHover?.({
        label: String(ud.label),
        kind: String(ud.kind),
        x: ev.clientX - rect.left,
        y: ev.clientY - rect.top,
      });
    } else {
      this.renderer.domElement.style.cursor = 'grab';
      this.onHover?.(null);
    }
  };

  private handleClick = (): void => {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.anatomy.interactiveMeshes, false);
    if (hits.length > 0) {
      const ud = hits[0].object.userData;
      const target = (ud.target as THREE.Vector3 | undefined) ?? hits[0].point;
      this.focusOnPoint(target, ud.kind === 'candidate' || ud.kind === 'decode' ? 2.6 : 4.6);
      if (ud.focusId && ud.label) {
        this.onSelect?.(String(ud.focusId), String(ud.label));
      }
    }
  };

  setCameraPreset(preset: CameraPreset): void {
    const cfg = CAMERA_PRESETS[preset];
    this.tweenPos = new THREE.Vector3(...cfg.pos);
    this.tweenTarget = new THREE.Vector3(...cfg.target);
  }

  focusOnPoint(target: THREE.Vector3, distance = 4.2): void {
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    if (dir.lengthSq() < 0.01) dir.set(0, 0.3, 1).normalize();
    this.tweenTarget = target.clone();
    this.tweenPos = target.clone().add(dir.multiplyScalar(distance));
  }

  resetSimulation(): void {
    this.branchOrder = [];
    this.anatomy.clearDynamicOutputs();
  }

  setDiffOverlay(diff: TraceDiff | null): void {
    this.currentDiff = diff;
  }

  applyEvent(ev: ForwardPassEvent, expectedTotalBranches = 3): void {
    const d = ev.data;
    if (ev.kind === 'run_started') {
      this.resetSimulation();
      const qKeys = d.question_keys as string[] | undefined;
      const total = qKeys?.length ?? expectedTotalBranches;
      this.branchOrder = [];
      this.wetUniforms.uEntropy.value = 0.15;
      if (total > 0) {
        this.anatomy.triggerPrefill([1, 4]);
      }
      return;
    }
    if (ev.kind === 'prefill_chunk') {
      const start = Number(d.layer_start ?? 0) + 1;
      const end = Number(d.layer_end ?? 35) + 1;
      this.anatomy.triggerPrefill([start, end]);
      return;
    }
    if (ev.kind === 'checkpoint_event') {
      const action = String(d.action ?? 'save') as 'save' | 'rollback' | 'miss';
      this.anatomy.triggerCheckpoint(action);
      return;
    }
    if (ev.kind === 'branch_probe') {
      const key = String(d.question_key ?? 'q');
      if (!this.branchOrder.includes(key)) {
        this.branchOrder.push(key);
      }
      const qtype = String(d.question_type ?? d.qtype ?? 'choice');
      const probs = (d.probabilities as Record<string, number>) ?? {};
      const conf = Number(d.confidence ?? 0.5);
      const selected = Object.entries(probs).sort((a, b) => b[1] - a[1])[0]?.[0] ?? 'A';
      this.wetUniforms.uEntropy.value = Math.max(0.1, 1.0 - conf);
      const total = Math.max(expectedTotalBranches, this.branchOrder.length);
      this.anatomy.upsertBranchProbe(
        key,
        qtype,
        probs,
        conf,
        selected,
        total,
        this.branchOrder.indexOf(key),
        this.currentDiff?.questions[key],
      );
      return;
    }
    if (ev.kind === 'decode_token') {
      const step = Number(d.token_index ?? d.step ?? 0);
      const text = String(d.token ?? d.token_text ?? '');
      const conf = Number(d.confidence ?? 0.75);
      const entropy = Math.max(0.05, 1.0 - conf);
      this.wetUniforms.uEntropy.value = entropy;
      this.anatomy.appendDecodeToken(step, text, entropy);
    }
  }

  replayUpTo(events: ForwardPassEvent[], uptoSeq: number, expectedBranches = 3): void {
    this.resetSimulation();
    for (const ev of events) {
      if (ev.seq > uptoSeq) break;
      this.applyEvent(ev, expectedBranches);
    }
  }

  private animate = (): void => {
    this.animFrameId = requestAnimationFrame(this.animate);
    const dt = this.clock.getDelta();
    const elapsed = this.clock.elapsedTime;

    if (this.tweenPos && this.tweenTarget) {
      this.camera.position.lerp(this.tweenPos, 0.08);
      this.controls.target.lerp(this.tweenTarget, 0.08);
      if (
        this.camera.position.distanceTo(this.tweenPos) < 0.04 &&
        this.controls.target.distanceTo(this.tweenTarget) < 0.04
      ) {
        this.tweenPos = null;
        this.tweenTarget = null;
      }
    }

    this.verlet.step(dt, elapsed);
    this.anatomy.update(dt, elapsed);
    this.controls.update();
    this.composer.render();
  };

  dispose(): void {
    cancelAnimationFrame(this.animFrameId);
    const el = this.renderer.domElement;
    el.removeEventListener('pointermove', this.handlePointerMove);
    el.removeEventListener('click', this.handleClick);
    window.removeEventListener('resize', this.handleResize);
    this.controls.dispose();
    this.composer.dispose();
    this.renderer.dispose();
    el.remove();
  }
}
