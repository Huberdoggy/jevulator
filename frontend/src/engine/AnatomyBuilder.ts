import * as THREE from 'three';
import { VerletGraph } from './VerletPhysics';
import {
  WetShaderUniforms,
  createNucleusAuraMaterial,
  createPulseFilamentMaterial,
  enhanceWetPhysicalMaterial,
} from './shaders/wetMembrane';
import type { QuestionDiff } from '../types/telemetry';

export interface LayerRingEntry {
  layerIndex: number;
  isFullAttention: boolean;
  mesh: THREE.Mesh;
  material: THREE.MeshPhysicalMaterial;
  baseEmissive: THREE.Color;
  activation: number;
}

export interface BranchVisualEntry {
  key: string;
  qtype: string;
  satellite: THREE.Mesh;
  filament: THREE.Mesh;
  filamentMat: THREE.ShaderMaterial;
  candidates: Map<
    string,
    {
      orb: THREE.Mesh;
      tether: THREE.Mesh;
      tetherMat: THREE.ShaderMaterial;
      diffHalo?: THREE.Mesh;
      probability: number;
    }
  >;
  selectedLabel?: string;
  confidence: number;
}

export interface DecodeNodeEntry {
  step: number;
  tokenText: string;
  orb: THREE.Mesh;
  filament?: THREE.Mesh;
  filamentMat?: THREE.ShaderMaterial;
}

interface PBRTextureSet {
  map?: THREE.Texture;
  normalMap?: THREE.Texture;
  roughnessMap?: THREE.Texture;
  displacementMap?: THREE.Texture;
  emissiveMap?: THREE.Texture;
}

const TOTAL_LAYERS = 36;
const ATTENTION_INTERVAL = 4;

export class AnatomyBuilder {
  readonly root = new THREE.Group();
  readonly prefillGroup = new THREE.Group();
  readonly coreGroup = new THREE.Group();
  readonly branchGroup = new THREE.Group();
  readonly decodeGroup = new THREE.Group();
  readonly interactiveMeshes: THREE.Object3D[] = [];

  readonly layerRings: LayerRingEntry[] = [];
  readonly branches = new Map<string, BranchVisualEntry>();
  readonly decodeNodes: DecodeNodeEntry[] = [];

  nucleusMesh!: THREE.Mesh;
  nucleusMaterial!: THREE.MeshPhysicalMaterial;
  nucleusAuraMat!: THREE.ShaderMaterial;
  shockwaveRing!: THREE.Mesh;
  shockwaveMat!: THREE.MeshBasicMaterial;
  tokenPackets!: THREE.InstancedMesh;
  ambientSpores!: THREE.Points;

  private readonly packetCount = 160;
  private readonly packetPhases = new Float32Array(160);
  private readonly dummy = new THREE.Object3D();
  private prefillActivity = 0.15;
  private nucleusCharge = 0.35;
  private shockwaveLife = 0;
  private shockwaveColor = new THREE.Color('#22d3ee');

  private attentionTex: PBRTextureSet = {};
  private membraneTex: PBRTextureSet = {};
  private nucleusTex: PBRTextureSet = {};

  constructor(
    private readonly scene: THREE.Scene,
    private readonly verlet: VerletGraph,
    private readonly wetUniforms: WetShaderUniforms,
  ) {
    this.scene.add(this.root);
    this.root.add(this.prefillGroup, this.coreGroup, this.branchGroup, this.decodeGroup);
  }

  init(): void {
    this.buildAmbientSpores();
    this.buildPrefillSpine();
    this.buildComputeCore();
    this.buildCheckpointNucleus();
    void this.loadTextures();
  }

  private loadTex(path: string, srgb = false, repeat = 1): Promise<THREE.Texture | undefined> {
    const loader = new THREE.TextureLoader();
    return new Promise((resolve) => {
      loader.load(
        path,
        (tex) => {
          tex.wrapS = THREE.RepeatWrapping;
          tex.wrapT = THREE.RepeatWrapping;
          tex.repeat.set(repeat, repeat);
          tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
          resolve(tex);
        },
        undefined,
        () => resolve(undefined),
      );
    });
  }

  private async loadSet(stem: string, repeat: number): Promise<PBRTextureSet> {
    const base = `/assets/textures/${stem}`;
    const [map, normalMap, roughnessMap, displacementMap, emissiveMap] = await Promise.all([
      this.loadTex(`${base}_albedo.png`, true, repeat),
      this.loadTex(`${base}_normal.png`, false, repeat),
      this.loadTex(`${base}_roughness.png`, false, repeat),
      this.loadTex(`${base}_height.png`, false, repeat),
      this.loadTex(`${base}_emissive.png`, true, repeat),
    ]);
    return { map, normalMap, roughnessMap, displacementMap, emissiveMap };
  }

  private applyTextureSet(
    mat: THREE.MeshPhysicalMaterial,
    set: PBRTextureSet,
    displacementScale = 0,
  ): void {
    if (set.map) mat.map = set.map;
    if (set.normalMap) mat.normalMap = set.normalMap;
    if (set.roughnessMap) mat.roughnessMap = set.roughnessMap;
    if (set.emissiveMap) mat.emissiveMap = set.emissiveMap;
    if (displacementScale > 0 && set.displacementMap) {
      mat.displacementMap = set.displacementMap;
      mat.displacementScale = displacementScale;
    }
    mat.needsUpdate = true;
  }

  private async loadTextures(): Promise<void> {
    const loader = new THREE.TextureLoader();
    const skyPromise = new Promise<THREE.Texture | undefined>((resolve) => {
      loader.load(
        '/assets/textures/neural_void_skybox.png',
        (tex) => {
          tex.mapping = THREE.EquirectangularReflectionMapping;
          tex.colorSpace = THREE.SRGBColorSpace;
          resolve(tex);
        },
        undefined,
        () => resolve(undefined),
      );
    });

    const [sky, attn, mem, nuc] = await Promise.all([
      skyPromise,
      this.loadSet('attention_lattice', 2),
      this.loadSet('cortical_membrane', 2),
      this.loadSet('checkpoint_nucleus', 1),
    ]);
    this.attentionTex = attn;
    this.membraneTex = mem;
    this.nucleusTex = nuc;

    if (sky) {
      this.scene.environment = sky;
      this.scene.environmentIntensity = 1.25;
      this.scene.background = sky;
      this.scene.backgroundIntensity = 0.24;
    } else {
      this.scene.background = new THREE.Color('#04070e');
    }

    for (const obj of this.prefillGroup.children) {
      if (obj instanceof THREE.Mesh && obj.material instanceof THREE.MeshPhysicalMaterial) {
        this.applyTextureSet(obj.material, mem);
      }
    }
    for (const ring of this.layerRings) {
      this.applyTextureSet(
        ring.material,
        ring.isFullAttention ? attn : mem,
        ring.isFullAttention ? 0.04 : 0,
      );
    }
    this.applyTextureSet(this.nucleusMaterial, nuc, 0.14);
    for (const b of this.branches.values()) {
      if (b.satellite.material instanceof THREE.MeshPhysicalMaterial) {
        this.applyTextureSet(b.satellite.material, attn);
      }
    }
  }

  private buildAmbientSpores(): void {
    const count = 420;
    const positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i += 1) {
      const r = 7 + Math.random() * 19;
      const theta = Math.random() * Math.PI * 2;
      const y = (Math.random() - 0.5) * 26;
      positions[i * 3] = Math.cos(theta) * r;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = Math.sin(theta) * r;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.PointsMaterial({
      color: '#38bdf8',
      size: 0.08,
      transparent: true,
      opacity: 0.35,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.ambientSpores = new THREE.Points(geo, mat);
    this.root.add(this.ambientSpores);
  }

  private buildPrefillSpine(): void {
    const points: THREE.Vector3[] = [];
    for (let i = 0; i <= 24; i += 1) {
      const t = i / 24;
      const y = -9.6 + t * 6.4;
      const r = 0.25 + (1 - t) * 0.42;
      const angle = t * Math.PI * 3.0;
      points.push(new THREE.Vector3(Math.cos(angle) * r, y, Math.sin(angle) * r));
    }
    const curve = new THREE.CatmullRomCurve3(points);
    const tubeGeo = new THREE.TubeGeometry(curve, 96, 0.22, 18, false);
    const tubeMat = new THREE.MeshPhysicalMaterial({
      color: '#0b192c',
      emissive: '#083344',
      emissiveIntensity: 0.5,
      roughness: 0.12,
      metalness: 0.1,
      clearcoat: 1.0,
      clearcoatRoughness: 0.06,
      transparent: true,
      opacity: 0.72,
    });
    enhanceWetPhysicalMaterial(tubeMat, this.wetUniforms, 0.015);
    const spineMesh = new THREE.Mesh(tubeGeo, tubeMat);
    spineMesh.userData = {
      focusId: 'prefill-spine',
      label: 'Prefill Intake Spine',
      kind: 'prefill',
      target: new THREE.Vector3(0, -6.2, 0),
    };
    this.prefillGroup.add(spineMesh);
    this.interactiveMeshes.push(spineMesh);

    const pktGeo = new THREE.SphereGeometry(0.085, 10, 10);
    const pktMat = new THREE.MeshBasicMaterial({
      color: '#38bdf8',
      transparent: true,
      opacity: 0.9,
    });
    this.tokenPackets = new THREE.InstancedMesh(pktGeo, pktMat, this.packetCount);
    for (let i = 0; i < this.packetCount; i += 1) {
      this.packetPhases[i] = i / this.packetCount;
    }
    this.prefillGroup.add(this.tokenPackets);
  }

  private buildComputeCore(): void {
    const yStart = -2.8;
    const spacing = 0.2;

    for (let i = 0; i < TOTAL_LAYERS; i += 1) {
      const layerNum = i + 1;
      const isFullAttention = layerNum % ATTENTION_INTERVAL === 0;
      const y = yStart + i * spacing;
      const norm = i / (TOTAL_LAYERS - 1);
      const waist = 1.0 + 0.42 * Math.sin(norm * Math.PI);
      const radius = (isFullAttention ? 2.55 : 2.15) * waist;
      const tubeRadius = isFullAttention ? 0.145 : 0.068;

      const geo = new THREE.TorusGeometry(
        radius,
        tubeRadius,
        isFullAttention ? 28 : 16,
        isFullAttention ? 96 : 64,
      );
      const baseEmissive = isFullAttention
        ? new THREE.Color('#f59e0b')
        : new THREE.Color('#0ea5e9');
      const mat = new THREE.MeshPhysicalMaterial({
        color: isFullAttention ? '#182234' : '#0b1829',
        emissive: baseEmissive.clone().multiplyScalar(isFullAttention ? 0.28 : 0.18),
        emissiveIntensity: 1.0,
        roughness: isFullAttention ? 0.16 : 0.09,
        metalness: isFullAttention ? 0.25 : 0.05,
        clearcoat: 1.0,
        clearcoatRoughness: 0.06,
        transparent: !isFullAttention,
        opacity: isFullAttention ? 1.0 : 0.62,
      });
      enhanceWetPhysicalMaterial(mat, this.wetUniforms, isFullAttention ? 0.012 : 0.008);

      const mesh = new THREE.Mesh(geo, mat);
      mesh.rotation.x = Math.PI / 2;
      mesh.position.y = y;
      mesh.userData = {
        focusId: `layer-${layerNum}`,
        label: isFullAttention
          ? `Layer ${layerNum} · Full Attention (KV)`
          : `Layer ${layerNum} · Gated DeltaNet (SSM)`,
        kind: isFullAttention ? 'full-attention' : 'deltanet',
        target: new THREE.Vector3(0, y, 0),
      };
      this.coreGroup.add(mesh);
      this.interactiveMeshes.push(mesh);
      this.layerRings.push({
        layerIndex: layerNum,
        isFullAttention,
        mesh,
        material: mat,
        baseEmissive,
        activation: 0.1,
      });
    }
  }

  private buildCheckpointNucleus(): void {
    const center = new THREE.Vector3(0, 0.7, 0);
    const geo = new THREE.IcosahedronGeometry(1.12, 5);
    this.nucleusMaterial = new THREE.MeshPhysicalMaterial({
      color: '#0e2436',
      emissive: '#0d9488',
      emissiveIntensity: 0.85,
      roughness: 0.08,
      metalness: 0.08,
      clearcoat: 1.0,
      clearcoatRoughness: 0.04,
    });
    enhanceWetPhysicalMaterial(this.nucleusMaterial, this.wetUniforms, 0.03);
    this.nucleusMesh = new THREE.Mesh(geo, this.nucleusMaterial);
    this.nucleusMesh.position.copy(center);
    this.nucleusMesh.userData = {
      focusId: 'checkpoint-nucleus',
      label: 'Checkpoint State Nucleus (--ctx-checkpoints)',
      kind: 'nucleus',
      target: center.clone(),
    };
    this.coreGroup.add(this.nucleusMesh);
    this.interactiveMeshes.push(this.nucleusMesh);

    this.nucleusAuraMat = createNucleusAuraMaterial();
    const auraMesh = new THREE.Mesh(new THREE.IcosahedronGeometry(1.48, 4), this.nucleusAuraMat);
    auraMesh.position.copy(center);
    this.coreGroup.add(auraMesh);

    this.shockwaveMat = new THREE.MeshBasicMaterial({
      color: '#22d3ee',
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.shockwaveRing = new THREE.Mesh(new THREE.RingGeometry(0.9, 1.15, 64), this.shockwaveMat);
    this.shockwaveRing.rotation.x = Math.PI / 2;
    this.shockwaveRing.position.copy(center);
    this.coreGroup.add(this.shockwaveRing);

    this.verlet.upsertNode('nucleus', center, { pinned: true });
  }

  clearDynamicOutputs(): void {
    for (const entry of this.branches.values()) {
      this.branchGroup.remove(entry.satellite, entry.filament);
      for (const cand of entry.candidates.values()) {
        this.branchGroup.remove(cand.orb, cand.tether);
        if (cand.diffHalo) this.branchGroup.remove(cand.diffHalo);
      }
    }
    this.branches.clear();
    this.verlet.clearSpringsForPrefix('branch:');
    this.verlet.clearSpringsForPrefix('cand:');

    for (const node of this.decodeNodes) {
      this.decodeGroup.remove(node.orb);
      if (node.filament) this.decodeGroup.remove(node.filament);
    }
    this.decodeNodes.length = 0;
    this.verlet.clearSpringsForPrefix('decode:');
    this.refreshInteractiveList();
  }

  private refreshInteractiveList(): void {
    const staticMeshes = this.interactiveMeshes.filter(
      (obj) =>
        obj.userData?.kind === 'prefill' ||
        obj.userData?.kind === 'full-attention' ||
        obj.userData?.kind === 'deltanet' ||
        obj.userData?.kind === 'nucleus',
    );
    this.interactiveMeshes.length = 0;
    this.interactiveMeshes.push(...staticMeshes);
    for (const b of this.branches.values()) {
      this.interactiveMeshes.push(b.satellite);
      for (const c of b.candidates.values()) {
        this.interactiveMeshes.push(c.orb);
      }
    }
    for (const d of this.decodeNodes) {
      this.interactiveMeshes.push(d.orb);
    }
  }

  triggerPrefill(activeLayerBand: [number, number]): void {
    this.prefillActivity = 1.0;
    for (const ring of this.layerRings) {
      if (ring.layerIndex >= activeLayerBand[0] && ring.layerIndex <= activeLayerBand[1]) {
        ring.activation = 1.0;
      }
    }
    this.verlet.applyRadialImpulse(new THREE.Vector3(0, 0.7, 0), 0.14);
  }

  triggerCheckpoint(action: 'save' | 'rollback' | 'miss'): void {
    if (action === 'rollback') {
      this.shockwaveColor.set('#10b981');
      this.nucleusCharge = 1.0;
      this.verlet.applyRollbackSnap(new THREE.Vector3(0, 0.7, 0), 0.35);
    } else if (action === 'miss') {
      this.shockwaveColor.set('#f43f5e');
      this.nucleusCharge = 0.85;
      this.verlet.applyRadialImpulse(new THREE.Vector3(0, 0.7, 0), 0.28);
    } else {
      this.shockwaveColor.set('#f59e0b');
      this.nucleusCharge = 0.75;
    }
    this.shockwaveLife = 1.0;
  }

  upsertBranchProbe(
    key: string,
    qtype: string,
    probabilities: Record<string, number>,
    confidenceVal: number,
    selectedLabel: string,
    totalBranches: number,
    branchIndex: number,
    diff?: QuestionDiff,
  ): void {
    const angle = (branchIndex / Math.max(1, totalBranches)) * Math.PI * 2;
    const radius = 4.6;
    const anchor = new THREE.Vector3(
      Math.cos(angle) * radius,
      6.4 + (branchIndex % 2) * 0.9,
      Math.sin(angle) * radius,
    );
    const branchNodeId = `branch:${key}`;
    this.verlet.upsertNode(branchNodeId, anchor, {
      anchorStrength: 0.08,
      entropyJitter: Math.max(0, 1.0 - confidenceVal),
    });
    this.verlet.addSpring('nucleus', branchNodeId, anchor.distanceTo(new THREE.Vector3(0, 0.7, 0)), 0.12);

    let entry = this.branches.get(key);
    if (!entry) {
      const satGeo =
        qtype === 'noul'
          ? new THREE.OctahedronGeometry(0.46, 2)
          : qtype === 'score'
            ? new THREE.CylinderGeometry(0.42, 0.42, 0.32, 16)
            : new THREE.IcosahedronGeometry(0.48, 3);
      const satMat = new THREE.MeshPhysicalMaterial({
        color: '#0f293c',
        emissive: qtype === 'noul' ? '#22d3ee' : qtype === 'score' ? '#f59e0b' : '#38bdf8',
        emissiveIntensity: 0.75,
        roughness: 0.1,
        clearcoat: 1.0,
      });
      this.applyTextureSet(satMat, this.attentionTex);
      enhanceWetPhysicalMaterial(satMat, this.wetUniforms, 0.02);
      const satellite = new THREE.Mesh(satGeo, satMat);
      satellite.position.copy(anchor);
      satellite.userData = {
        focusId: `branch-${key}`,
        label: `${key} (${qtype})`,
        kind: 'branch',
        meta: { key, qtype, confidence: confidenceVal, probabilities },
        target: anchor.clone(),
      };

      const filamentMat = createPulseFilamentMaterial(
        new THREE.Color('#0284c7'),
        new THREE.Color('#22d3ee'),
      );
      const filament = new THREE.Mesh(new THREE.BufferGeometry(), filamentMat);
      this.branchGroup.add(satellite, filament);
      entry = {
        key,
        qtype,
        satellite,
        filament,
        filamentMat,
        candidates: new Map(),
        selectedLabel,
        confidence: confidenceVal,
      };
      this.branches.set(key, entry);
    }

    entry.confidence = confidenceVal;
    entry.selectedLabel = selectedLabel;
    entry.filamentMat.uniforms.uActivity.value = 0.35 + confidenceVal * 0.9;
    entry.satellite.userData.meta = { key, qtype, confidence: confidenceVal, probabilities };

    const labels = Object.keys(probabilities);
    labels.forEach((lab, idx) => {
      const prob = probabilities[lab] ?? 0;
      const cAngle = angle + ((idx - (labels.length - 1) / 2) * 0.65);
      const cDist = 1.65 - prob * 0.45;
      const cAnchor = new THREE.Vector3(
        anchor.x + Math.cos(cAngle) * cDist,
        anchor.y + 1.35 + prob * 0.8,
        anchor.z + Math.sin(cAngle) * cDist,
      );
      const cId = `cand:${key}:${lab}`;
      this.verlet.upsertNode(cId, cAnchor, {
        anchorStrength: 0.1,
        entropyJitter: (1 - prob) * 0.5,
      });
      this.verlet.addSpring(branchNodeId, cId, cDist, 0.18);

      let cand = entry!.candidates.get(lab);
      if (!cand) {
        const orbMat = new THREE.MeshPhysicalMaterial({
          color: '#0e2238',
          emissive: lab === selectedLabel ? '#22d3ee' : '#1e3a5f',
          emissiveIntensity: 0.4 + prob * 1.6,
          roughness: 0.08,
          clearcoat: 1.0,
        });
        const orb = new THREE.Mesh(new THREE.SphereGeometry(0.18, 20, 20), orbMat);
        orb.position.copy(cAnchor);
        orb.userData = {
          focusId: `cand-${key}-${lab}`,
          label: `${key} → ${lab} (${(prob * 100).toFixed(1)}%)`,
          kind: 'candidate',
          target: cAnchor.clone(),
        };
        const tetherMat = createPulseFilamentMaterial(
          new THREE.Color('#0ea5e9'),
          new THREE.Color('#38bdf8'),
        );
        const tether = new THREE.Mesh(new THREE.BufferGeometry(), tetherMat);
        this.branchGroup.add(orb, tether);
        cand = { orb, tether, tetherMat, probability: prob };
        entry!.candidates.set(lab, cand);
      }

      cand.probability = prob;
      const scale = 0.65 + prob * 1.45;
      cand.orb.scale.setScalar(scale);
      const oMat = cand.orb.material as THREE.MeshPhysicalMaterial;
      oMat.emissive.set(lab === selectedLabel ? '#22d3ee' : '#1d4ed8');
      oMat.emissiveIntensity = 0.25 + prob * 2.1;
      cand.tetherMat.uniforms.uActivity.value = 0.15 + prob * 1.4;
      cand.tetherMat.uniforms.uOpacity.value = 0.25 + prob * 0.75;

      if (diff) {
        const delta = diff.prob_deltas[lab] ?? 0;
        if (!cand.diffHalo) {
          const halo = new THREE.Mesh(
            new THREE.RingGeometry(0.24, 0.34, 32),
            new THREE.MeshBasicMaterial({
              color: delta >= 0 ? '#10b981' : '#f43f5e',
              side: THREE.DoubleSide,
              transparent: true,
              opacity: 0.85,
            }),
          );
          this.branchGroup.add(halo);
          cand.diffHalo = halo;
        }
        const hMat = cand.diffHalo.material as THREE.MeshBasicMaterial;
        hMat.color.set(delta >= 0 ? '#10b981' : '#f43f5e');
        hMat.opacity = Math.min(0.95, 0.2 + Math.abs(delta) * 2.5);
        cand.diffHalo.scale.setScalar(1.0 + Math.abs(delta) * 2.0);
      } else if (cand.diffHalo) {
        this.branchGroup.remove(cand.diffHalo);
        cand.diffHalo = undefined;
      }
    });

    this.refreshInteractiveList();
  }

  appendDecodeToken(step: number, tokenText: string, entropy: number): void {
    const theta = step * 0.55;
    const radius = 1.6 + Math.min(2.4, step * 0.06);
    const y = 4.6 + step * 0.24;
    const anchor = new THREE.Vector3(Math.cos(theta) * radius, y, Math.sin(theta) * radius);
    const nodeId = `decode:${step}`;
    this.verlet.upsertNode(nodeId, anchor, {
      anchorStrength: 0.09,
      entropyJitter: Math.min(1.0, entropy),
    });

    const prevId = step > 0 ? `decode:${step - 1}` : 'nucleus';
    const prevNode = this.verlet.getNode(prevId);
    if (prevNode) {
      this.verlet.addSpring(prevId, nodeId, anchor.distanceTo(prevNode.anchor), 0.22);
    }

    const orbMat = new THREE.MeshPhysicalMaterial({
      color: '#0d2538',
      emissive: entropy > 0.65 ? '#f59e0b' : '#22d3ee',
      emissiveIntensity: 1.25,
      roughness: 0.08,
      clearcoat: 1.0,
    });
    const orb = new THREE.Mesh(new THREE.SphereGeometry(0.18, 16, 16), orbMat);
    orb.position.copy(anchor);
    orb.userData = {
      focusId: `decode-${step}`,
      label: `Step ${step}: ${JSON.stringify(tokenText)}`,
      kind: 'decode',
      target: anchor.clone(),
    };

    const filamentMat = createPulseFilamentMaterial(
      new THREE.Color('#0ea5e9'),
      new THREE.Color('#f59e0b'),
    );
    const filament = new THREE.Mesh(new THREE.BufferGeometry(), filamentMat);
    this.decodeGroup.add(orb, filament);
    this.decodeNodes.push({ step, tokenText, orb, filament, filamentMat });
    this.refreshInteractiveList();
  }

  private rebuildFilamentTube(mesh: THREE.Mesh, from: THREE.Vector3, to: THREE.Vector3, radius: number): void {
    const mid = from.clone().lerp(to, 0.5);
    mid.y += 0.28;
    const curve = new THREE.QuadraticBezierCurve3(from, mid, to);
    const nextGeo = new THREE.TubeGeometry(curve, 14, radius, 6, false);
    mesh.geometry.dispose();
    mesh.geometry = nextGeo;
  }

  update(dt: number, elapsed: number): void {
    this.wetUniforms.uTime.value = elapsed;
    this.wetUniforms.uPulse.value = Math.max(0.1, this.prefillActivity);
    this.nucleusAuraMat.uniforms.uTime.value = elapsed;
    this.nucleusAuraMat.uniforms.uCharge.value = this.nucleusCharge;

    this.prefillActivity = Math.max(0.12, this.prefillActivity - dt * 0.45);
    this.nucleusCharge = Math.max(0.32, this.nucleusCharge - dt * 0.35);
    this.ambientSpores.rotation.y = elapsed * 0.025;
    this.nucleusMesh.rotation.y = elapsed * 0.18;

    if (this.shockwaveLife > 0) {
      this.shockwaveLife = Math.max(0, this.shockwaveLife - dt * 1.4);
      const s = 1.0 + (1.0 - this.shockwaveLife) * 5.0;
      this.shockwaveRing.scale.setScalar(s);
      this.shockwaveMat.color.copy(this.shockwaveColor);
      this.shockwaveMat.opacity = this.shockwaveLife * 0.75;
    } else {
      this.shockwaveMat.opacity = 0;
    }

    for (const ring of this.layerRings) {
      ring.activation = Math.max(0.08, ring.activation - dt * 0.6);
      const baseScale = ring.isFullAttention ? 0.3 : 0.18;
      ring.material.emissive
        .copy(ring.baseEmissive)
        .multiplyScalar(baseScale + ring.activation * 0.9);
      ring.mesh.rotation.z = elapsed * (ring.isFullAttention ? 0.12 : -0.2);
    }

    // Update prefill token packets
    const speed = 0.12 + this.prefillActivity * 0.45;
    for (let i = 0; i < this.packetCount; i += 1) {
      this.packetPhases[i] = (this.packetPhases[i] + dt * speed) % 1.0;
      const t = this.packetPhases[i];
      const y = -9.6 + t * 6.4;
      const r = 0.25 + (1 - t) * 0.42;
      const angle = t * Math.PI * 3.0 + (i % 5) * 0.4;
      this.dummy.position.set(Math.cos(angle) * r, y, Math.sin(angle) * r);
      this.dummy.scale.setScalar(0.6 + this.prefillActivity * 0.7);
      this.dummy.updateMatrix();
      this.tokenPackets.setMatrixAt(i, this.dummy.matrix);
    }
    this.tokenPackets.instanceMatrix.needsUpdate = true;

    // Sync Verlet-driven branches & decode axon
    const nucPos = this.verlet.getNode('nucleus')?.pos ?? new THREE.Vector3(0, 0.7, 0);
    for (const entry of this.branches.values()) {
      const bNode = this.verlet.getNode(`branch:${entry.key}`);
      if (!bNode) continue;
      entry.satellite.position.copy(bNode.pos);
      entry.satellite.userData.target = bNode.pos.clone();
      entry.satellite.rotation.y = elapsed * 0.5;
      entry.filamentMat.uniforms.uTime.value = elapsed;
      this.rebuildFilamentTube(entry.filament, nucPos, bNode.pos, 0.032 + entry.confidence * 0.03);

      for (const [lab, cand] of entry.candidates.entries()) {
        const cNode = this.verlet.getNode(`cand:${entry.key}:${lab}`);
        if (!cNode) continue;
        cand.orb.position.copy(cNode.pos);
        cand.orb.userData.target = cNode.pos.clone();
        cand.tetherMat.uniforms.uTime.value = elapsed;
        this.rebuildFilamentTube(cand.tether, bNode.pos, cNode.pos, 0.015 + cand.probability * 0.045);
        if (cand.diffHalo) {
          cand.diffHalo.position.copy(cNode.pos);
          cand.diffHalo.lookAt(this.scene.position);
        }
      }
    }

    for (let i = 0; i < this.decodeNodes.length; i += 1) {
      const dn = this.decodeNodes[i];
      const dNode = this.verlet.getNode(`decode:${dn.step}`);
      if (!dNode) continue;
      dn.orb.position.copy(dNode.pos);
      dn.orb.userData.target = dNode.pos.clone();
      if (dn.filament && dn.filamentMat) {
        dn.filamentMat.uniforms.uTime.value = elapsed;
        const prevPos =
          i === 0 ? nucPos : (this.verlet.getNode(`decode:${dn.step - 1}`)?.pos ?? nucPos);
        this.rebuildFilamentTube(dn.filament, prevPos, dNode.pos, 0.028);
      }
    }
  }
}
