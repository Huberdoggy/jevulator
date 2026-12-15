import * as THREE from 'three';

export interface VerletNode {
  id: string;
  pos: THREE.Vector3;
  prevPos: THREE.Vector3;
  anchor: THREE.Vector3;
  mass: number;
  anchorStrength: number;
  pinned: boolean;
  entropyJitter: number;
}

export interface VerletSpring {
  a: string;
  b: string;
  restLength: number;
  stiffness: number;
}

/**
 * Lightweight 3D Verlet / spring-damper solver for organic neural filaments
 * and branch satellites reacting to prefill surges, checkpoint rollbacks,
 * and entropy-proportional decision uncertainty.
 */
export class VerletGraph {
  private nodes = new Map<string, VerletNode>();
  private springs: VerletSpring[] = [];
  private _tmpDelta = new THREE.Vector3();
  private _tmpVel = new THREE.Vector3();

  clear(): void {
    this.nodes.clear();
    this.springs = [];
  }

  upsertNode(
    id: string,
    anchor: THREE.Vector3,
    options: { mass?: number; anchorStrength?: number; pinned?: boolean; entropyJitter?: number } = {},
  ): VerletNode {
    const existing = this.nodes.get(id);
    if (existing) {
      existing.anchor.copy(anchor);
      if (options.pinned !== undefined) existing.pinned = options.pinned;
      if (options.anchorStrength !== undefined) existing.anchorStrength = options.anchorStrength;
      if (options.entropyJitter !== undefined) existing.entropyJitter = options.entropyJitter;
      return existing;
    }
    const node: VerletNode = {
      id,
      pos: anchor.clone(),
      prevPos: anchor.clone(),
      anchor: anchor.clone(),
      mass: options.mass ?? 1.0,
      anchorStrength: options.anchorStrength ?? 0.08,
      pinned: options.pinned ?? false,
      entropyJitter: options.entropyJitter ?? 0.0,
    };
    this.nodes.set(id, node);
    return node;
  }

  getNode(id: string): VerletNode | undefined {
    return this.nodes.get(id);
  }

  addSpring(a: string, b: string, restLength: number, stiffness = 0.25): void {
    this.springs.push({ a, b, restLength, stiffness });
  }

  clearSpringsForPrefix(prefix: string): void {
    this.springs = this.springs.filter((s) => !s.a.startsWith(prefix) && !s.b.startsWith(prefix));
    for (const key of Array.from(this.nodes.keys())) {
      if (key.startsWith(prefix)) {
        this.nodes.delete(key);
      }
    }
  }

  applyRadialImpulse(center: THREE.Vector3, strength: number): void {
    for (const node of this.nodes.values()) {
      if (node.pinned) continue;
      this._tmpDelta.subVectors(node.pos, center);
      const dist = Math.max(0.4, this._tmpDelta.length());
      this._tmpDelta.normalize().multiplyScalar(strength / (1.0 + dist * 0.25));
      node.prevPos.sub(this._tmpDelta);
    }
  }

  applyRollbackSnap(center: THREE.Vector3, pullStrength = 0.45): void {
    for (const node of this.nodes.values()) {
      if (node.pinned) continue;
      this._tmpDelta.subVectors(center, node.pos).normalize().multiplyScalar(pullStrength);
      node.prevPos.sub(this._tmpDelta);
    }
  }

  step(dt: number, elapsed: number): void {
    const clampedDt = Math.min(0.033, Math.max(0.004, dt));
    const damping = 0.91;

    for (const node of this.nodes.values()) {
      if (node.pinned) {
        node.pos.copy(node.anchor);
        node.prevPos.copy(node.anchor);
        continue;
      }
      this._tmpVel.subVectors(node.pos, node.prevPos).multiplyScalar(damping);
      node.prevPos.copy(node.pos);

      // Gentle organic breathing + entropy micro-tremor
      const breathX = Math.sin(elapsed * 1.3 + node.anchor.y * 0.7) * 0.0022;
      const breathZ = Math.cos(elapsed * 1.1 + node.anchor.x * 0.7) * 0.0022;
      const jitter = node.entropyJitter * 0.012;
      const jx = jitter * Math.sin(elapsed * 13.7 + node.anchor.x * 5.0);
      const jy = jitter * Math.cos(elapsed * 11.3 + node.anchor.y * 5.0);

      // Spring toward anchor
      this._tmpDelta.subVectors(node.anchor, node.pos).multiplyScalar(node.anchorStrength);
      node.pos.add(this._tmpVel).add(this._tmpDelta);
      node.pos.x += (breathX + jx) * (clampedDt * 60);
      node.pos.y += jy * (clampedDt * 60);
      node.pos.z += breathZ * (clampedDt * 60);
    }

    // Distance constraints (2 iterations for stability)
    for (let iter = 0; iter < 2; iter += 1) {
      for (const spring of this.springs) {
        const na = this.nodes.get(spring.a);
        const nb = this.nodes.get(spring.b);
        if (!na || !nb) continue;
        this._tmpDelta.subVectors(nb.pos, na.pos);
        const len = this._tmpDelta.length();
        if (len < 1e-5) continue;
        const diff = ((len - spring.restLength) / len) * spring.stiffness * 0.5;
        this._tmpDelta.multiplyScalar(diff);
        if (!na.pinned) na.pos.add(this._tmpDelta);
        if (!nb.pinned) nb.pos.sub(this._tmpDelta);
      }
    }
  }
}
