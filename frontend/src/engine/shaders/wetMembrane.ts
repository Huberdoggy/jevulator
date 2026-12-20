import * as THREE from 'three';

export interface WetShaderUniforms {
  uTime: { value: number };
  uPulse: { value: number };
  uEntropy: { value: number };
  uAccentColor: { value: THREE.Color };
}

/**
 * Extends a Three.js MeshPhysicalMaterial with wet bio-membrane vertex ripples
 * and dynamic bioluminescent Fresnel + pulse energy in the fragment shader.
 */
export function enhanceWetPhysicalMaterial(
  material: THREE.MeshPhysicalMaterial,
  uniforms: WetShaderUniforms,
  rippleAmp = 0.035,
): void {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = uniforms.uTime;
    shader.uniforms.uPulse = uniforms.uPulse;
    shader.uniforms.uEntropy = uniforms.uEntropy;
    shader.uniforms.uAccentColor = uniforms.uAccentColor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform float uPulse;
        uniform float uEntropy;
        varying vec3 vWetWorldPos;
        varying float vBioWave;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        float bioWave = sin(position.x * 3.1 + uTime * 1.45) *
                        cos(position.y * 2.7 - uTime * 1.1) *
                        sin(position.z * 3.3 + uTime * 0.9);
        float amp = ${rippleAmp.toFixed(4)} * (1.0 + uPulse * 0.9 + uEntropy * 0.45);
        transformed += normal * (bioWave * amp);
        vBioWave = bioWave;`,
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vWetWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform float uPulse;
        uniform vec3 uAccentColor;
        varying vec3 vWetWorldPos;
        varying float vBioWave;`,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        vec3 viewDirW = normalize(cameraPosition - vWetWorldPos);
        float fresnel = pow(1.0 - clamp(abs(dot(normalize(vNormal), viewDirW)), 0.0, 1.0), 3.0);
        float travelingBand = 0.5 + 0.5 * sin(vWetWorldPos.y * 2.6 - uTime * 3.2);
        float bioGlow = (0.14 + 0.65 * uPulse) * pow(travelingBand, 2.2) * (0.35 + 0.65 * fresnel);
        totalEmissiveRadiance += uAccentColor * (bioGlow + fresnel * 0.22 + max(0.0, vBioWave) * 0.14 * uPulse);`,
      );
  };
  material.customProgramCacheKey = () => `wet_membrane_${rippleAmp.toFixed(4)}`;
}

/**
 * Custom GLSL shader for synaptic filaments carrying traveling action-potential packets.
 */
export function createPulseFilamentMaterial(
  baseColor: THREE.Color,
  pulseColor: THREE.Color,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uActivity: { value: 0.25 },
      uBaseColor: { value: baseColor.clone() },
      uPulseColor: { value: pulseColor.clone() },
      uOpacity: { value: 0.78 },
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      void main() {
        vUv = uv;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mv.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uActivity;
      uniform vec3 uBaseColor;
      uniform vec3 uPulseColor;
      uniform float uOpacity;
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewPos;

      void main() {
        vec3 vdir = normalize(vViewPos);
        float rim = 1.0 - abs(dot(normalize(vNormalView), vdir));
        float core = 1.0 - smoothstep(0.0, 0.92, rim);
        float packet1 = exp(-pow(fract(vUv.x * 1.0 - uTime * (0.45 + uActivity * 1.4)) - 0.5, 2.0) * 48.0);
        float packet2 = exp(-pow(fract(vUv.x * 1.0 - uTime * 0.7 + 0.35) - 0.5, 2.0) * 64.0);
        float pulse = (packet1 + 0.6 * packet2) * (0.3 + uActivity * 1.5);
        vec3 col = mix(uBaseColor, uPulseColor, clamp(pulse + core * 0.35, 0.0, 1.0));
        float alpha = clamp((0.28 + core * 0.42 + pulse * 0.8) * uOpacity, 0.0, 1.0);
        gl_FragColor = vec4(col * (0.75 + pulse * 1.35), alpha);
      }
    `,
  });
}

/**
 * Volumetric fresnel aura shell for the Checkpoint State Nucleus.
 */
export function createNucleusAuraMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.BackSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uCharge: { value: 0.4 },
      uColorA: { value: new THREE.Color('#14b8a6') },
      uColorB: { value: new THREE.Color('#f59e0b') },
    },
    vertexShader: `
      varying vec3 vNormalV;
      varying vec3 vViewDir;
      varying vec3 vLocal;
      void main() {
        vLocal = position;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vViewDir = normalize(-mv.xyz);
        vNormalV = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uCharge;
      uniform vec3 uColorA;
      uniform vec3 uColorB;
      varying vec3 vNormalV;
      varying vec3 vViewDir;
      varying vec3 vLocal;

      void main() {
        float fresnel = pow(clamp(1.0 - abs(dot(normalize(vNormalV), normalize(vViewDir))), 0.0, 1.0), 2.2);
        float swirl = 0.5 + 0.5 * sin(vLocal.y * 4.5 + uTime * 2.1 + vLocal.x * 3.2);
        vec3 col = mix(uColorA, uColorB, swirl * (0.35 + 0.55 * uCharge));
        float alpha = fresnel * (0.28 + 0.65 * uCharge);
        gl_FragColor = vec4(col * (1.1 + uCharge * 0.8), alpha);
      }
    `,
  });
}
