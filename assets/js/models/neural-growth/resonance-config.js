/*
 * SPDX-License-Identifier: Apache-2.0
 * Neural Growth Temporal / Resonance Configuration
 */

const clampRange = (value, min, max, fallback = 0.0) =>
  Number.isFinite(Number(value))
    ? Math.max(min, Math.min(max, Number(value)))
    : fallback;

export class ResonanceConfig {
  constructor({
    enabled = false,
    stateInertia = 0.0,
    phaseSwirl = 0.0,
    angleWave = 0.0,
    angleWaveFreq = 2.0,
    perceptionDrift = 0.0,
    perceptionPhase = 0.0,
    harmonicWarp = 0.0,
    coherentNoise = 0.0,
  } = {}) {
    this.enabled = Boolean(enabled);
    this.stateInertia = clampRange(stateInertia, 0.0, 0.95);
    this.phaseSwirl = clampRange(phaseSwirl, -0.12, 0.12);
    this.angleWave = clampRange(angleWave, 0.0, 1.2);
    this.angleWaveFreq = Math.max(1, Math.min(6, Math.round(Number(angleWaveFreq) || 2)));
    this.perceptionDrift = clampRange(perceptionDrift, -0.2, 0.2);
    this.perceptionPhase = Number.isFinite(Number(perceptionPhase))
      ? Number(perceptionPhase)
      : 0.0;
    this.harmonicWarp = clampRange(harmonicWarp, 0.0, 1.0);
    this.coherentNoise = clampRange(coherentNoise, 0.0, 0.35);
  }

  toUniforms(stepCount = 0) {
    if (!this.enabled) {
      return {
        resonanceActive: 0,
        stateInertia: 0.0,
        phaseSwirl: 0.0,
        angleWave: 0.0,
        angleWaveFreq: this.angleWaveFreq,
        perceptionPhase: 0.0,
        harmonicWarp: 0.0,
        warpFrequency: 1.5,
        coherentNoise: 0.0,
        stepSeed: 0,
      };
    }
    const warpFrequency = 1.5 + (Math.PI * 2 - 1.5) * this.harmonicWarp;
    return {
      resonanceActive: 1,
      stateInertia: this.stateInertia,
      phaseSwirl: this.phaseSwirl,
      angleWave: this.angleWave,
      angleWaveFreq: this.angleWaveFreq,
      perceptionPhase: this.perceptionPhase + this.perceptionDrift * stepCount,
      harmonicWarp: this.harmonicWarp,
      warpFrequency,
      coherentNoise: this.coherentNoise,
      stepSeed: (stepCount * 1664525 + 1013904223) >>> 0,
    };
  }
}

export const RESONANCE_PRESETS = Object.freeze({
  off: Object.freeze({
    enabled: false,
    stateInertia: 0.0,
    phaseSwirl: 0.0,
    angleWave: 0.0,
    perceptionDrift: 0.0,
    harmonicWarp: 0.0,
    coherentNoise: 0.0,
  }),
  breathing: Object.freeze({
    enabled: true,
    stateInertia: 0.35,
    phaseSwirl: 0.025,
    angleWave: 0.18,
    perceptionDrift: 0.0,
    harmonicWarp: 0.0,
    coherentNoise: 0.015,
  }),
  liquid_drift: Object.freeze({
    enabled: true,
    stateInertia: 0.25,
    phaseSwirl: 0.015,
    angleWave: 0.65,
    perceptionDrift: 0.01,
    harmonicWarp: 0.0,
    coherentNoise: 0.03,
  }),
  harmonic_pulse: Object.freeze({
    enabled: true,
    stateInertia: 0.15,
    phaseSwirl: 0.04,
    angleWave: 0.25,
    perceptionDrift: 0.0,
    harmonicWarp: 0.18,
    coherentNoise: 0.01,
  }),
  bio_storm: Object.freeze({
    enabled: true,
    stateInertia: 0.1,
    phaseSwirl: 0.06,
    angleWave: 0.85,
    perceptionDrift: -0.015,
    harmonicWarp: 0.12,
    coherentNoise: 0.08,
  }),
  crystalline: Object.freeze({
    enabled: true,
    stateInertia: 0.55,
    phaseSwirl: -0.03,
    angleWave: 0.12,
    perceptionDrift: 0.02,
    harmonicWarp: 0.22,
    coherentNoise: 0.0,
  }),
});
