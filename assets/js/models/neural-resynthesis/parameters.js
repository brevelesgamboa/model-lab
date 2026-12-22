import {
  BASELINE_DEFAULTS,
  clampNumber,
  normalizeBaselineParameters,
} from "./baseline.js";
export const RESYNTHESIS_DEFAULTS = Object.freeze({
  ...BASELINE_DEFAULTS,
  processingMode: "shader-baseline",
  strength: 0.55,
  steps: 4,
  seedMode: "fixed",
  seed: 42,
  rescueMode: "linear",
  toneAnchor: false,
});
const MODES = new Set(["shader-baseline", "vae-roundtrip", "full-denoise"]);
const SEED_MODES = new Set(["fixed", "per-pass-drift"]);
const RESCUE_MODES = new Set(["linear", "frequency"]);
const PRIORS = new Set([
  "balanced",
  "structure",
  "soft",
  "warm",
  "cool",
  "neutral",
  "weathered-natural",
  "micro-detail",
  "empty-prompt",
]);
// Neural fields must survive the deliberately narrow Shader Baseline contract.
export function normalizeResynthesisParameters(parameters = {}) {
  const seedRaw = clampNumber(parameters.seed, 0, 0xffffffff, 42);
  return {
    ...normalizeBaselineParameters(parameters),
    processingMode: MODES.has(parameters.processingMode)
      ? parameters.processingMode
      : "shader-baseline",
    priorPreset: PRIORS.has(parameters.priorPreset)
      ? parameters.priorPreset
      : "balanced",
    strength: clampNumber(parameters.strength, 0, 1, 0.55),
    steps: Math.round(clampNumber(parameters.steps, 1, 8, 4)),
    seedMode: SEED_MODES.has(parameters.seedMode)
      ? parameters.seedMode
      : "fixed",
    seed: Math.trunc(seedRaw) >>> 0,
    rescueMode: RESCUE_MODES.has(parameters.rescueMode)
      ? parameters.rescueMode
      : "linear",
    toneAnchor: parameters.toneAnchor === true,
  };
}
