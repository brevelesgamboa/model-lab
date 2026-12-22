import { BASELINE_DEFAULTS, normalizeBaselineParameters } from "./baseline.js";
export const RESYNTHESIS_DEFAULTS = Object.freeze({
  ...BASELINE_DEFAULTS,
  processingMode: "shader-baseline",
});
const MODES = new Set(["shader-baseline", "vae-roundtrip", "full-denoise"]);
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
  return {
    ...normalizeBaselineParameters(parameters),
    processingMode: MODES.has(parameters.processingMode)
      ? parameters.processingMode
      : "shader-baseline",
    priorPreset: PRIORS.has(parameters.priorPreset)
      ? parameters.priorPreset
      : "balanced",
  };
}
