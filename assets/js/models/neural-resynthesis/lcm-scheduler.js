// Diffusers v0.35.1 LCMScheduler equations and scaled_linear SD 1.5 betas.
export const NUM_TRAIN_TIMESTEPS = 1000;
export const ORIGINAL_INFERENCE_STEPS = 50;
export const BETA_START = 0.00085;
export const BETA_END = 0.012;
export const SIGMA_DATA = 0.5;
export const TIMESTEP_SCALING = 10.0;

let cachedAlphasCumprod = null;

export function buildAlphasCumprod({
  numTrainTimesteps = NUM_TRAIN_TIMESTEPS,
  betaStart = BETA_START,
  betaEnd = BETA_END,
} = {}) {
  if (
    numTrainTimesteps === NUM_TRAIN_TIMESTEPS &&
    betaStart === BETA_START &&
    betaEnd === BETA_END &&
    cachedAlphasCumprod
  )
    return cachedAlphasCumprod;
  const alphasCumprod = new Float64Array(numTrainTimesteps);
  const startRoot = Math.sqrt(betaStart);
  const endRoot = Math.sqrt(betaEnd);
  let product = 1;
  for (let i = 0; i < numTrainTimesteps; i++) {
    const t = numTrainTimesteps > 1 ? i / (numTrainTimesteps - 1) : 0;
    const beta = (startRoot + (endRoot - startRoot) * t) ** 2;
    product *= 1 - beta;
    alphasCumprod[i] = product;
  }
  if (
    numTrainTimesteps === NUM_TRAIN_TIMESTEPS &&
    betaStart === BETA_START &&
    betaEnd === BETA_END
  )
    cachedAlphasCumprod = alphasCumprod;
  return alphasCumprod;
}

// Reference: huggingface/diffusers v0.35.1, scheduling_lcm.py:387-398,448-455.
// https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/schedulers/scheduling_lcm.py
// The app budgets E = floor(requested steps * strength) UNet evaluations, retaining
// its zero-effective-step VAE bypass. For E > 0, this matches the reference call
// set_timesteps(num_inference_steps=E, strength=strength): shorten the ORIGINAL
// pool first, reverse it, then select floor(linspace(0, pool.length, E, false)).
// This wrapper is deliberately distinct from passing the unscaled UI step count
// to Diffusers. In particular, one requested step bypasses UNet below strength 1.
export function setLcmTimesteps(
  numInferenceSteps,
  {
    originalInferenceSteps = ORIGINAL_INFERENCE_STEPS,
    numTrainTimesteps = NUM_TRAIN_TIMESTEPS,
    strength = 1,
  } = {},
) {
  if (
    !Number.isInteger(numInferenceSteps) ||
    numInferenceSteps < 1 ||
    numInferenceSteps > 8
  )
    throw new RangeError("LCM steps must be an integer from 1 to 8.");
  if (
    !Number.isInteger(numTrainTimesteps) ||
    numTrainTimesteps < 1 ||
    !Number.isInteger(originalInferenceSteps) ||
    originalInferenceSteps < numInferenceSteps ||
    originalInferenceSteps > numTrainTimesteps
  )
    throw new RangeError(
      `originalInferenceSteps (${originalInferenceSteps}) must be an integer in [${numInferenceSteps}, ${numTrainTimesteps}].`,
    );
  const value = Number(strength);
  if (!Number.isFinite(value) || value < 0 || value > 1)
    throw new RangeError("LCM strength must be a finite number from 0 to 1.");

  const c = Math.floor(numTrainTimesteps / originalInferenceSteps);
  if (c < 1) throw new RangeError("Invalid LCM original inference step ratio.");
  const effectiveSteps = Math.floor(numInferenceSteps * value);
  const poolSize = Math.floor(originalInferenceSteps * value);
  const choose = (length, count) =>
    Array.from(
      { length: count },
      (_, i) => (length - Math.floor((i * length) / count)) * c - 1,
    );
  // Diagnostic full-strength schedule; actual timesteps are NOT its tail slice.
  const fullTimesteps =
    value === 0 ? [] : choose(originalInferenceSteps, numInferenceSteps);
  const timesteps = effectiveSteps ? choose(poolSize, effectiveSteps) : [];
  if (
    poolSize < effectiveSteps ||
    new Set(timesteps).size !== effectiveSteps ||
    timesteps.some(
      (t, i) =>
        !Number.isInteger(t) ||
        t < 0 ||
        t >= numTrainTimesteps ||
        (i > 0 && t >= timesteps[i - 1]),
    )
  )
    throw new RangeError("Generated LCM timesteps are invalid or duplicated.");
  return {
    fullTimesteps,
    timesteps,
    tStart: numInferenceSteps - effectiveSteps,
    initTimestep: effectiveSteps,
    effectiveSteps,
    bypass: effectiveSteps === 0,
    reason:
      value === 0
        ? "strength-zero"
        : effectiveSteps === 0
          ? "effective-steps-zero"
          : null,
  };
}

export function getBoundaryScalings(
  timestep,
  { sigmaData = SIGMA_DATA, timestepScaling = TIMESTEP_SCALING } = {},
) {
  if (!Number.isFinite(timestep) || timestep < 0)
    throw new RangeError("LCM timestep must be a nonnegative finite number.");
  const scaled = timestep * timestepScaling;
  const denomSq = scaled * scaled + sigmaData * sigmaData;
  return {
    cSkip: (sigmaData * sigmaData) / denomSq,
    cOut: scaled / Math.sqrt(denomSq),
  };
}

export function addNoise(latents, noise, alphaCumprod) {
  if (
    !(latents instanceof Float32Array) ||
    !(noise instanceof Float32Array) ||
    latents.length !== noise.length
  )
    throw new Error("Latents and noise must be equal-length Float32Arrays.");
  if (!Number.isFinite(alphaCumprod) || alphaCumprod <= 0 || alphaCumprod >= 1)
    throw new RangeError("alphaCumprod must lie strictly in (0, 1).");
  const sqrtAlpha = Math.sqrt(alphaCumprod);
  const sqrtOneMinus = Math.sqrt(1 - alphaCumprod);
  const output = new Float32Array(latents.length);
  for (let i = 0; i < latents.length; i++) {
    const value = sqrtAlpha * latents[i] + sqrtOneMinus * noise[i];
    if (!Number.isFinite(value))
      throw new Error("Nonfinite noisy latent value.");
    output[i] = value;
  }
  return output;
}

export function lcmStep({
  sample,
  noisePred,
  timestep,
  nextTimestep = null,
  noise = null,
  isLast = false,
  alphasCumprod = buildAlphasCumprod(),
}) {
  if (
    !(sample instanceof Float32Array) ||
    !(noisePred instanceof Float32Array) ||
    sample.length !== noisePred.length
  )
    throw new Error("Sample and noisePred must be equal-length Float32Arrays.");
  if (
    !Number.isInteger(timestep) ||
    timestep < 0 ||
    timestep >= alphasCumprod.length
  )
    throw new RangeError(`LCM timestep out of bounds: ${timestep}`);
  if (!isLast) {
    if (
      !Number.isInteger(nextTimestep) ||
      nextTimestep < 0 ||
      nextTimestep >= alphasCumprod.length
    )
      throw new RangeError(`LCM nextTimestep out of bounds: ${nextTimestep}`);
    if (!(noise instanceof Float32Array) || noise.length !== sample.length)
      throw new Error("Noise tensor is required for non-final LCM steps.");
  }

  const aT = alphasCumprod[timestep];
  const sqrtAT = Math.sqrt(aT);
  const sqrtOneMinusAT = Math.sqrt(1 - aT);
  const { cSkip, cOut } = getBoundaryScalings(timestep);
  const sqrtANext = isLast ? 1 : Math.sqrt(alphasCumprod[nextTimestep]);
  const sqrtOneMinusANext = isLast
    ? 0
    : Math.sqrt(1 - alphasCumprod[nextTimestep]);

  const output = new Float32Array(sample.length);
  for (let i = 0; i < sample.length; i++) {
    const x0 = (sample[i] - sqrtOneMinusAT * noisePred[i]) / sqrtAT;
    const denoised = cOut * x0 + cSkip * sample[i];
    const next = isLast
      ? denoised
      : sqrtANext * denoised + sqrtOneMinusANext * noise[i];
    if (!Number.isFinite(next))
      throw new Error("Nonfinite latent produced by LCM scheduler step.");
    output[i] = next;
  }
  return output;
}

export function resolvePassSeed(baseSeed, seedMode = "fixed", pass = 1) {
  const base = Number.isFinite(Number(baseSeed))
    ? Math.trunc(Number(baseSeed)) >>> 0
    : 42;
  if (seedMode === "per-pass-drift") {
    const offset = Math.max(0, Math.trunc(Number(pass) || 1) - 1);
    return (base + Math.imul(offset, 1009)) >>> 0;
  }
  return base;
}

export function createSeededRng(seed = 42) {
  let state = Math.trunc(Number(seed)) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function sampleGaussian(length, rng) {
  const output = new Float32Array(length);
  for (let i = 0; i < length; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const radius = Math.sqrt(-2 * Math.log(u1));
    const angle = 2 * Math.PI * u2;
    output[i] = radius * Math.cos(angle);
    if (i + 1 < length) output[i + 1] = radius * Math.sin(angle);
  }
  return output;
}
