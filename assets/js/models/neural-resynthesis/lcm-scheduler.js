// LCM scheduler implementing diffusers LCMScheduler discrete consistency
// sampling with the scaled_linear SD 1.5 beta schedule.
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

// Matches diffusers LCMScheduler:
//   c = num_train_timesteps // original_inference_steps
//   lcm_origin_timesteps = [i * c - 1 for i in range(1, original_inference_steps + 1)]
//   skipping_step = len(lcm_origin_timesteps) // num_inference_steps
//   timesteps = lcm_origin_timesteps[::-skipping_step][:num_inference_steps]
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
  if (c < 1)
    throw new RangeError("Invalid LCM original inference step ratio.");
  const skippingStep = Math.floor(originalInferenceSteps / numInferenceSteps);
  if (skippingStep < 1)
    throw new RangeError("Invalid LCM skipping step for requested steps.");

  if (value === 0) {
    return {
      fullTimesteps: [],
      timesteps: [],
      tStart: numInferenceSteps,
      initTimestep: 0,
      skippingStep,
      effectiveSteps: 0,
      bypass: true,
      reason: "strength-zero",
    };
  }

  const origin = new Array(originalInferenceSteps);
  for (let i = 0; i < originalInferenceSteps; i++) origin[i] = (i + 1) * c - 1;
  const fullTimesteps = [];
  for (
    let idx = origin.length - 1;
    idx >= 0 && fullTimesteps.length < numInferenceSteps;
    idx -= skippingStep
  )
    fullTimesteps.push(origin[idx]);

  if (
    fullTimesteps.length !== numInferenceSteps ||
    new Set(fullTimesteps).size !== fullTimesteps.length ||
    fullTimesteps.some((t, i) => i > 0 && t >= fullTimesteps[i - 1])
  )
    throw new RangeError("Generated LCM timesteps are invalid or duplicated.");

  const initTimestep = Math.min(
    Math.floor(numInferenceSteps * value),
    numInferenceSteps,
  );
  const tStart = Math.max(numInferenceSteps - initTimestep, 0);
  const timesteps = fullTimesteps.slice(tStart);
  if (!timesteps.length) {
    return {
      fullTimesteps,
      timesteps: [],
      tStart,
      initTimestep,
      skippingStep,
      effectiveSteps: 0,
      bypass: true,
      reason: "effective-steps-zero",
    };
  }
  return {
    fullTimesteps,
    timesteps,
    tStart,
    initTimestep,
    skippingStep,
    effectiveSteps: timesteps.length,
    bypass: false,
    reason: null,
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
  if (
    !Number.isFinite(alphaCumprod) ||
    alphaCumprod <= 0 ||
    alphaCumprod >= 1
  )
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
