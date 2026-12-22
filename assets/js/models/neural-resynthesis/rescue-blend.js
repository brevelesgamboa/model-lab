// Pure-JS frequency-separated rescue blending and optional per-channel tone anchoring.
// Zero external dependencies and no extra WebGL context contention.

export function computeFrequencyRadius(width, height) {
  return Math.max(4, Math.round(Math.min(width, height) * 0.015));
}

function clampByte(value) {
  if (value <= 0) return 0;
  if (value >= 255) return 255;
  return Math.round(value);
}

function rgbaToRgbFloat(rgba, pixelCount) {
  const rgb = new Float32Array(pixelCount * 3);
  for (let p = 0; p < pixelCount; p++) {
    const src = p * 4;
    const dst = p * 3;
    rgb[dst] = rgba[src];
    rgb[dst + 1] = rgba[src + 1];
    rgb[dst + 2] = rgba[src + 2];
  }
  return rgb;
}

/**
 * Per-channel RGB mean/std transfer from original working crop O to generated frame G.
 * Skips scaling on flat channels where stdG < 1e-3, clamps stdO / stdG to [0.5, 2.0],
 * and clamps output channel values to [0, 255].
 */
export function applyToneAnchor(genRgb, origRgb, pixelCount) {
  const out = new Float32Array(pixelCount * 3);
  const sumG = [0, 0, 0];
  const sumO = [0, 0, 0];
  for (let i = 0; i < pixelCount * 3; i += 3) {
    sumG[0] += genRgb[i];
    sumG[1] += genRgb[i + 1];
    sumG[2] += genRgb[i + 2];
    sumO[0] += origRgb[i];
    sumO[1] += origRgb[i + 1];
    sumO[2] += origRgb[i + 2];
  }
  const meanG = [sumG[0] / pixelCount, sumG[1] / pixelCount, sumG[2] / pixelCount];
  const meanO = [sumO[0] / pixelCount, sumO[1] / pixelCount, sumO[2] / pixelCount];

  const varG = [0, 0, 0];
  const varO = [0, 0, 0];
  for (let i = 0; i < pixelCount * 3; i += 3) {
    for (let c = 0; c < 3; c++) {
      const dg = genRgb[i + c] - meanG[c];
      const doVal = origRgb[i + c] - meanO[c];
      varG[c] += dg * dg;
      varO[c] += doVal * doVal;
    }
  }

  const scale = [1, 1, 1];
  for (let c = 0; c < 3; c++) {
    const stdG = Math.sqrt(varG[c] / pixelCount);
    if (stdG < 1e-3) {
      scale[c] = 1;
      continue;
    }
    const stdO = Math.sqrt(varO[c] / pixelCount);
    scale[c] = Math.min(2.0, Math.max(0.5, stdO / stdG));
  }

  for (let i = 0; i < pixelCount * 3; i += 3) {
    for (let c = 0; c < 3; c++) {
      const value = (genRgb[i + c] - meanG[c]) * scale[c] + meanO[c];
      out[i + c] = value <= 0 ? 0 : value >= 255 ? 255 : value;
    }
  }
  return out;
}

/**
 * Edge-clamped separable 3-pass box blur over interleaved RGB Float32Array.
 * Running-sum sliding windows keep cost O(width * height) regardless of radius.
 */
export function boxBlurRgb3Pass(input, width, height, radius) {
  const r = Math.max(0, Math.trunc(radius));
  if (r === 0) return Float32Array.from(input);

  let src = Float32Array.from(input);
  const dst = new Float32Array(width * height * 3);
  const inv = 1 / (r * 2 + 1);
  const maxX = width - 1;
  const maxY = height - 1;
  const stride = width * 3;

  for (let pass = 0; pass < 3; pass++) {
    // Horizontal pass: src -> dst
    for (let y = 0; y < height; y++) {
      const rowBase = y * stride;
      let sum0 = 0;
      let sum1 = 0;
      let sum2 = 0;
      for (let k = -r; k <= r; k++) {
        const cx = k < 0 ? 0 : k > maxX ? maxX : k;
        const idx = rowBase + cx * 3;
        sum0 += src[idx];
        sum1 += src[idx + 1];
        sum2 += src[idx + 2];
      }
      for (let x = 0; x < width; x++) {
        const outIdx = rowBase + x * 3;
        dst[outIdx] = sum0 * inv;
        dst[outIdx + 1] = sum1 * inv;
        dst[outIdx + 2] = sum2 * inv;
        const remX = x - r < 0 ? 0 : x - r;
        const addX = x + r + 1 > maxX ? maxX : x + r + 1;
        const remIdx = rowBase + remX * 3;
        const addIdx = rowBase + addX * 3;
        sum0 += src[addIdx] - src[remIdx];
        sum1 += src[addIdx + 1] - src[remIdx + 1];
        sum2 += src[addIdx + 2] - src[remIdx + 2];
      }
    }

    // Vertical pass: dst -> src
    for (let x = 0; x < width; x++) {
      const colBase = x * 3;
      let sum0 = 0;
      let sum1 = 0;
      let sum2 = 0;
      for (let k = -r; k <= r; k++) {
        const cy = k < 0 ? 0 : k > maxY ? maxY : k;
        const idx = cy * stride + colBase;
        sum0 += dst[idx];
        sum1 += dst[idx + 1];
        sum2 += dst[idx + 2];
      }
      for (let y = 0; y < height; y++) {
        const outIdx = y * stride + colBase;
        src[outIdx] = sum0 * inv;
        src[outIdx + 1] = sum1 * inv;
        src[outIdx + 2] = sum2 * inv;
        const remY = y - r < 0 ? 0 : y - r;
        const addY = y + r + 1 > maxY ? maxY : y + r + 1;
        const remIdx = remY * stride + colBase;
        const addIdx = addY * stride + colBase;
        sum0 += dst[addIdx] - dst[remIdx];
        sum1 += dst[addIdx + 1] - dst[remIdx + 1];
        sum2 += dst[addIdx + 2] - dst[remIdx + 2];
      }
    }
  }
  return src;
}

/**
 * Blends generated RGBA pixels with the original working crop RGBA pixels.
 * When originalRescue === 0 && !toneAnchor, returns generated unchanged (zero blur/drift).
 */
export function applyRescueBlend(
  generated,
  original,
  width,
  height,
  { originalRescue = 25, rescueMode = "linear", toneAnchor = false } = {},
) {
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width <= 0 ||
    height <= 0
  )
    throw new RangeError("Rescue blend requires positive integer dimensions.");
  const pixelCount = width * height;
  const expectedLength = pixelCount * 4;
  if (
    !generated ||
    !original ||
    generated.length !== expectedLength ||
    original.length !== expectedLength
  )
    throw new RangeError("Rescue blend RGBA buffers must match width × height × 4.");

  const rescue = Math.min(100, Math.max(0, Number(originalRescue ?? 25)));
  const useToneAnchor = toneAnchor === true;
  if (rescue === 0 && !useToneAnchor) return generated;

  const w = rescue / 100;
  const mode = rescueMode === "frequency" ? "frequency" : "linear";
  const out = new Uint8ClampedArray(expectedLength);

  if (!useToneAnchor && mode === "linear") {
    for (let i = 0; i < expectedLength; i += 4) {
      out[i] = generated[i] * (1 - w) + original[i] * w;
      out[i + 1] = generated[i + 1] * (1 - w) + original[i + 1] * w;
      out[i + 2] = generated[i + 2] * (1 - w) + original[i + 2] * w;
      out[i + 3] = generated[i + 3];
    }
    return out;
  }

  let genRgb = rgbaToRgbFloat(generated, pixelCount);
  const origRgb = rgbaToRgbFloat(original, pixelCount);
  if (useToneAnchor) genRgb = applyToneAnchor(genRgb, origRgb, pixelCount);

  if (mode === "linear" || w === 0) {
    for (let p = 0; p < pixelCount; p++) {
      const i = p * 4;
      const j = p * 3;
      out[i] = genRgb[j] * (1 - w) + origRgb[j] * w;
      out[i + 1] = genRgb[j + 1] * (1 - w) + origRgb[j + 1] * w;
      out[i + 2] = genRgb[j + 2] * (1 - w) + origRgb[j + 2] * w;
      out[i + 3] = generated[i + 3];
    }
    return out;
  }

  const radius = computeFrequencyRadius(width, height);
  const gLow = boxBlurRgb3Pass(genRgb, width, height, radius);
  const oLow = boxBlurRgb3Pass(origRgb, width, height, radius);
  const invW = 1 - w;
  for (let p = 0; p < pixelCount; p++) {
    const i = p * 4;
    const j = p * 3;
    const gHigh0 = genRgb[j] - gLow[j];
    const gHigh1 = genRgb[j + 1] - gLow[j + 1];
    const gHigh2 = genRgb[j + 2] - gLow[j + 2];
    out[i] = clampByte(invW * gLow[j] + w * oLow[j] + gHigh0);
    out[i + 1] = clampByte(invW * gLow[j + 1] + w * oLow[j + 1] + gHigh1);
    out[i + 2] = clampByte(invW * gLow[j + 2] + w * oLow[j + 2] + gHigh2);
    out[i + 3] = generated[i + 3];
  }
  return out;
}
