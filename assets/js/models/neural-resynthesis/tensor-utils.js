// IEEE-754 conversions use bits, including round-to-nearest/ties-to-even.
const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
export function float32ToFloat16(value) {
  f32[0] = value;
  const bits = u32[0],
    sign = (bits >>> 16) & 0x8000;
  let exponent = ((bits >>> 23) & 255) - 127 + 15;
  const mantissa = bits & 0x7fffff;
  if (((bits >>> 23) & 255) === 255)
    return sign | 0x7c00 | (mantissa ? 0x200 : 0);
  if (exponent >= 31) return sign | 0x7c00;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    const full = mantissa | 0x800000,
      shift = 14 - exponent;
    let rounded = full >>> shift;
    const remainder = full & ((1 << shift) - 1),
      midpoint = 1 << (shift - 1);
    if (remainder > midpoint || (remainder === midpoint && rounded & 1))
      rounded++;
    return sign | rounded;
  }
  let rounded = mantissa >>> 13;
  const remainder = mantissa & 0x1fff;
  if (remainder > 0x1000 || (remainder === 0x1000 && rounded & 1)) {
    rounded++;
    if (rounded === 0x400) {
      rounded = 0;
      exponent++;
    }
  }
  return sign | (exponent << 10) | rounded;
}
export function float16ToFloat32(bits) {
  const sign = bits & 0x8000 ? -1 : 1,
    exponent = (bits >>> 10) & 31,
    mantissa = bits & 1023;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
}
export function toFloat32(data, dtype) {
  if (dtype === "float32" && data instanceof Float32Array) return data;
  if (dtype === "float16" && data instanceof Uint16Array)
    return Float32Array.from(data, float16ToFloat32);
  throw new Error(`Unsupported neural tensor storage: ${dtype}`);
}
export function toTensorData(data, dtype) {
  if (dtype === "float32") return data;
  if (dtype === "float16") return Uint16Array.from(data, float32ToFloat16);
  throw new Error(`Unsupported neural tensor dtype: ${dtype}`);
}
export function resolveFit(width, height, size = 512) {
  if (![width, height, size].every((v) => Number.isInteger(v) && v > 0))
    throw new Error("Fit dimensions must be positive integers.");
  const scale = Math.min(size / width, size / height),
    fitWidth = Math.max(1, Math.round(width * scale)),
    fitHeight = Math.max(1, Math.round(height * scale));
  return {
    width,
    height,
    size,
    fitWidth,
    fitHeight,
    x: Math.floor((size - fitWidth) / 2),
    y: Math.floor((size - fitHeight) / 2),
  };
}
export function rgbaToNchw(rgba, width, height) {
  const pixels = width * height;
  if (rgba.length !== pixels * 4) throw new Error("Invalid RGBA buffer.");
  const data = new Float32Array(pixels * 3);
  for (let i = 0; i < pixels; i++)
    for (let c = 0; c < 3; c++)
      data[c * pixels + i] = rgba[i * 4 + c] / 127.5 - 1;
  return data;
}
export function nchwToRgba(data, width, height) {
  const pixels = width * height;
  if (data.length !== pixels * 3)
    throw new Error("Invalid decoded image tensor.");
  const rgba = new Uint8ClampedArray(pixels * 4);
  for (let i = 0; i < pixels; i++) {
    for (let c = 0; c < 3; c++) {
      const value = data[c * pixels + i];
      if (!Number.isFinite(value))
        throw new Error("Nonfinite decoded image tensor.");
      rgba[i * 4 + c] = (value + 1) * 127.5;
    }
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}
// Encoder moments concatenate posterior mean/log-variance along channels.
// Round-Trip deliberately uses the mean rather than random posterior sampling.
export function posteriorMean(data, dims, representation) {
  if (dims.join(",") === "1,4,64,64" && representation === "posterior-mean")
    return data.slice();
  if (dims.join(",") === "1,8,64,64" && representation === "moments")
    return data.slice(0, 4 * 64 * 64);
  throw new Error(
    "Encoder must expose deterministic posterior mean or moments.",
  );
}
export function mapLatentScaling(data, encoderScaling, decoderScaling) {
  const factor = encoderScaling.factor;
  if (
    factor !== 0.18215 ||
    decoderScaling.factor !== factor ||
    !["raw", "scaled"].includes(encoderScaling.output) ||
    !["raw", "scaled"].includes(decoderScaling.input)
  )
    throw new Error("Explicit SD 1.5 latent scaling ownership is required.");
  const multiplier =
    encoderScaling.output === decoderScaling.input
      ? 1
      : encoderScaling.output === "raw"
        ? factor
        : 1 / factor;
  return Float32Array.from(data, (v) => {
    if (!Number.isFinite(v)) throw new Error("Nonfinite latent tensor.");
    return v * multiplier;
  });
}
