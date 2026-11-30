export const BRUSH_PATTERNS = Object.freeze([
  { value: "soft", label: "Soft Circle" },
  { value: "solid", label: "Solid Circle" },
  { value: "ring", label: "Ring" },
  { value: "ripples", label: "Concentric Ripples" },
  { value: "dots", label: "Dot Grid" },
  { value: "hatch", label: "Stripes / Hatch" },
]);

export const patternCode = (pattern) => Math.max(0, BRUSH_PATTERNS.findIndex(({ value }) => value === pattern));
export const hasPatternScale = (pattern) => ["ripples", "dots", "hatch"].includes(pattern);
export const shouldSeedDormantBrush = (mode) => !["erase", "rewind"].includes(mode);
export const normalizePatternScale = (scale) => Number.isFinite(Number(scale)) ? Math.max(1, Math.min(12, Number(scale))) : 4;

const smooth = (a, b, x) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const fract = (x) => x - Math.floor(x);

// CPU counterpart of BRUSH_COVERAGE_GLSL, also used by the coarse recovery mask.
export function brushCoverage(x, y, cx, cy, radius, size, pattern = "soft", scale = 4) {
  const torus = (d) => d - Math.floor(d / size + 0.5) * size;
  const r = Math.hypot(torus(x - cx), torus(y - cy)) / radius;
  if (r > 1) return 0;
  const code = patternCode(pattern);
  scale = normalizePatternScale(scale);
  if (code === 1) return 1;
  if (code === 2) return 1 - smooth(0.09, 0.17, Math.abs(r - 0.72));
  const envelope = 1 - smooth(0.35, 1, r);
  if (code === 3) return envelope * (1 - smooth(0.12, 0.25, Math.abs(fract(r * scale) - 0.5)));
  // Keep at least four cells per period to avoid an empty aliased pattern at
  // small brush sizes. Integer repeats preserve the field's toroidal seam.
  const repeats = Math.max(1, Math.min(Math.floor(size / 4), Math.floor(size * scale / (radius * 2) + 0.5)));
  const px = x * repeats / size, py = y * repeats / size;
  if (code === 4) return envelope * (1 - smooth(0.22, 0.32, Math.hypot(fract(px) - 0.5, fract(py) - 0.5)));
  if (code === 5) {
    const d = Math.min(Math.abs(fract(px + py) - 0.5), Math.abs(fract(px - py) - 0.5));
    return envelope * (1 - smooth(0.08, 0.16, d));
  }
  return envelope;
}

export const BRUSH_COVERAGE_GLSL = `
uniform int u_brushPattern;
uniform float u_patternScale;
vec2 brushDelta(ivec2 xy, ivec2 center) {
  vec2 d = vec2(xy - center);
  return d - floor(d / float(u_size) + 0.5) * float(u_size);
}
float brushCoverage(ivec2 xy, ivec2 center, float radius) {
  float r = length(brushDelta(xy, center)) / radius;
  if (r > 1.0) return 0.0;
  if (u_brushPattern == 1) return 1.0;
  if (u_brushPattern == 2) return 1.0 - smoothstep(0.09, 0.17, abs(r - 0.72));
  float envelope = 1.0 - smoothstep(0.35, 1.0, r);
  float scale = clamp(u_patternScale, 1.0, 12.0);
  if (u_brushPattern == 3) return envelope * (1.0 - smoothstep(0.12, 0.25, abs(fract(r * scale) - 0.5)));
  float repeats = max(1.0, min(floor(float(u_size) / 4.0), floor(float(u_size) * scale / (radius * 2.0) + 0.5)));
  vec2 p = vec2(xy) * repeats / float(u_size);
  if (u_brushPattern == 4) return envelope * (1.0 - smoothstep(0.22, 0.32, length(fract(p) - 0.5)));
  if (u_brushPattern == 5) {
    float d = min(abs(fract(p.x + p.y) - 0.5), abs(fract(p.x - p.y) - 0.5));
    return envelope * (1.0 - smoothstep(0.08, 0.16, d));
  }
  return envelope;
}
// Every Erase stage uses this exact support, including binary barrier clearing.
bool brushTouches(float coverage) { return coverage >= 0.001; }
`;
