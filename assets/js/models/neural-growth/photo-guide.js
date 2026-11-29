// CPU reference math and GPU passes for session-only Photo-Guided Growth.
export const PHOTO_ANCHOR_MAX_BLEND = 0.16;
export const PHOTO_GUIDE_INITIAL_ANCHOR = 0.24;
const clamp01 = (value) =>
  Number.isFinite(Number(value)) ? Math.max(0, Math.min(1, Number(value))) : 0;
const luminance = (rgb) => rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;

export function photoAnchorBlend(value) {
  const amount = clamp01(value);
  return PHOTO_ANCHOR_MAX_BLEND * amount * amount * (3 - 2 * amount);
}

export function blendPhotoAnchor(rgb, guide, amount, mode = "color") {
  const blend = photoAnchorBlend(amount);
  if (blend === 0) return [...rgb];
  const offset = luminance(guide) - luminance(rgb);
  return rgb.map((channel, index) => {
    const target =
      mode === "luminance" ? clamp01(channel + offset) : clamp01(guide[index]);
    return channel + (target - channel) * blend;
  });
}

export function contourFromTensor(jxx, jyy, jxy, strength = 1) {
  const energy = jxx + jyy;
  if (![jxx, jyy, jxy].every(Number.isFinite) || energy <= 1e-6)
    return { angle: 0, coherence: 0, weight: 0 };
  const coherence = clamp01(Math.hypot(jxx - jyy, 2 * jxy) / energy);
  const confidence = clamp01((energy - 0.00001) / (0.002 - 0.00001));
  return {
    angle: 0.5 * Math.atan2(2 * jxy, jxx - jyy) + Math.PI / 2,
    coherence,
    weight:
      clamp01(strength) *
      coherence *
      confidence *
      confidence *
      (3 - 2 * confidence),
  };
}

// Reference oracle for the shader: smooth squared Sobel gradients, rather than
// signed gradients, so both sides of a thin line reinforce its tangent.
export function photoContourAt(sample, x, y, strength = 1) {
  let jxx = 0,
    jyy = 0,
    jxy = 0;
  const gaussian = [1, 2, 1];
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      let ix = 0,
        iy = 0;
      for (let k = -1; k <= 1; k++) {
        ix +=
          (gaussian[k + 1] *
            (sample(x + dx + 1, y + dy + k) - sample(x + dx - 1, y + dy + k))) /
          8;
        iy +=
          (gaussian[k + 1] *
            (sample(x + dx + k, y + dy + 1) - sample(x + dx + k, y + dy - 1))) /
          8;
      }
      const weight = (gaussian[dx + 1] * gaussian[dy + 1]) / 16;
      jxx += ix * ix * weight;
      jyy += iy * iy * weight;
      jxy += ix * iy * weight;
    }
  }
  return contourFromTensor(jxx, jyy, jxy, strength);
}

export function photoSourceSize(source) {
  const width = Number(
    source?.naturalWidth || source?.videoWidth || source?.width,
  );
  const height = Number(
    source?.naturalHeight || source?.videoHeight || source?.height,
  );
  if (![width, height].every((value) => Number.isFinite(value) && value > 0))
    throw new Error("Photo Guide needs a decoded image with valid dimensions.");
  return { width, height };
}

export function drawPhotoCover(canvas, source) {
  const { width, height } = photoSourceSize(source);
  const scale = Math.max(canvas.width / width, canvas.height / height);
  const sw = canvas.width / scale,
    sh = canvas.height / scale;
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) throw new Error("Could not prepare the Photo Guide image.");
  context.fillStyle = "#000";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(
    source,
    (width - sw) / 2,
    (height - sh) / 2,
    sw,
    sh,
    0,
    0,
    canvas.width,
    canvas.height,
  );
}

export const PHOTO_SEED_GLSL = `
uniform sampler2D u_guideTex;
uniform float u_seedNoiseStd;
uniform int u_stepSeed;
vec4 seedNoise(ivec2 p, int group) {
  uint h = uint(p.x * 374761393 + p.y * 668265263 + group * 381201580 + u_stepSeed);
  h = (h ^ (h >> 13u)) * 1274126177u;
  uint h2 = h * 1597334673u + 3812015801u;
  return (vec4(float(h & 255u), float((h >> 8u) & 255u), float((h >> 16u) & 255u), float((h2 >> 8u) & 255u)) / 127.5 - 1.0) * u_seedNoiseStd * 1.7320508;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int group = p.x / u_size;
  ivec2 xy = ivec2(p.x % u_size, p.y);
  vec4 state = seedNoise(xy, group);
  if (group == 0) state.rgb = texelFetch(u_guideTex, xy, 0).rgb * 2.0 - 1.0;
  out_color = encodeState(state);
}
`;

export const PHOTO_CONTOURS_GLSL = `
uniform sampler2D u_guideTex;
uniform sampler2D u_manualOrientation;
uniform float u_contourStrength;
float photoLuma(ivec2 p) {
  return dot(texelFetch(u_guideTex, clamp(p, ivec2(0), ivec2(u_size - 1)), 0).rgb, vec3(0.2126, 0.7152, 0.0722));
}
vec2 photoGradient(ivec2 p) {
  vec2 result = vec2(0.0);
  for (int k = -1; k <= 1; k++) {
    float weight = k == 0 ? 2.0 : 1.0;
    result.x += weight * (photoLuma(p + ivec2(1, k)) - photoLuma(p + ivec2(-1, k))) / 8.0;
    result.y += weight * (photoLuma(p + ivec2(k, 1)) - photoLuma(p + ivec2(k, -1))) / 8.0;
  }
  return result;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 manual = texelFetch(u_manualOrientation, p, 0);
  if (u_contourStrength <= 0.0) { out_color = manual; return; }
  vec3 tensor = vec3(0.0);
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 gradient = photoGradient(p + ivec2(x, y));
      float weight = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0) / 16.0;
      tensor += vec3(gradient.x * gradient.x, gradient.y * gradient.y, gradient.x * gradient.y) * weight;
    }
  }
  float energy = tensor.x + tensor.y;
  if (energy <= 1e-6) { out_color = manual; return; }
  float coherence = clamp(length(vec2(tensor.x - tensor.y, 2.0 * tensor.z)) / energy, 0.0, 1.0);
  float strength = u_contourStrength * coherence * smoothstep(0.00001, 0.002, energy);
  if (strength <= 0.0) { out_color = manual; return; }
  // atan(0, 0) is undefined on some GPUs; isotropic regions have no flow.
  if (coherence <= 1e-5) { out_color = manual; return; }
  float angle = 0.5 * atan(2.0 * tensor.z, tensor.x - tensor.y) + GEOMETRY_PI * 0.5;
  if (manual.b > 0.05) {
    angle = circularMix(angle, directionAngle(manual.rg * 2.0 - 1.0, angle), manual.b);
    strength = manual.b + strength * (1.0 - manual.b);
  }
  out_color = vec4(angleDirection(angle) * 0.5 + 0.5, strength, 1.0);
}
`;

export const PHOTO_ANCHOR_GLSL = `
  if (group == 0 && u_hasGuide == 1 && u_photoAnchor > 0.0) {
    vec3 guide = texelFetch(u_guideTex, xy, 0).rgb;
    if (u_photoAnchorMode == 1) {
      vec3 current = targetState.rgb * 0.5 + 0.5;
      float shading = dot(guide - current, vec3(0.2126, 0.7152, 0.0722));
      guide = clamp(current + vec3(shading), 0.0, 1.0);
    }
    targetState.rgb = mix(targetState.rgb, guide * 2.0 - 1.0, u_photoAnchor);
  }
`;
