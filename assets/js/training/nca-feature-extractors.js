import { createRandom } from "../models/neural-growth/reference.js";

export const MOBILENET_CDN_URL =
  "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_1.0_224/model.json";
export const MOBILENET_CACHE_URL =
  "indexeddb://latent-field-mobilenet-features-v1";
export const MOBILENET_TAP_LAYERS = Object.freeze([
  "conv1_relu",
  "conv_pw_1_relu",
  "conv_pw_3_relu",
  "conv_pw_5_relu",
]);
export const MOBILENET_PAD_SIZE = 16;
export const DEFAULT_MACRO_STRUCTURE_WEIGHT = 0.5;

const ENGINE_ALIASES = Object.freeze({
  "pyramid-ot": "pyramid-patch-ot",
  "pyramid-patch-ot": "pyramid-patch-ot",
  "mobilenet-cnn": "mobilenet",
  mobilenet: "mobilenet",
  "random-gram": "fast-random-gram",
  "fast-random-gram": "fast-random-gram",
});

/**
 * Normalizes engine identifiers between internal engine names and UI option values.
 */
export function normalizeExtractorEngine(engine) {
  const key = String(engine || "pyramid-patch-ot")
    .trim()
    .toLowerCase();
  return ENGINE_ALIASES[key] || "pyramid-patch-ot";
}

/**
 * Circularly (toroidally) pads a 4D NHWC tensor on spatial axes by `pad` pixels.
 */
export function periodicPad2d(tf, input, pad = 1) {
  if (pad <= 0) return input;
  const [batch, , , channels] = input.shape;
  let result = input;
  let remainingY = pad;
  while (remainingY > 0) {
    const h = result.shape[1];
    const pH = Math.min(remainingY, h);
    const top = result.slice(
      [0, h - pH, 0, 0],
      [batch, pH, result.shape[2], channels],
    );
    const bottom = result.slice(
      [0, 0, 0, 0],
      [batch, pH, result.shape[2], channels],
    );
    result = tf.concat([top, result, bottom], 1);
    remainingY -= pH;
  }
  let remainingX = pad;
  while (remainingX > 0) {
    const fullH = result.shape[1];
    const w = result.shape[2];
    const pW = Math.min(remainingX, w);
    const left = result.slice([0, 0, w - pW, 0], [batch, fullH, pW, channels]);
    const right = result.slice([0, 0, 0, 0], [batch, fullH, pW, channels]);
    result = tf.concat([left, result, right], 2);
    remainingX -= pW;
  }
  return result;
}

/**
 * Applies a toroidal circular shift `(shiftY, shiftX)` followed by periodic padding
 * so strided zero-padded CNN layers cannot anchor to fixed borders or grid parity.
 */
export function prepareMobileNetInput(
  tf,
  rgb,
  { pad = MOBILENET_PAD_SIZE, shiftY = 0, shiftX = 0, upsample = 1 } = {},
) {
  const [batch, height, width, channels] = rgb.shape;
  const sy = ((shiftY % height) + height) % height;
  const sx = ((shiftX % width) + width) % width;
  let rolled = rgb;
  if (sy !== 0 || sx !== 0) {
    rolled = periodicPad2d(tf, rgb, Math.max(sy, sx)).slice(
      [0, Math.max(sy, sx) - sy, Math.max(sy, sx) - sx, 0],
      [batch, height, width, channels],
    );
  }
  const padded = periodicPad2d(tf, rolled, pad);
  if (upsample > 1) {
    const [, ph, pw] = padded.shape;
    return tf.image.resizeBilinear(padded, [ph * upsample, pw * upsample]);
  }
  return padded;
}

/**
 * Crops away feature-map regions originating from periodic outer padding so zero-padded
 * CNN borders never contaminate feature Gram matrices or optimal transport slices.
 */
export function cropFeatureMapBorder(
  tf,
  featureMap,
  { pad = MOBILENET_PAD_SIZE, inputHeight, inputWidth, upsample = 1 } = {},
) {
  const [batch, featH, featW, channels] = featureMap.shape;
  if (!pad || !inputHeight || !inputWidth) return featureMap;
  const effectivePad = pad * upsample;
  const paddedH = (inputHeight + 2 * pad) * upsample;
  const paddedW = (inputWidth + 2 * pad) * upsample;
  const rawCropY = Math.round((effectivePad * featH) / paddedH);
  const rawCropX = Math.round((effectivePad * featW) / paddedW);
  const maxCropY = Math.max(0, Math.floor((featH - 2) / 2));
  const maxCropX = Math.max(0, Math.floor((featW - 2) / 2));
  const cropY = Math.min(rawCropY, maxCropY);
  const cropX = Math.min(rawCropX, maxCropX);
  const outH = featH - 2 * cropY;
  const outW = featW - 2 * cropX;
  if (cropY <= 0 && cropX <= 0) return featureMap;
  return featureMap.slice([0, cropY, cropX, 0], [batch, outH, outW, channels]);
}

/**
 * Differentiable 1D descending sort along axis 1 for 2D tensors `[rows, cols]`.
 * Uses `customGrad` so Sliced Optimal Transport backpropagates through the
 * order permutation cleanly without requiring a native TF.js TopK gradient.
 */
export function sort1dDifferentiable(tf, values) {
  const op = tf.customGrad((input, save) => {
    const cols = input.shape[1];
    const { values: sorted, indices } = tf.topk(input, cols, true);
    save([indices]);
    return {
      value: sorted,
      gradFunc: (dy, [savedIndices]) => {
        const inverse = tf.topk(
          savedIndices.toFloat().neg(),
          cols,
          true,
        ).indices;
        return tf.gather(dy, inverse, 1, 1);
      },
    };
  });
  return op(values);
}

function buildGaussian5x5Kernel(tf, channels = 3) {
  const weights1d = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];
  const buffer = new Float32Array(5 * 5 * channels);
  let cursor = 0;
  for (let ky = 0; ky < 5; ky += 1) {
    for (let kx = 0; kx < 5; kx += 1) {
      const value = weights1d[ky] * weights1d[kx];
      for (let c = 0; c < channels; c += 1) {
        buffer[cursor] = value;
        cursor += 1;
      }
    }
  }
  return tf.tensor4d(buffer, [5, 5, channels, 1]);
}

function buildPatch3x3Kernel(tf, channels = 3) {
  const outChannels = 9 * channels;
  const buffer = new Float32Array(3 * 3 * channels * outChannels);
  for (let ky = 0; ky < 3; ky += 1) {
    for (let kx = 0; kx < 3; kx += 1) {
      for (let c = 0; c < channels; c += 1) {
        const flatIndex = (ky * 3 + kx) * channels + c;
        const offset = ((ky * 3 + kx) * channels + c) * outChannels + flatIndex;
        buffer[offset] = 1;
      }
    }
  }
  return tf.tensor4d(buffer, [3, 3, channels, outChannels]);
}

/**
 * Builds structured low/band-pass basis directions (DC patch averages + X/Y gradients)
 * combined with random unit directions across 3x3 RGB patches so Sliced OT strongly
 * penalizes uncorrelated pixel confetti relative to coherent spatial patches.
 */
function createStructuredPatchProjections(
  tf,
  channels,
  randomProjections,
  random,
) {
  const basis = [];
  if (channels === 27) {
    // Patch spatial averages (DC) per RGB channel & luminance
    for (let c = 0; c < 3; c += 1) {
      const vec = new Float32Array(27);
      for (let k = 0; k < 9; k += 1) vec[k * 3 + c] = 1 / 3;
      basis.push(vec);
    }
    // Horizontal & vertical coarse structure gradients across the 3x3 patch
    for (let c = 0; c < 3; c += 1) {
      const gx = new Float32Array(27);
      const gy = new Float32Array(27);
      const weightsX = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
      const weightsY = [-1, -2, -1, 0, 0, 0, 1, 2, 1];
      const norm = Math.sqrt(12);
      for (let k = 0; k < 9; k += 1) {
        gx[k * 3 + c] = weightsX[k] / norm;
        gy[k * 3 + c] = weightsY[k] / norm;
      }
      basis.push(gx, gy);
    }
  }
  const total = basis.length + randomProjections;
  const values = new Float32Array(channels * total);
  for (let p = 0; p < basis.length; p += 1) {
    for (let c = 0; c < channels; c += 1) {
      values[c * total + p] = basis[p][c];
    }
  }
  for (let p = basis.length; p < total; p += 1) {
    let sumSq = 0;
    for (let c = 0; c < channels; c += 1) {
      const u1 = Math.max(1e-7, 1 - random());
      const u2 = random();
      const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      values[c * total + p] = g;
      sumSq += g * g;
    }
    const norm = Math.sqrt(sumSq) + 1e-8;
    for (let c = 0; c < channels; c += 1) {
      values[c * total + p] /= norm;
    }
  }
  return tf.tensor4d(values, [1, 1, channels, total]);
}

function projectAndSortSlices(
  tf,
  featureMap,
  projKernel,
  sampleStride,
  shiftY,
  shiftX,
  differentiable,
) {
  const [batch, height, width, channels] = featureMap.shape;
  const stride = Math.max(1, Math.min(sampleStride, Math.min(height, width)));
  let aligned = featureMap;
  if (stride > 1 && (shiftY > 0 || shiftX > 0)) {
    const sy = shiftY % height;
    const sx = shiftX % width;
    aligned = periodicPad2d(tf, featureMap, stride).slice(
      [0, stride - sy, stride - sx, 0],
      [batch, height, width, channels],
    );
  }
  const projected = tf.conv2d(aligned, projKernel, stride, "valid");
  const [, outH, outW, projections] = projected.shape;
  const samples = outH * outW;
  const flat = projected
    .reshape([batch, samples, projections])
    .transpose([0, 2, 1])
    .reshape([batch * projections, samples]);
  const sorted = differentiable
    ? sort1dDifferentiable(tf, flat)
    : tf.topk(flat, samples, true).values;
  return sorted.reshape([batch, projections, samples]);
}

function computeGram(tf, featureMap) {
  const [batch, height, width, channels] = featureMap.shape;
  const samples = Math.max(1, height * width);
  const flat = featureMap.reshape([batch, samples, channels]);
  return tf.matMul(flat, flat, true, false).div(samples);
}

// Compare empirical distributions at equal quantiles, not equal image sizes.
// Only the frozen target is interpolated; prediction samples retain their gradients.
function alignSortedTarget(tf, sortedTarget, sampleCount) {
  if (sortedTarget.shape[2] === sampleCount) return sortedTarget;
  const [batch, projections, samples] = sortedTarget.shape;
  return tf.image
    .resizeBilinear(
      sortedTarget.reshape([batch, projections, samples, 1]),
      [projections, sampleCount],
      true,
    )
    .reshape([batch, projections, sampleCount]);
}

/** Frozen projections and target quantiles; only prediction sorts run on the tape. */
export function createTargetProjectionBank(
  tf,
  target,
  { sets = 8, projections = 24, maxSamples = 1024, seed = 101 } = {},
) {
  const random = createRandom(seed);
  const [, height, width, channels] = target.shape;
  const strideFor = (h, w) => Math.max(1, Math.ceil(Math.sqrt(h * w / maxSamples)));
  const targetStride = strideFor(height, width);
  const entries = tf.tidy(() => Array.from(
    { length: Math.max(1, Math.min(16, sets)) },
    () => {
      const phaseY = random(), phaseX = random();
      const kernel = createStructuredPatchProjections(tf, channels, projections, random);
      const sorted = projectAndSortSlices(
        tf, target, kernel, targetStride,
        Math.floor(phaseY * targetStride), Math.floor(phaseX * targetStride), false,
      );
      return { kernel, sorted, phaseY, phaseX };
    },
  ));
  let disposed = false;
  return {
    entries: Object.freeze(entries),
    loss(prediction, index = 0) {
      if (disposed) throw new Error("Target projection bank has been disposed.");
      return tf.tidy(() => {
        const entry = entries[((index % entries.length) + entries.length) % entries.length];
        const stride = strideFor(prediction.shape[1], prediction.shape[2]);
        const sorted = projectAndSortSlices(
          tf, prediction, entry.kernel, stride,
          Math.floor(entry.phaseY * stride), Math.floor(entry.phaseX * stride), true,
        );
        return sorted.sub(alignSortedTarget(tf, entry.sorted, sorted.shape[2])).square().mean();
      });
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const entry of entries) tf.dispose([entry.kernel, entry.sorted]);
    },
  };
}

function spatialDiffStats(tf, rgb, offset = 1) {
  const [batch, height, width] = rgb.shape;
  const dx = offset % width;
  const dy = offset % height;
  const shiftX = tf.concat(
    [
      rgb.slice([0, 0, dx, 0], [batch, height, width - dx, 3]),
      rgb.slice([0, 0, 0, 0], [batch, height, dx, 3]),
    ],
    2,
  );
  const shiftY = tf.concat(
    [
      rgb.slice([0, dy, 0, 0], [batch, height - dy, width, 3]),
      rgb.slice([0, 0, 0, 0], [batch, dy, width, 3]),
    ],
    1,
  );
  return {
    diffX: rgb.sub(shiftX).square().mean([1, 2]),
    diffY: rgb.sub(shiftY).square().mean([1, 2]),
  };
}

/**
 * Wavelength-sensitive RGB statistics at native pixel scale. Target and prediction
 * can have different spatial extents. Only tiny covariance/moment tensors persist.
 */
export function createMacroStructureLoss(tf, targetRgb) {
  const describe = (rgb) => {
    const statistics = [];
    for (const block of [2, 4, 8]) {
      const pooled = tf.avgPool(rgb, block, block, "valid");
      const centered = pooled.sub(pooled.mean([1, 2], true));
      const [batch, height, width] = centered.shape;
      const flat = centered.reshape([batch, height * width, 3]);
      statistics.push(
        tf.matMul(flat, flat, true, false).div(height * width),
        centered.square().mean([1, 2]).add(1e-4).sqrt(),
      );
    }
    for (const offset of [2, 4, 8]) {
      const { diffX, diffY } = spatialDiffStats(tf, rgb, offset);
      statistics.push(tf.stack([diffX, diffY], 1));
    }
    return statistics;
  };
  const target = tf.tidy(() => describe(targetRgb));
  const scales = target.map((statistic, index) =>
    tf.tidy(() =>
      statistic
        .square()
        .mean()
        .add(index < 6 && index % 2 === 0 ? 0.0025 : 0.01),
    ),
  );
  return {
    loss(predRgb) {
      return tf.tidy(() => {
        const actual = describe(predRgb);
        return tf
          .addN(
            actual.map((value, i) =>
              value.sub(target[i]).square().mean().div(scales[i]),
            ),
          )
          .div(actual.length);
      });
    },
    dispose() {
      tf.dispose([...target, ...scales]);
    },
  };
}

/**
 * Multi-scale Gaussian pyramid extractor without noise-amplifying sharpening:
 * extracts centered, scale-normalized 3x3 RGB patches across scales combining Sliced
 * Optimal Transport, spatial neighbor structure, and RGB moments so pixel confetti
 * scores strictly worse than coherent patterns and gradients remain well-scaled.
 */
function createPyramidOtExtractor(
  tf,
  targetRgb,
  {
    seed = 20261006,
    maxLevels = 4,
    projections = 24,
    maxSamplesPerScale = 1024,
    projectionSets = 8,
  } = {},
) {
  const g5x5 = buildGaussian5x5Kernel(tf, 3);
  const patchKernel = buildPatch3x3Kernel(tf, 3);

  const extractLevels = (rgb) => {
    const levels = [];
    let current = rgb;
    for (let scale = 0; scale < maxLevels; scale += 1) {
      const [batch, h, w] = current.shape;
      if (Math.min(h, w) < 4) break;
      const patches = tf.conv2d(
        periodicPad2d(tf, current, 1),
        patchKernel,
        1,
        "valid",
      );
      const centered = patches.sub(patches.mean([1, 2], true));
      const flat = centered.reshape([batch, h * w, 27]);
      const patchGram = tf.matMul(flat, flat, true, false).div(h * w);
      const { diffX, diffY } = spatialDiffStats(tf, current);
      const mean = current.mean([1, 2]);
      levels.push({
        centered,
        patchGram,
        diffX,
        diffY,
        mean,
        height: h,
        width: w,
      });
      if (scale + 1 < maxLevels && Math.min(h, w) >= 8) {
        const blurred = tf.depthwiseConv2d(
          periodicPad2d(tf, current, 2),
          g5x5,
          1,
          "valid",
        );
        current = tf.avgPool(blurred, 2, 2, "valid");
      } else {
        break;
      }
    }
    return levels;
  };

  const targetLevels = tf.tidy(() =>
    extractLevels(targetRgb).map((level) => {
      const rawStd = level.centered.square().mean().add(1e-4).sqrt();
      const patchStd = tf.maximum(rawStd, 0.08);
      const normPatches = level.centered.div(patchStd);
      const gramVar = level.patchGram.square().mean().add(0.01);
      const diffScale = level.diffX
        .square()
        .mean()
        .add(level.diffY.square().mean())
        .mul(0.5)
        .add(0.005);
      return {
        normPatches,
        patchStd,
        patchGram: level.patchGram,
        gramVar,
        diffX: level.diffX,
        diffY: level.diffY,
        diffScale,
        mean: level.mean,
        height: level.height,
        width: level.width,
      };
    }),
  );

  const disposableTensors = [g5x5, patchKernel];
  for (const level of targetLevels) {
    disposableTensors.push(
      level.normPatches,
      level.patchStd,
      level.patchGram,
      level.gramVar,
      level.diffX,
      level.diffY,
      level.diffScale,
      level.mean,
    );
  }

  const banks = targetLevels.map((level, index) => createTargetProjectionBank(tf, level.normPatches, {
    projections, sets: projectionSets, maxSamples: maxSamplesPerScale, seed: seed + 101 + index,
  }));
  // Quantiles replace full-resolution target descriptors after initialization.
  for (const level of targetLevels) level.normPatches.dispose();
  let iteration = 0;

  return {
    engine: "pyramid-patch-ot",
    description:
      "Normalized multi-scale Gaussian pyramid Sliced OT + spatial structure",
    loss(predRgb, { projectionIndex = iteration++ } = {}) {
      return tf.tidy(() => {
        const predLevels = extractLevels(predRgb);
        const terms = [];
        for (
          let i = 0;
          i < predLevels.length && i < targetLevels.length;
          i += 1
        ) {
          const pred = predLevels[i];
          const target = targetLevels[i];
          const normPredPatches = pred.centered.div(target.patchStd);
          const otLoss = banks[i].loss(normPredPatches, projectionIndex);
          const gramLoss = pred.patchGram
            .sub(target.patchGram)
            .square()
            .mean()
            .div(target.gramVar);
          const spatialLoss = pred.diffX
            .sub(target.diffX)
            .square()
            .mean()
            .add(pred.diffY.sub(target.diffY).square().mean())
            .mul(0.5)
            .div(target.diffScale);
          const meanLoss = pred.mean.sub(target.mean).square().mean().mul(0.5);
          terms.push(
            otLoss
              .mul(0.35)
              .add(gramLoss.mul(0.35))
              .add(spatialLoss.mul(0.4))
              .add(meanLoss),
          );
        }
        return tf.addN(terms).div(Math.max(1, terms.length));
      });
    },
    dispose() {
      for (const bank of banks) bank.dispose();
      for (const tensor of disposableTensors) {
        try {
          tensor.dispose();
        } catch {
          // Ignore already disposed tensors.
        }
      }
    },
  };
}

/**
 * Prototype's seeded frozen 3x3 multi-scale Gram / spatial-v2 objective.
 */
function createRandomGramExtractor(
  tf,
  targetRgb,
  { seed = 20261006, spatial = true } = {},
) {
  const featureKernel = tf.randomNormal(
    [3, 3, 3, 32],
    0,
    0.2,
    "float32",
    (seed % 100000) + 71,
  );
  const featureBias = tf.randomNormal(
    [32],
    0,
    0.15,
    "float32",
    (seed % 100000) + 72,
  );

  const descriptor = (rgb) => {
    const statistics = [];
    let level = rgb;
    for (let scale = 0; scale < 4; scale += 1) {
      const [batch, height, width] = level.shape;
      if (Math.min(height, width) < 4) break;
      const features = tf
        .conv2d(periodicPad2d(tf, level, 1), featureKernel, 1, "valid")
        .add(featureBias)
        .relu();
      const flat = features.reshape([batch, -1, 32]);
      statistics.push(
        tf.matMul(flat, flat, true, false).div(flat.shape[1]),
        level.mean([1, 2]),
        level.square().mean([1, 2]),
      );
      if (spatial) {
        const rgbFlat = level.reshape([batch, -1, 3]);
        const shiftX = tf.concat(
          [
            level.slice([0, 0, 1, 0], [batch, height, width - 1, 3]),
            level.slice([0, 0, 0, 0], [batch, height, 1, 3]),
          ],
          2,
        );
        const shiftY = tf.concat(
          [
            level.slice([0, 1, 0, 0], [batch, height - 1, width, 3]),
            level.slice([0, 0, 0, 0], [batch, 1, width, 3]),
          ],
          1,
        );
        statistics.push(
          tf.matMul(rgbFlat, rgbFlat, true, false).div(rgbFlat.shape[1]),
          level.sub(shiftX).square().mean([1, 2]),
          level.sub(shiftY).square().mean([1, 2]),
        );
      }
      if (scale < 3 && Math.min(height, width) >= 8) {
        level = tf.avgPool(level, 2, 2, "valid");
      } else {
        break;
      }
    }
    return statistics;
  };

  const target = tf.tidy(() => descriptor(targetRgb));
  const normalization = target.map((statistic, index) =>
    tf.tidy(() =>
      statistic
        .square()
        .mean()
        .add(spatial && index % 6 >= 3 ? 0.003 : 0.03),
    ),
  );

  return {
    engine: "fast-random-gram",
    description:
      "Multi-scale fixed-feature spatial-v2 Gram & neighbor structure objective",
    loss(predRgb) {
      return tf.tidy(() => {
        const actual = descriptor(predRgb);
        const count = Math.min(actual.length, target.length);
        const terms = [];
        for (let i = 0; i < count; i += 1) {
          terms.push(
            actual[i].sub(target[i]).square().mean().div(normalization[i]),
          );
        }
        return tf.addN(terms).div(Math.max(1, terms.length));
      });
    },
    dispose() {
      for (const tensor of [
        featureKernel,
        featureBias,
        ...target,
        ...normalization,
      ]) {
        try {
          tensor.dispose();
        } catch {
          // Ignore already disposed tensors.
        }
      }
    },
  };
}

/**
 * Selects up to 4 early MobileNet texture activation layers dynamically from `model.layers`.
 */
export function selectMobileNetFeatureLayers(
  model,
  preferredNames = MOBILENET_TAP_LAYERS,
) {
  const layers = Array.isArray(model?.layers) ? model.layers : [];
  if (!layers.length) {
    throw new Error("MobileNet model exposed no layers to slice.");
  }
  const byName = new Map(layers.map((layer) => [layer.name, layer]));
  const selected = [];
  for (const name of preferredNames) {
    const match = byName.get(name);
    if (match?.output) selected.push(match);
  }
  if (selected.length >= 2) {
    return selected;
  }

  const dynamic = [];
  for (const layer of layers) {
    const className = String(layer.getClassName?.() || "").toLowerCase();
    const name = String(layer.name || "").toLowerCase();
    if (className.includes("input") || className.includes("padding")) continue;
    if (
      name.endsWith("_relu") ||
      className.includes("relu") ||
      className.includes("conv")
    ) {
      if (layer.output) dynamic.push(layer);
    }
    if (dynamic.length >= 4 && selected.length === 0) break;
  }
  const merged = selected.length ? selected : dynamic.slice(0, 4);
  if (!merged.length) {
    throw new Error(
      "Loaded MobileNet model does not contain compatible early texture layers.",
    );
  }
  return merged;
}

/**
 * Lazy-loads the MobileNetV1 early-block submodel from IndexedDB cache or Google's
 * public TF.js CDN, slices out only the early texture blocks, disposes unused deep
 * layers to prevent WebGL memory pressure, and caches the sliced extractor in IndexedDB.
 */
export async function loadSlicedMobileNet(
  tf,
  {
    modelUrl = MOBILENET_CDN_URL,
    cacheUrl = MOBILENET_CACHE_URL,
    tapLayerNames = MOBILENET_TAP_LAYERS,
    loadLayersModel = null,
    onProgress = null,
    onStatus = null,
  } = {},
) {
  const loader =
    loadLayersModel ||
    ((url, options) => {
      if (typeof tf?.loadLayersModel !== "function") {
        throw new Error(
          "TensorFlow.js Layers API (loadLayersModel) is unavailable.",
        );
      }
      return tf.loadLayersModel(url, options);
    });

  if (cacheUrl) {
    onStatus?.("Checking browser IndexedDB cache for MobileNet features…");
    try {
      const cached = await loader(cacheUrl);
      if (
        cached &&
        Array.isArray(cached.outputs) &&
        cached.outputs.length >= 1
      ) {
        cached.trainable = false;
        onProgress?.({ stage: "cached", fraction: 1 });
        onStatus?.(
          "Loaded sliced MobileNet feature extractor from local cache.",
        );
        return {
          model: cached,
          fromCache: true,
          layerNames: cached.outputNames || [],
        };
      }
      cached?.dispose?.();
    } catch {
      // Cache miss or restricted storage — proceed to CDN fetch.
    }
  }

  onStatus?.(
    "Downloading MobileNetV1 early feature blocks from Google TF.js CDN…",
  );
  let baseModel;
  try {
    baseModel = await loader(modelUrl, {
      onProgress: (fraction) => {
        if (Number.isFinite(fraction)) {
          onProgress?.({ stage: "download", fraction });
        }
      },
    });
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(
      `Could not download MobileNetV1 feature extractor (${detail}). Check internet connectivity or switch to built-in Pyramid Patch OT or Fast Random Gram.`,
    );
  }

  const targetLayers = selectMobileNetFeatureLayers(baseModel, tapLayerNames);
  const subModel = tf.model({
    inputs: baseModel.inputs,
    outputs: targetLayers.map((layer) => layer.output),
  });
  subModel.trainable = false;

  const retained = new Set(subModel.layers || []);
  for (const layer of baseModel.layers || []) {
    if (!retained.has(layer) && typeof layer.dispose === "function") {
      try {
        layer.dispose();
      } catch {
        // Ignore layers shared or already cleaned up.
      }
    }
  }

  if (cacheUrl && typeof subModel.save === "function") {
    onStatus?.("Caching sliced MobileNet extractor locally in IndexedDB…");
    try {
      await subModel.save(cacheUrl);
    } catch (cacheError) {
      console.warn(
        "Unable to persist MobileNet extractor in IndexedDB; continuing in memory.",
        cacheError,
      );
    }
  }

  onProgress?.({ stage: "ready", fraction: 1 });
  onStatus?.("MobileNetV1 early texture extractor ready.");
  return {
    model: subModel,
    fromCache: false,
    layerNames: targetLayers.map((layer) => layer.name),
  };
}

/**
 * Perceptual MobileNetV1 early-block extractor using toroidal roll + periodic border
 * padding, border cropping, and normalized per-layer Gram + Sliced OT matching.
 */
async function createMobileNetExtractor(
  tf,
  targetRgb,
  {
    seed = 20261006,
    projections = 20,
    maxSamplesPerBlock = 512,
    projectionSets = 8,
    pad = MOBILENET_PAD_SIZE,
    sampleSize = Math.min(targetRgb.shape[1], targetRgb.shape[2]),
    modelUrl = MOBILENET_CDN_URL,
    cacheUrl = MOBILENET_CACHE_URL,
    loadLayersModel = null,
    onProgress = null,
    onStatus = null,
  } = {},
) {
  const {
    model: featureModel,
    fromCache,
    layerNames,
  } = await loadSlicedMobileNet(tf, {
    modelUrl,
    cacheUrl,
    loadLayersModel,
    onProgress,
    onStatus,
  });

  const [, targetH, targetW] = targetRgb.shape;
  const upsample = Math.min(targetH, targetW, sampleSize) < 96 ? 2 : 1;

  const applyCroppedFeatureModel = (rgb, shiftY = 0, shiftX = 0) => {
    const [, inputHeight, inputWidth] = rgb.shape;
    const paddedInput = prepareMobileNetInput(tf, rgb, {
      pad,
      shiftY,
      shiftX,
      upsample,
    });
    const raw = featureModel.apply(paddedInput, { training: false });
    const list = Array.isArray(raw) ? raw : [raw];
    return list.map((block) =>
      cropFeatureMapBorder(tf, block, {
        pad,
        inputHeight,
        inputWidth,
        upsample,
      }),
    );
  };

  const targetBlocks = tf.tidy(() => applyCroppedFeatureModel(targetRgb, 0, 0));
  const targetStats = targetBlocks.map((block, index) =>
    tf.tidy(() => {
      const mean = block.mean([1, 2], true);
      const centered = block.sub(mean);
      const std = tf.maximum(centered.square().mean().add(1e-4).sqrt(), 0.1);
      const normBlock = block.div(std);
      const gram = computeGram(tf, normBlock);
      const gramScale = gram.square().mean().add(0.01);
      const weight = layerNames[index] === "conv1_relu" ? 0.25 : 1.0;
      return {
        std,
        normBlock,
        gram,
        gramScale,
        weight,
      };
    }),
  );
  tf.dispose(targetBlocks);
  const banks = targetStats.map((stat, index) => createTargetProjectionBank(tf, stat.normBlock, {
    projections, sets: projectionSets, maxSamples: maxSamplesPerBlock, seed: seed + 303 + index,
  }));
  for (const stat of targetStats) stat.normBlock.dispose();
  let iteration = 0;
  const targetRgbDiffs = tf.tidy(() => spatialDiffStats(tf, targetRgb));
  const targetDiffScale = tf.tidy(() =>
    targetRgbDiffs.diffX
      .square()
      .mean()
      .add(targetRgbDiffs.diffY.square().mean())
      .mul(0.5)
      .add(0.005),
  );

  const disposableTensors = [
    targetRgbDiffs.diffX,
    targetRgbDiffs.diffY,
    targetDiffScale,
  ];
  for (const stat of targetStats) {
    disposableTensors.push(stat.std, stat.gram, stat.gramScale);
  }

  return {
    engine: "mobilenet",
    fromCache,
    layerNames,
    description:
      "Toroidally padded, upsampled & border-cropped MobileNetV1 perceptual extractor",
    loss(predRgb, { projectionIndex = iteration++ } = {}) {
      return tf.tidy(() => {
        const [, h, w] = predRgb.shape;
        const rollRandom = createRandom(seed + 707 + projectionIndex);
        const shiftY = Math.floor(rollRandom() * h);
        const shiftX = Math.floor(rollRandom() * w);
        const predBlocks = applyCroppedFeatureModel(predRgb, shiftY, shiftX);
        const terms = [];
        const count = Math.min(predBlocks.length, targetStats.length);
        for (let i = 0; i < count; i += 1) {
          const stat = targetStats[i];
          const normPred = predBlocks[i].div(stat.std);
          const predGram = computeGram(tf, normPred);
          const gramLoss = predGram
            .sub(stat.gram)
            .square()
            .mean()
            .div(stat.gramScale);

          const otLoss = banks[i].loss(normPred, projectionIndex);
          terms.push(gramLoss.add(otLoss.mul(0.35)).mul(stat.weight));
        }
        const predDiffs = spatialDiffStats(tf, predRgb);
        const spatialSmoothLoss = predDiffs.diffX
          .sub(targetRgbDiffs.diffX)
          .square()
          .mean()
          .add(predDiffs.diffY.sub(targetRgbDiffs.diffY).square().mean())
          .mul(0.5)
          .div(targetDiffScale);
        const targetMeanRgb = targetRgb.mean([1, 2]);
        const predMeanRgb = predRgb.mean([1, 2]);
        const rgbColorLoss = predMeanRgb
          .sub(targetMeanRgb)
          .square()
          .mean()
          .mul(0.5);
        return tf
          .addN(terms)
          .div(Math.max(1, terms.length))
          .add(spatialSmoothLoss.mul(0.5))
          .add(rgbColorLoss);
      });
    },
    dispose() {
      for (const bank of banks) bank.dispose();
      for (const tensor of disposableTensors) {
        try {
          tensor.dispose();
        } catch {
          // Ignore already disposed tensors.
        }
      }
      try {
        featureModel.dispose();
      } catch {
        // Ignore cleanup errors on already-lost contexts.
      }
    },
  };
}

/**
 * Factory for the three supported Texture NCA loss / feature engines:
 * - `"pyramid-patch-ot"` / `"pyramid-ot"` (default, zero-download)
 * - `"mobilenet"` / `"mobilenet-cnn"` (opt-in CDN download + IndexedDB cache)
 * - `"fast-random-gram"` / `"random-gram"` (prototype multi-scale spatial Gram)
 */
export async function createFeatureExtractor(tf, targetRgb, options = {}) {
  const engine = normalizeExtractorEngine(options.engine);
  const extractor =
    engine === "mobilenet"
      ? await createMobileNetExtractor(tf, targetRgb, options)
      : engine === "fast-random-gram"
        ? createRandomGramExtractor(tf, targetRgb, options)
        : createPyramidOtExtractor(tf, targetRgb, options);
  const macro = createMacroStructureLoss(tf, targetRgb);
  const macroWeight = options.macroWeight ?? DEFAULT_MACRO_STRUCTURE_WEIGHT;
  return {
    ...extractor,
    loss(predRgb, options) {
      return tf.tidy(() =>
        extractor.loss(predRgb, options).add(macro.loss(predRgb).mul(macroWeight)),
      );
    },
    dispose() {
      macro.dispose();
      extractor.dispose();
    },
  };
}
