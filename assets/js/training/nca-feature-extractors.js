import { createRandom } from "../models/neural-growth/reference.js";

export const MOBILENET_CDN_URL =
  "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_1.0_224/model.json";
export const MOBILENET_CACHE_URL = "indexeddb://latent-field-mobilenet-features-v1";
export const MOBILENET_TAP_LAYERS = Object.freeze([
  "conv1_relu",
  "conv_pw_1_relu",
  "conv_pw_3_relu",
  "conv_pw_5_relu",
]);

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
  const key = String(engine || "pyramid-patch-ot").trim().toLowerCase();
  return ENGINE_ALIASES[key] || "pyramid-patch-ot";
}

/**
 * Circularly (toroidally) pads a 4D NHWC tensor on spatial axes by `pad` pixels.
 */
export function periodicPad2d(tf, input, pad = 1) {
  if (pad <= 0) return input;
  const [batch, height, width, channels] = input.shape;
  const pH = Math.min(pad, height);
  const pW = Math.min(pad, width);
  const top = input.slice([0, height - pH, 0, 0], [batch, pH, width, channels]);
  const bottom = input.slice([0, 0, 0, 0], [batch, pH, width, channels]);
  const rows = tf.concat([top, input, bottom], 1);
  const fullHeight = rows.shape[1];
  const left = rows.slice([0, 0, width - pW, 0], [batch, fullHeight, pW, channels]);
  const right = rows.slice([0, 0, 0, 0], [batch, fullHeight, pW, channels]);
  return tf.concat([left, rows, right], 2);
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
        const inverse = tf.topk(savedIndices.toFloat().neg(), cols, true).indices;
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
        const offset =
          ((ky * 3 + kx) * channels + c) * outChannels + flatIndex;
        buffer[offset] = 1;
      }
    }
  }
  return tf.tensor4d(buffer, [3, 3, channels, outChannels]);
}

function createProjectionKernel(tf, channels, projectionCount, random) {
  const values = new Float32Array(channels * projectionCount);
  for (let p = 0; p < projectionCount; p += 1) {
    let sumSq = 0;
    for (let c = 0; c < channels; c += 1) {
      const u1 = Math.max(1e-7, 1 - random());
      const u2 = random();
      const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      values[c * projectionCount + p] = g;
      sumSq += g * g;
    }
    const norm = Math.sqrt(sumSq) + 1e-8;
    for (let c = 0; c < channels; c += 1) {
      values[c * projectionCount + p] /= norm;
    }
  }
  return tf.tensor4d(values, [1, 1, channels, projectionCount]);
}

function projectAndSortSlices(tf, featureMap, projKernel, sampleStride, shiftY, shiftX, differentiable) {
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

/**
 * μNCA-style built-in zero-download multi-scale Gaussian pyramid extractor with
 * per-level sharpening (`I + 2 * (I - G_5x5 * I)`), overlapping 3x3 RGB patches,
 * and Sliced Optimal Transport loss.
 */
function createPyramidOtExtractor(
  tf,
  targetRgb,
  { seed = 20261006, maxLevels = 4, projections = 24, maxSamplesPerScale = 512 } = {},
) {
  const random = createRandom(seed + 101);
  const g5x5 = buildGaussian5x5Kernel(tf, 3);
  const patchKernel = buildPatch3x3Kernel(tf, 3);

  const extractLevels = (rgb) => {
    const levels = [];
    let current = rgb;
    for (let scale = 0; scale < maxLevels; scale += 1) {
      const [, h, w] = current.shape;
      if (Math.min(h, w) < 8) break;
      const blurred = tf.depthwiseConv2d(periodicPad2d(tf, current, 2), g5x5, 1, "valid");
      const sharpened = current.add(current.sub(blurred).mul(2));
      const patches = tf.conv2d(periodicPad2d(tf, sharpened, 1), patchKernel, 1, "valid");
      const mean = current.mean([1, 2]);
      const moment2 = current.square().mean([1, 2]);
      levels.push({ patches, mean, moment2, height: h, width: w });
      if (scale + 1 < maxLevels && Math.min(h, w) >= 16) {
        current = tf.avgPool(blurred, 2, 2, "valid");
      } else {
        break;
      }
    }
    return levels;
  };

  const targetLevels = tf.tidy(() => extractLevels(targetRgb));
  const disposableTensors = [g5x5, patchKernel];
  for (const level of targetLevels) {
    disposableTensors.push(level.patches, level.mean, level.moment2);
  }

  return {
    engine: "pyramid-patch-ot",
    description: "Built-in multi-scale sharpened Gaussian pyramid Sliced OT",
    loss(predRgb) {
      return tf.tidy(() => {
        const predLevels = extractLevels(predRgb);
        const terms = [];
        for (let i = 0; i < predLevels.length && i < targetLevels.length; i += 1) {
          const pred = predLevels[i];
          const target = targetLevels[i];
          const area = pred.height * pred.width;
          const stride = Math.max(1, Math.ceil(Math.sqrt(area / maxSamplesPerScale)));
          const shiftY = Math.floor(random() * stride);
          const shiftX = Math.floor(random() * stride);
          const projKernel = createProjectionKernel(tf, 27, projections, random);
          const sortedPred = projectAndSortSlices(
            tf,
            pred.patches,
            projKernel,
            stride,
            shiftY,
            shiftX,
            true,
          );
          const sortedTarget = projectAndSortSlices(
            tf,
            target.patches,
            projKernel,
            stride,
            shiftY,
            shiftX,
            false,
          );
          const otLoss = sortedPred.sub(sortedTarget).square().mean();
          const meanLoss = pred.mean.sub(target.mean).square().mean().mul(0.25);
          const momentLoss = pred.moment2.sub(target.moment2).square().mean().mul(0.25);
          terms.push(otLoss, meanLoss, momentLoss);
        }
        return tf.addN(terms).div(Math.max(1, terms.length));
      });
    },
    dispose() {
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
 * Adapts the prototype's seeded frozen 3x3 multi-scale Gram / spatial-v2 objective.
 */
function createRandomGramExtractor(tf, targetRgb, { seed = 20261006, spatial = true } = {}) {
  const featureKernel = tf.randomNormal([3, 3, 3, 32], 0, 0.2, "float32", (seed % 100000) + 71);
  const featureBias = tf.randomNormal([32], 0, 0.15, "float32", (seed % 100000) + 72);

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
    description: "Built-in seeded frozen 3x3 multi-scale spatial Gram objective",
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
      for (const tensor of [featureKernel, featureBias, ...target, ...normalization]) {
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
export function selectMobileNetFeatureLayers(model, preferredNames = MOBILENET_TAP_LAYERS) {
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

  // Fallback: inspect layer names/types dynamically in graph order and pick early blocks.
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
        throw new Error("TensorFlow.js Layers API (loadLayersModel) is unavailable.");
      }
      return tf.loadLayersModel(url, options);
    });

  if (cacheUrl) {
    onStatus?.("Checking browser IndexedDB cache for MobileNet features…");
    try {
      const cached = await loader(cacheUrl);
      if (cached && Array.isArray(cached.outputs) && cached.outputs.length >= 1) {
        cached.trainable = false;
        onProgress?.({ stage: "cached", fraction: 1 });
        onStatus?.("Loaded sliced MobileNet feature extractor from local cache.");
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

  onStatus?.("Downloading MobileNetV1 early feature blocks from Google TF.js CDN…");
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
 * Perceptual MobileNetV1 early-block extractor using Gram + Sliced OT feature matching.
 */
async function createMobileNetExtractor(
  tf,
  targetRgb,
  {
    seed = 20261006,
    projections = 16,
    maxSamplesPerBlock = 256,
    modelUrl = MOBILENET_CDN_URL,
    cacheUrl = MOBILENET_CACHE_URL,
    loadLayersModel = null,
    onProgress = null,
    onStatus = null,
  } = {},
) {
  const random = createRandom(seed + 303);
  const { model: featureModel, fromCache, layerNames } =
    await loadSlicedMobileNet(tf, {
      modelUrl,
      cacheUrl,
      loadLayersModel,
      onProgress,
      onStatus,
    });

  const applyFeatureModel = (rgb) => {
    const raw = featureModel.apply(rgb, { training: false });
    return Array.isArray(raw) ? raw : [raw];
  };

  const targetBlocks = tf.tidy(() => applyFeatureModel(targetRgb));
  const targetGrams = targetBlocks.map((block) =>
    tf.tidy(() => computeGram(tf, block)),
  );
  const targetGramScales = targetGrams.map((gram) =>
    tf.tidy(() => gram.square().mean().add(1e-3)),
  );
  const disposableTensors = [...targetBlocks, ...targetGrams, ...targetGramScales];

  return {
    engine: "mobilenet",
    fromCache,
    layerNames,
    description: "Sliced MobileNetV1 early-block Gram + Sliced OT extractor",
    loss(predRgb) {
      return tf.tidy(() => {
        const predBlocks = applyFeatureModel(predRgb);
        const terms = [];
        const count = Math.min(predBlocks.length, targetBlocks.length);
        for (let i = 0; i < count; i += 1) {
          const predBlock = predBlocks[i];
          const targetBlock = targetBlocks[i];
          const gramLoss = computeGram(tf, predBlock)
            .sub(targetGrams[i])
            .square()
            .mean()
            .div(targetGramScales[i]);
          terms.push(gramLoss);

          const [, h, w, channels] = predBlock.shape;
          const area = h * w;
          const stride = Math.max(1, Math.ceil(Math.sqrt(area / maxSamplesPerBlock)));
          const shiftY = Math.floor(random() * stride);
          const shiftX = Math.floor(random() * stride);
          const projKernel = createProjectionKernel(
            tf,
            channels,
            projections,
            random,
          );
          const sortedPred = projectAndSortSlices(
            tf,
            predBlock,
            projKernel,
            stride,
            shiftY,
            shiftX,
            true,
          );
          const sortedTarget = projectAndSortSlices(
            tf,
            targetBlock,
            projKernel,
            stride,
            shiftY,
            shiftX,
            false,
          );
          const otLoss = sortedPred
            .sub(sortedTarget)
            .square()
            .mean()
            .div(targetGramScales[i].sqrt());
          terms.push(otLoss.mul(0.5));
        }
        return tf.addN(terms).div(Math.max(1, terms.length));
      });
    },
    dispose() {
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
  if (engine === "mobilenet") {
    return createMobileNetExtractor(tf, targetRgb, options);
  }
  if (engine === "fast-random-gram") {
    return createRandomGramExtractor(tf, targetRgb, options);
  }
  return createPyramidOtExtractor(tf, targetRgb, options);
}
