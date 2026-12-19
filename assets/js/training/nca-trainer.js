import {
  CHANNELS,
  PROFILE,
  createRandom,
  createSparseLayout,
  validateCheckpoint,
} from "../models/neural-growth/reference.js";
import { sanitizeModelName } from "../core/utils.js";
import { activateTensorFlowBackend, ensureTensorFlow } from "./tf-runtime.js";
import {
  createFeatureExtractor,
  normalizeExtractorEngine,
  periodicPad2d,
  sort1dDifferentiable,
} from "./nca-feature-extractors.js";
import {
  createValidatedCheckpointSelector,
  evaluateQuantizedCheckpoint,
  rgbContrast,
} from "./nca-checkpoint-validation.js";

export const NCA_WEIGHT_SCALES = Object.freeze([4, 2]);
export const DEFAULT_TRAINING_GRID_SIZE = 32;
export const DEFAULT_TRAINING_STEPS = 250;
export const DEFAULT_CONTINUE_STEPS = 200;
export const DEFAULT_LEARNING_RATE = 0.001;
export const MIN_LEARNING_RATE = 0.00015;
export const WEBGL_TEXTURE_DELETE_THRESHOLD = 64 * 1024 * 1024;

const PERCEPTION_FILTERS = Object.freeze([
  [0, 0, 0, 0, 8, 0, 0, 0, 0],
  [-1, 0, 1, -2, 0, 2, -1, 0, 1],
  [-1, -2, -1, 0, 0, 0, 1, 2, 1],
  [1, 2, 1, 2, -12, 2, 1, 2, 1],
]);

/**
 * Scales NCA rollout unroll depth cleanly per training grid resolution so cells
 * establish medium-range structure without exhausting WebGL command budgets.
 */
export function defaultUnrollRange(size) {
  if (size <= 48) return { minUnroll: 24, maxUnroll: 40 };
  if (size <= 64) return { minUnroll: 24, maxUnroll: 36 };
  return { minUnroll: 20, maxUnroll: 32 };
}

/**
 * Hold the initial learning rate for half the budget, then decay to `minLr`.
 */
export function computeCosineLearningRate(
  step,
  totalSteps,
  maxLr = DEFAULT_LEARNING_RATE,
  minLr = MIN_LEARNING_RATE,
) {
  const span = Math.max(1, Number(totalSteps) || 1);
  const progress = Math.max(
    0,
    Math.min(1, (2 * (Number(step) || 0)) / span - 1),
  );
  return minLr + 0.5 * (maxLr - minLr) * (1 + Math.cos(Math.PI * progress));
}

/** Forward-clamped RGB with an identity backward pass, including saturated cells. */
export function straightThroughRgbClamp(tf, rgb) {
  return tf.customGrad((input) => ({
    value: input.clipByValue(-1, 1),
    gradFunc: (gradient) => gradient,
  }))(rgb);
}

/** Balance the two recurrent parameter tensors independently, as in Texture NCA. */
export function normalizeParameterGradients(tf, gradients) {
  return Object.fromEntries(
    Object.entries(gradients).map(([name, gradient]) => [
      name,
      gradient.div(gradient.square().sum().sqrt().add(1e-8)),
    ]),
  );
}

/** Exact old uint8 forward math; gradient descent may bring saturated values inward. */
export function quantizeTensor(tf, input, range, center = 127) {
  return tf.customGrad((value, save) => {
    save([value]);
    return {
      value: value.div(range).mul(255).add(center).clipByValue(0, 255)
        .add(0.5).floor().sub(center).div(255).mul(range),
      gradFunc: (dy, [original]) => {
        const below = original.less(-center * range / 255);
        const above = original.greater((255 - center) * range / 255);
        const allowed = below.logicalOr(above).logicalNot()
          .logicalOr(below.logicalAnd(dy.less(0)))
          .logicalOr(above.logicalAnd(dy.greater(0)));
        return dy.mul(allowed.toFloat());
      },
    };
  })(input);
}

/** Clip each trajectory's adjoint independently; never enlarge a small gradient. */
export function boundPerSampleGradients(tf, state, maxNorm = 1) {
  return tf.customGrad((input) => ({
    value: input.clone(),
    gradFunc: (dy) => {
      const axes = Array.from({ length: dy.rank - 1 }, (_, i) => i + 1);
      const norm = dy.square().sum(axes, true).add(1e-12).sqrt();
      return dy.mul(tf.minimum(tf.scalar(1), tf.scalar(maxNorm).div(norm)));
    },
  }))(state);
}

export function resolveTvWeight(value, engine) {
  return value !== null && value !== undefined && Number.isFinite(Number(value))
    ? Math.max(0, Number(value))
    : normalizeExtractorEngine(engine) === "mobilenet"
      ? 0.002
      : 0.0005;
}

/**
 * Caps TF.js WebGL cached texture retention so long unrolled NCA graphs do not
 * retain multi-gigabyte intermediate texture pools across iterations.
 */
export function configureWebGlMemoryGuard(
  tf,
  thresholdBytes = WEBGL_TEXTURE_DELETE_THRESHOLD,
) {
  try {
    const env = tf?.env?.();
    if (env?.getFlags?.()?.WEBGL_DELETE_TEXTURE_THRESHOLD !== undefined) {
      env.set("WEBGL_DELETE_TEXTURE_THRESHOLD", thresholdBytes);
      return true;
    }
  } catch {
    // Ignore when WebGL flags are absent (e.g. Node CPU or mock backends).
  }
  return false;
}

/**
 * Quantizes float weight values using exact `reference.js` / `runtime.js` byte boundaries.
 */
export function quantizeWeightsToBytes(values, scale) {
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new RangeError("Weight scale must be positive and finite.");
  }
  const bytes = new Uint8Array(values.length);
  for (let i = 0; i < values.length; i += 1) {
    bytes[i] = Math.max(
      0,
      Math.min(255, Math.floor((values[i] / scale) * 255 + 127.5)),
    );
  }
  return bytes;
}

/**
 * Converts a model name + optional unique suffix into a validated checkpoint identifier.
 */
export function createCheckpointId(name, suffix = "") {
  const base =
    String(name || "custom-nca")
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 44) || "custom-nca";
  const cleanSuffix = String(suffix || "")
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "");
  const combined = cleanSuffix ? `${base}-${cleanSuffix}` : base;
  return combined.slice(0, 64);
}

/**
 * Computes spatial RGB standard deviation / variance across a preview canvas or ImageData
 * to detect training collapse into uniform colors.
 */
export function computePixelVariance(imageData) {
  const data = imageData?.data;
  if (!data || data.length < 4) {
    return { variance: 0, std: 0, collapsed: true };
  }
  const pixels = data.length / 4;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sqR = 0;
  let sqG = 0;
  let sqB = 0;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i] / 255;
    const g = data[i + 1] / 255;
    const b = data[i + 2] / 255;
    sumR += r;
    sumG += g;
    sumB += b;
    sqR += r * r;
    sqG += g * g;
    sqB += b * b;
  }
  const meanR = sumR / pixels;
  const meanG = sumG / pixels;
  const meanB = sumB / pixels;
  const varR = Math.max(0, sqR / pixels - meanR * meanR);
  const varG = Math.max(0, sqG / pixels - meanG * meanG);
  const varB = Math.max(0, sqB / pixels - meanB * meanB);
  const variance = (varR + varG + varB) / 3;
  const std = Math.sqrt(variance);
  return {
    variance,
    std,
    collapsed: std < 0.015,
  };
}

/**
 * Runs a tiny forward+backward `tf.variableGrads()` probe covering perception,
 * dense matMul, pooling, and Sliced OT sort ops before starting training.
 */
export async function probeBackendGradients(tf, { includeSort = true } = {}) {
  const weights = tf.tidy(() =>
    tf.variable(tf.randomNormal([3, 3, 1, 2], 0, 0.2, "float32", 11)),
  );
  const kernel4 = tf.ones([3, 3, 1, 1]);
  const sample = tf.randomNormal([1, 8, 8, 1], 0, 0.5, "float32", 12);
  let result = null;
  try {
    result = tf.tidy(() => {
      const gradResult = tf.variableGrads(() => {
        const padded = periodicPad2d(tf, sample, 1);
        const depth = tf.depthwiseConv2d(padded, kernel4, 1, "valid");
        const conv = tf
          .conv2d(periodicPad2d(tf, depth, 1), weights, 1, "valid")
          .relu();
        const pooled = tf.avgPool(conv, 2, 2, "valid");
        const flat = pooled.reshape([2, -1]);
        const transformed = includeSort ? sort1dDifferentiable(tf, flat) : flat;
        return transformed.clipByValue(-2, 2).square().mean();
      }, [weights]);
      return {
        value: gradResult.value,
        grad: gradResult.grads[weights.name],
      };
    });
    const lossData = await result.value.data();
    const gradData = await result.grad.data();
    if (
      !Number.isFinite(lossData[0]) ||
      !gradData.length ||
      !Array.prototype.some.call(gradData, (v) => Number.isFinite(v))
    ) {
      throw new Error("Backend gradient probe produced invalid values.");
    }
    return true;
  } finally {
    try {
      result?.value?.dispose();
      result?.grad?.dispose();
      weights.dispose();
      kernel4.dispose();
      sample.dispose();
    } catch {
      // Ignore cleanup errors during failed backend probes.
    }
  }
}

/**
 * Probes `webgpu` first with a tiny `tf.variableGrads()` forward+backward test,
 * automatically falling back to `webgl` if any gradient op is unsupported or fails.
 */
export async function selectTrainingBackend(
  tfOverride = null,
  {
    preferred = ["webgpu", "webgl"],
    includeSortProbe = true,
    probeFn = probeBackendGradients,
    onStatus = null,
  } = {},
) {
  if (tfOverride) {
    await tfOverride.ready?.();
    configureWebGlMemoryGuard(tfOverride);
    const active = tfOverride.getBackend?.() || "custom";
    await probeFn(tfOverride, { includeSort: includeSortProbe });
    return {
      tf: tfOverride,
      backend: active,
      fallbackReason: null,
    };
  }

  const tf = await ensureTensorFlow();
  let fallbackReason = null;

  for (const candidate of preferred) {
    if (!tf.findBackendFactory(candidate)) {
      if (candidate === "webgpu") {
        fallbackReason = "WebGPU backend unavailable in this browser";
      }
      continue;
    }
    try {
      onStatus?.(
        `Probing ${candidate.toUpperCase()} backend for TF.js gradients…`,
      );
      await activateTensorFlowBackend([candidate]);
      configureWebGlMemoryGuard(tf);
      await probeFn(tf, { includeSort: includeSortProbe });
      return {
        tf,
        backend: tf.getBackend(),
        fallbackReason,
      };
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      console.warn(
        `TF.js ${candidate} probe failed; trying next backend.`,
        error,
      );
      if (candidate === "webgpu") {
        fallbackReason = `WebGPU fallback to WebGL (${detail})`;
      }
    }
  }

  throw new Error(
    `No compatible GPU backend passed TensorFlow.js gradient verification (${preferred.join(", ")}).`,
  );
}

function targetPatchToTensor4d(tf, patch) {
  return tf.tidy(() => {
    if (patch?.pixels instanceof Float32Array && patch.width && patch.height) {
      const rgb = tf.tensor4d(patch.pixels, [1, patch.height, patch.width, 3]);
      return rgb.mul(2).sub(1);
    }
    if (
      patch?.imageData?.data &&
      patch.imageData.width &&
      patch.imageData.height
    ) {
      return tf.browser
        .fromPixels(patch.imageData)
        .toFloat()
        .div(127.5)
        .sub(1)
        .expandDims(0);
    }
    if (patch?.width && patch?.height) {
      return tf.browser
        .fromPixels(patch)
        .toFloat()
        .div(127.5)
        .sub(1)
        .expandDims(0);
    }
    throw new Error("A cropped target patch is required for NCA training.");
  });
}

function createTrainingSparseLayout(size, seed) {
  if (size >= 8 && size <= 1024 && (size & (size - 1)) === 0) {
    return createSparseLayout(size, seed);
  }
  const random = createRandom(seed);
  const cellCount = size * size;
  const selectedCount = Math.floor(cellCount / 2);
  const inverse = new Uint8Array(cellCount * 4);
  let selected = 0;
  for (let cell = 0; cell < cellCount; cell += 1) {
    if (random() >= (selectedCount - selected) / (cellCount - cell)) continue;
    inverse[cell * 4 + 2] = 255;
    selected += 1;
  }
  return { inverse, random };
}

function resolveWebGlCanvas(tf) {
  try {
    const backend = tf?.backend?.();
    return backend?.gpgpu?.gl?.canvas || null;
  } catch {
    return null;
  }
}

function isWebGlContextLost(tf) {
  try {
    const gl = tf?.backend?.()?.gpgpu?.gl;
    return Boolean(
      gl && typeof gl.isContextLost === "function" && gl.isContextLost(),
    );
  } catch {
    return false;
  }
}

/**
 * Creates a live stateful Texture NCA trainer operating on `[49, 96]` and `[97, 12]`
 * quantized dense weights matching `latent-field-texture-nca-v1` and `TextureNcaRuntime`.
 */
export async function createNcaTrainer(
  tf,
  patch,
  {
    seed = 20261006,
    size = DEFAULT_TRAINING_GRID_SIZE,
    id = "custom-nca",
    name = "Custom Texture",
    engine = "pyramid-patch-ot",
    learningRate = DEFAULT_LEARNING_RATE,
    minLearningRate = MIN_LEARNING_RATE,
    totalSteps = DEFAULT_TRAINING_STEPS,
    poolSize = 32,
    minUnroll = null,
    maxUnroll = null,
    tvWeight = null,
    initialCheckpoint = null,
    resumeState = null,
    loadLayersModel = null,
    onStatus = null,
    onProgress = null,
    bpttMaxNorm = 1,
    emaWarmup = 30,
    emaDecay = 0.98,
    evaluateCheckpoint = null,
  } = {},
) {
  if (!Number.isInteger(size) || size < 16 || size > 128 || size % 8 !== 0) {
    throw new RangeError(
      "Training grid resolution must be 32, 48, 64, or 96 (or 16..128 step 8).",
    );
  }
  configureWebGlMemoryGuard(tf);
  const unrollDefaults = defaultUnrollRange(size);
  const resolvedMinUnroll = Number.isInteger(minUnroll)
    ? minUnroll
    : unrollDefaults.minUnroll;
  const resolvedMaxUnroll = Number.isInteger(maxUnroll)
    ? Math.max(resolvedMinUnroll, maxUnroll)
    : Math.max(resolvedMinUnroll, unrollDefaults.maxUnroll);
  const normalizedEngine = normalizeExtractorEngine(engine);
  const cleanName = sanitizeModelName(resumeState?.name || name);
  const checkpointId = createCheckpointId(resumeState?.id || id);
  const effectiveSeed = Number.isInteger(resumeState?.seed)
    ? resumeState.seed
    : seed;
  const random = createRandom(effectiveSeed);
  const shape = [1, size, size, CHANNELS];
  const resolvedTvWeight = resolveTvWeight(tvWeight, normalizedEngine);
  const baseCheckpoint = initialCheckpoint
    ? validateCheckpoint(initialCheckpoint)
    : null;
  const weightScales =
    resumeState?.weightScales ||
    baseCheckpoint?.layers.map((layer) => layer.scale) ||
    NCA_WEIGHT_SCALES;
  if (
    weightScales.length !== 2 ||
    weightScales.some(
      (scale) => !Number.isFinite(scale) || scale <= 0 || scale > 8,
    )
  ) {
    throw new Error("Invalid training weight scales.");
  }
  const baseCheckpointId =
    resumeState?.baseCheckpointId || baseCheckpoint?.id || null;
  let stepBudget = totalSteps;

  const quant = (input, range, center = 127) =>
    quantizeTensor(tf, input, range, center);

  const filterBytes = [];
  for (let pixel = 0; pixel < 9; pixel += 1) {
    for (let channel = 0; channel < CHANNELS; channel += 1) {
      for (const filter of PERCEPTION_FILTERS) {
        filterBytes.push(filter[pixel] / 8);
      }
    }
  }
  const filters = tf.tensor4d(filterBytes, [3, 3, CHANNELS, 4]);
  const variables = tf.tidy(() => {
    if (
      Array.isArray(resumeState?.weights) &&
      resumeState.weights.length === 2
    ) {
      return [
        tf.variable(tf.tensor2d(resumeState.weights[0], [49, 96])),
        tf.variable(tf.tensor2d(resumeState.weights[1], [97, 12])),
      ];
    }
    if (baseCheckpoint) {
      return baseCheckpoint.layers.map((layer) =>
        tf.variable(tf.tensor2d(layer.coefficients, layer.shape)),
      );
    }
    return [
      tf.variable(tf.randomNormal([49, 96], 0, 0.22, "float32", effectiveSeed)),
      tf.variable(
        tf.concat(
          [
            tf.zeros([96, 12]),
            tf.randomNormal([1, 12], 0, 0.025, "float32", effectiveSeed + 1),
          ],
          0,
        ),
      ),
    ];
  });
  const optimizer = tf.train.adam(learningRate);

  const targetRgb = targetPatchToTensor4d(tf, patch);
  let extractor;
  try {
    extractor = await createFeatureExtractor(tf, targetRgb, {
      engine: normalizedEngine,
      seed: effectiveSeed,
      sampleSize: size,
      loadLayersModel,
      onStatus,
      onProgress,
    });
  } catch (error) {
    filters.dispose();
    targetRgb.dispose();
    for (const variable of variables) variable.dispose();
    optimizer.dispose();
    throw error;
  }

  const effectivePoolSize =
    Array.isArray(resumeState?.pool) && resumeState.pool.length > 0
      ? resumeState.pool.length
      : poolSize;
  const pool = Array.from({ length: effectivePoolSize }, (_, index) =>
    Array.isArray(resumeState?.pool) &&
    resumeState.pool[index] instanceof Float32Array &&
    resumeState.pool[index].length === size * size * CHANNELS
      ? tf.tensor4d(resumeState.pool[index], shape)
      : tf.zeros(shape),
  );
  const layouts = Array.from({ length: 2 }, (_, index) =>
    createTrainingSparseLayout(size, effectiveSeed + index),
  );

  let iteration = Number.isInteger(resumeState?.iteration)
    ? resumeState.iteration
    : 0;
  let lastLoss = Number.isFinite(Number(resumeState?.loss))
    ? Number(resumeState.loss)
    : null;
  let disposed = false;
  let contextLost = false;
  let stableTensorCount = null;
  let highDeltaStreak = 0;
  const emaWeights = tf.tidy(() => variables.map((variable, index) =>
    tf.variable(resumeState?.emaWeights?.[index]
      ? tf.tensor2d(resumeState.emaWeights[index], variable.shape)
      : variable.clone(), false),
  ));
  let emaReady = Boolean(resumeState?.emaReady);
  let validatedIteration = -1;
  const contrast = tf.tidy(() => [
    rgbContrast(tf, targetRgb).dataSync()[0],
    rgbContrast(tf, tf.avgPool(targetRgb, 4, 4, "valid")).dataSync()[0],
  ]);
  const selector = createValidatedCheckpointSelector({
    minContrast: Math.min(0.015, contrast[0] * 0.2),
    minCoarseContrast: Math.min(0.01, contrast[1] * 0.15),
    initial: resumeState?.bestValidated || null,
    evaluate: evaluateCheckpoint || ((checkpoint) => evaluateQuantizedCheckpoint(tf, checkpoint, { extractor })),
  });

  if (iteration > 0) {
    // Advance PRNG cleanly so continuation samples varied pool entries/damages.
    for (let k = 0; k < Math.min(iteration, 64); k += 1) random();
  }

  const glCanvas = resolveWebGlCanvas(tf);
  const onContextLost = () => {
    contextLost = true;
  };
  glCanvas?.addEventListener?.("webglcontextlost", onContextLost);

  const perceive = (state) => {
    const [batch, height, width] = state.shape;
    return quant(
      tf
        .depthwiseConv2d(periodicPad2d(tf, state, 1), filters, 1, "valid")
        .reshape([batch, height, width, CHANNELS, 4])
        .transpose([0, 1, 2, 4, 3])
        .reshape([batch, height, width, 48]),
      4,
    );
  };

  const prepareWeights = (weights = variables) => weights.map((weight, index) => {
    const scale = weightScales[index];
    const values = quant(weight, scale).div(scale);
    const [length, columns] = weight.shape;
    const rows = length - 1;
    return {
      scale, rows, columns,
      kernel: values.slice([0, 0], [rows, columns]),
      bias: values.slice([rows, 0], [1, columns]),
    };
  });

  const dense = (input, { rows, columns, kernel, bias, scale }, hidden) => {
    const output = tf
      .matMul(input.reshape([-1, rows]), kernel)
      .add(bias)
      .mul(scale);
    return quant(output, hidden ? 2 : 4, hidden ? 0 : 127).reshape([
      ...input.shape.slice(0, 3),
      columns,
    ]);
  };

  const step = (state, mask, prepared = prepareWeights()) => {
    const hidden = dense(perceive(state), prepared[0], true);
    const delta = dense(hidden, prepared[1], false);
    return quant(state.add(delta.mul(mask)), 4);
  };

  const lossFor = (state) => {
    const rgbRaw = state.slice([0, 0, 0, 0], [-1, -1, -1, 3]);
    const rgb = straightThroughRgbClamp(tf, rgbRaw);
    const styleLoss = extractor.loss(rgb);
    const stateOverflow = state.abs().sub(1.7).relu().square().mean().mul(0.01);
    const rgbOverflow = rgbRaw.abs().sub(0.98).relu().square().mean().mul(0.2);
    let total = styleLoss.add(stateOverflow).add(rgbOverflow);
    if (resolvedTvWeight > 0) {
      const [batch, height, width] = rgb.shape;
      const shiftX = tf.concat(
        [
          rgb.slice([0, 0, 1, 0], [batch, height, width - 1, 3]),
          rgb.slice([0, 0, 0, 0], [batch, height, 1, 3]),
        ],
        2,
      );
      const shiftY = tf.concat(
        [
          rgb.slice([0, 1, 0, 0], [batch, height - 1, width, 3]),
          rgb.slice([0, 0, 0, 0], [batch, 1, width, 3]),
        ],
        1,
      );
      const tvLoss = rgb
        .sub(shiftX)
        .square()
        .mean()
        .add(rgb.sub(shiftY).square().mean())
        .mul(0.5 * resolvedTvWeight);
      total = total.add(tvLoss);
    }
    return total;
  };

  const makeMask = () => {
    const data = new Float32Array(2 * size * size);
    for (let batch = 0; batch < 2; batch += 1) {
      const layout = layouts[batch];
      const dx = Math.floor(layout.random() * size);
      const dy = Math.floor(layout.random() * size);
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          data[batch * size * size + y * size + x] = layout.inverse[
            (((y - dy + size) % size) * size + ((x - dx + size) % size)) * 4 + 2
          ]
            ? 1
            : 0;
        }
      }
    }
    return tf.tensor4d(data, [2, size, size, 1]);
  };

  const damage = (state) =>
    tf.tidy(() => {
      const cx = Math.floor(random() * size);
      const cy = Math.floor(random() * size);
      const radius = size * (0.08 + random() * 0.14);
      const mask = new Float32Array(size * size);
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          const dx = Math.min(Math.abs(x - cx), size - Math.abs(x - cx));
          const dy = Math.min(Math.abs(y - cy), size - Math.abs(y - cy));
          mask[y * size + x] = Math.hypot(dx, dy) > radius ? 1 : 0;
        }
      }
      return state.mul(tf.tensor4d(mask, [1, size, size, 1]));
    });

  return {
    variables,
    step,
    prepareWeights,
    quant,
    lossFor,
    extractor,
    optimizer,
    engine: normalizedEngine,
    backend: tf.getBackend?.() || "tfjs",
    isContextLost: () => contextLost || isWebGlContextLost(tf),
    getIteration: () => iteration,
    getTensorCount: () => tf.memory().numTensors,
    setStepBudget(value) {
      if (disposed) throw new Error("Trainer has been disposed.");
      stepBudget = Math.max(iteration + 1, value);
    },
    async trainIteration() {
      if (disposed) throw new Error("Trainer has been disposed.");
      if (contextLost || isWebGlContextLost(tf)) {
        throw new Error(
          "WebGL context was lost during training. Lower grid size or retry.",
        );
      }

      const currentLr = computeCosineLearningRate(
        iteration,
        stepBudget,
        learningRate,
        minLearningRate,
      );
      optimizer.learningRate = currentLr;

      const first = Math.floor(random() * pool.length);
      const second =
        (first + 1 + Math.floor(random() * (pool.length - 1))) % pool.length;
      const span = Math.max(0, resolvedMaxUnroll - resolvedMinUnroll);
      const unroll = resolvedMinUnroll + Math.floor(random() * (span + 1));
      let finalState = null;

      const result = tf.tidy(() => {
        const initial = iteration % 8 === 0 ? tf.zeros(shape) : pool[first];
        const other =
          iteration >= 8 && iteration % 4 === 0
            ? damage(pool[second])
            : pool[second];
        const { value, grads } = tf.variableGrads(() => {
          // Stay inside the tape so every use contributes to the same live weights.
          const prepared = prepareWeights();
          let state = tf.concat([initial, other], 0);
          for (let index = 0; index < unroll; index += 1) {
            state = boundPerSampleGradients(tf, step(state, makeMask(), prepared), bpttMaxNorm);
          }
          finalState = tf.keep(state);
          return lossFor(state);
        }, variables);

        optimizer.applyGradients(normalizeParameterGradients(tf, grads));
        for (let index = 0; index < variables.length; index += 1) {
          variables[index].assign(
            variables[index].clipByValue(
              (-127 * weightScales[index]) / 255,
              (128 * weightScales[index]) / 255,
            ),
          );
        }
        if (iteration + 1 >= emaWarmup) {
          for (let index = 0; index < variables.length; index++) {
            emaWeights[index].assign(emaReady
              ? emaWeights[index].mul(emaDecay).add(variables[index].mul(1 - emaDecay))
              : variables[index]);
          }
          emaReady = true;
        }
        return value;
      });

      try {
        lastLoss = (await result.data())[0];
        if (!Number.isFinite(lastLoss)) {
          throw new Error("Training loss diverged (non-finite value).");
        }
        const states = tf.split(finalState, 2, 0);
        pool[first].dispose();
        pool[second].dispose();
        [pool[first], pool[second]] = states;
        iteration += 1;

        const tensors = tf.memory().numTensors;
        if (iteration === 2) {
          stableTensorCount = tensors;
        }
        const tensorDelta =
          stableTensorCount === null ? 0 : tensors - stableTensorCount;
        if (tensorDelta > 16) {
          highDeltaStreak += 1;
        } else {
          highDeltaStreak = 0;
        }

        return {
          iteration,
          loss: lastLoss,
          learningRate: currentLr,
          unroll,
          tensors,
          tensorDelta,
          leakWarning:
            highDeltaStreak >= 3
              ? `Tensor count grew by +${tensorDelta} above baseline (${tensors} active).`
              : null,
        };
      } finally {
        try {
          result.dispose();
          finalState?.dispose();
        } catch {
          // Ignore disposal errors if context was lost mid-step.
        }
      }
    },
    async exportResumeState() {
      const weights = [];
      const weightSnapshots = variables.map((variable) => variable.clone());
      try {
        for (const snap of weightSnapshots) {
          weights.push(new Float32Array(await snap.data()));
        }
      } finally {
        for (const snap of weightSnapshots) {
          try {
            snap.dispose();
          } catch {
            // Ignore cleanup errors on lost contexts.
          }
        }
      }
      const poolSnapshots = pool.map((entry) => entry.clone());
      const exportedPool = [];
      try {
        for (const entry of poolSnapshots) {
          exportedPool.push(new Float32Array(await entry.data()));
        }
      } finally {
        for (const entry of poolSnapshots) {
          try {
            entry.dispose();
          } catch {
            // Ignore cleanup errors on lost contexts.
          }
        }
      }
      return {
        id: checkpointId,
        name: cleanName,
        engine: normalizedEngine,
        size,
        seed: effectiveSeed,
        iteration,
        loss: lastLoss,
        weightScales: [...weightScales],
        baseCheckpointId,
        weights,
        pool: exportedPool,
        emaWeights: await Promise.all(emaWeights.map(async (weight) => new Float32Array(await weight.data()))),
        emaReady,
        bestValidated: selector.getBest(),
      };
    },
    async checkpoint(weights = variables) {
      const layers = [];
      // Snapshot both dense layers together before asynchronous GPU readback.
      const snapshots = weights.map((variable) => variable.clone());
      try {
        for (let index = 0; index < snapshots.length; index += 1) {
          const values = await snapshots[index].data();
          layers.push({
            shape: [...snapshots[index].shape],
            scale: weightScales[index],
            weights: Array.from(
              quantizeWeightsToBytes(values, weightScales[index]),
            ),
          });
        }
      } finally {
        for (const snapshot of snapshots) {
          try {
            snapshot.dispose();
          } catch {
            // Ignore cleanup errors on lost contexts.
          }
        }
      }

      const checkpoint = {
        format: PROFILE,
        id: checkpointId,
        name: cleanName,
        source: {
          objective: normalizedEngine,
          initialization: baseCheckpointId
            ? "pretrained-NCA"
            : "random-first-layer-zero-output-layer",
          initial_checkpoint_id: baseCheckpointId,
          trained_steps: iteration,
          target_size: targetRgb.shape.slice(1, 3),
          quantization: "RGBA8-STE",
        },
        startup: {
          seedState: "zeros",
          noiseStd: 0,
          seed: Number.isInteger(effectiveSeed) ? effectiveSeed >>> 0 : 1,
          gridSize: 128,
          previewSteps: 96,
        },
        layers,
      };
      validateCheckpoint(checkpoint);
      return {
        checkpoint,
        training: {
          seed: effectiveSeed,
          size,
          iteration,
          loss: lastLoss,
          engine: normalizedEngine,
          weightScales: [...weightScales],
          baseCheckpointId,
        },
      };
    },
    async validatedCheckpoint() {
      if (validatedIteration !== iteration) {
        await selector.consider(await this.checkpoint(), { kind: "live", iteration });
        if (emaReady)
          await selector.consider(await this.checkpoint(emaWeights), { kind: "ema", iteration });
        validatedIteration = iteration;
      }
      const best = selector.getBest();
      return {
        ...best,
        checkpoint: {
          ...best.checkpoint,
          source: { ...best.checkpoint.source, validation: best.validation },
        },
        training: { ...best.training, iteration, loss: lastLoss },
      };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      glCanvas?.removeEventListener?.("webglcontextlost", onContextLost);
      for (const tensor of [...variables, ...emaWeights, ...pool, filters, targetRgb]) {
        try {
          tensor.dispose();
        } catch {
          // Ignore disposal failures if GPU context was lost.
        }
      }
      selector.dispose();
      try {
        extractor?.dispose?.();
      } catch {
        // Ignore extractor cleanup errors.
      }
      try {
        optimizer.dispose();
      } catch {
        // Ignore optimizer cleanup errors.
      }
    },
  };
}

function yieldControl() {
  return new Promise((resolve) => {
    if (typeof globalThis.requestAnimationFrame === "function") {
      globalThis.requestAnimationFrame(() => resolve());
    } else {
      globalThis.setTimeout(resolve, 0);
    }
  });
}

/**
 * Runs an interactive pause/resume/stop Texture NCA training session (optionally
 * continuing from a saved `resumeState`) inside an exclusive GPU lifecycle.
 */
export async function runNcaTrainingSession({
  patch,
  gridSize = DEFAULT_TRAINING_GRID_SIZE,
  engine = "pyramid-patch-ot",
  name = "Custom Texture",
  maxIterations = DEFAULT_TRAINING_STEPS,
  previewInterval = 25,
  seed = 20261006,
  initialCheckpoint = null,
  resumeState = null,
  trainingState = null,
  retainTrainer = false,
  extraSteps = null,
  totalSteps = null,
  tf = null,
  selectBackend = selectTrainingBackend,
  createTrainerImpl = createNcaTrainer,
  renderPreview = null,
  onProgress = null,
  onStatus = null,
  setSession = null,
} = {}) {
  let stopRequested = false;
  let paused = false;
  let resumeResolver = null;
  const startedAt = performance.now();

  const waitWhilePaused = () => {
    if (!paused || stopRequested) return Promise.resolve();
    return new Promise((resolve) => {
      resumeResolver = resolve;
    });
  };

  const sessionHandle = {
    stop() {
      stopRequested = true;
      paused = false;
      resumeResolver?.();
      resumeResolver = null;
    },
    pause() {
      if (stopRequested || paused) return false;
      paused = true;
      return true;
    },
    resume() {
      if (!paused || stopRequested) return false;
      paused = false;
      resumeResolver?.();
      resumeResolver = null;
      return true;
    },
    isPaused: () => paused,
    isStopped: () => stopRequested,
  };
  setSession?.(sessionHandle);

  const normalizedEngine = normalizeExtractorEngine(
    resumeState?.engine || engine,
  );
  if (trainingState?.isDisposed())
    throw new Error("Training state has been released. Start a new run.");
  const startStep =
    trainingState?.trainer.getIteration() ||
    (Number.isInteger(resumeState?.iteration) ? resumeState.iteration : 0);
  const stepsToRun = Number.isInteger(extraSteps)
    ? Math.max(1, extraSteps)
    : Math.max(1, Number(maxIterations) || DEFAULT_TRAINING_STEPS);
  const targetTotalSteps = Number.isInteger(totalSteps)
    ? Math.max(startStep + stepsToRun, totalSteps)
    : startStep + stepsToRun;

  const {
    tf: activeTf,
    backend,
    fallbackReason,
  } = trainingState ||
  (await selectBackend(tf, {
    includeSortProbe: normalizedEngine !== "fast-random-gram",
    onStatus,
  }));
  if (trainingState && activeTf.getBackend() !== backend) {
    await activeTf.setBackend(backend);
    await activeTf.ready();
  }

  if (fallbackReason) {
    onStatus?.(fallbackReason);
  }
  onProgress?.({
    stage: "prepare",
    backend,
    step: startStep,
    loss: Number.isFinite(resumeState?.loss) ? resumeState.loss : NaN,
    progress: startStep > 0 ? (startStep / targetTotalSteps) * 100 : 1,
    tensors: activeTf.memory?.().numTensors ?? 0,
  });

  const runSuffix = Date.now().toString(36).slice(-5);
  const trainer =
    trainingState?.trainer ||
    (await createTrainerImpl(activeTf, patch, {
      seed,
      size: resumeState?.size || gridSize,
      id: resumeState?.id || `${name}-${runSuffix}`,
      name: resumeState?.name || name,
      engine: normalizedEngine,
      totalSteps: targetTotalSteps,
      initialCheckpoint,
      resumeState,
      onStatus,
      onProgress: (info) => {
        if (info?.stage === "download") {
          onProgress?.({
            stage: "download",
            backend,
            step: startStep,
            progress: Math.round((info.fraction || 0) * 10),
            statusText: `Downloading MobileNet features (${Math.round((info.fraction || 0) * 100)}%)…`,
          });
        }
      },
    }));
  let released = false;
  const liveState = trainingState || {
    tf: activeTf,
    backend,
    trainer,
    isDisposed: () => released,
    dispose() {
      if (released) return;
      released = true;
      trainer.dispose();
    },
  };
  trainer.setStepBudget(targetTotalSteps);

  let latestExport = null;
  let step = startStep;
  let lastLoss = Number.isFinite(resumeState?.loss) ? resumeState.loss : NaN;
  let smoothedStepMs = NaN;
  let leakWarned = false;
  let completed = false;

  try {
    for (let i = 0; i < stepsToRun && !stopRequested; i += 1) {
      if (paused) {
        onProgress?.({
          stage: "paused",
          backend,
          step,
          loss: lastLoss,
          stepMs: smoothedStepMs,
          elapsedSeconds: (performance.now() - startedAt) / 1000,
          progress: (step / targetTotalSteps) * 100,
        });
        await waitWhilePaused();
        if (stopRequested) break;
      }

      const iterStart = performance.now();
      const metrics = await trainer.trainIteration();
      const iterMs = performance.now() - iterStart;
      step = metrics.iteration;
      lastLoss = metrics.loss;
      smoothedStepMs = Number.isFinite(smoothedStepMs)
        ? smoothedStepMs * 0.8 + iterMs * 0.2
        : iterMs;

      if (metrics.leakWarning && !leakWarned) {
        leakWarned = true;
        onStatus?.(metrics.leakWarning);
      }

      // Report completed updates before validating fresh checkpoint rollouts.
      onProgress?.({
        stage: "iteration",
        backend,
        step,
        totalSteps: targetTotalSteps,
        stepMs: smoothedStepMs,
        elapsedSeconds: (performance.now() - startedAt) / 1000,
        progress: (step / targetTotalSteps) * 100,
        tensors: metrics.tensors,
      });

      let previewResult = null;
      const shouldSnapshot =
        step === startStep + 1 ||
        step % previewInterval === 0 ||
        i + 1 >= stepsToRun;
      if (shouldSnapshot) {
        onStatus?.("Validating quantized fresh-start checkpoints…");
        latestExport = await trainer.validatedCheckpoint();
        const selected = latestExport.validation;
        onStatus?.(`Preview: validated best ${selected.kind === "ema" ? "EMA" : "live"} checkpoint from step ${selected.iteration}.`);
        if (typeof renderPreview === "function") {
          previewResult = await renderPreview(latestExport.checkpoint, {
            step,
            final: false,
          });
        }
      }

      onProgress?.({
        stage: "train",
        backend,
        step,
        totalSteps: targetTotalSteps,
        loss: lastLoss,
        stepMs: smoothedStepMs,
        elapsedSeconds: (performance.now() - startedAt) / 1000,
        progress: (step / targetTotalSteps) * 100,
        tensors: metrics.tensors,
        tensorDelta: metrics.tensorDelta,
        leakWarning: metrics.leakWarning,
        previewCanvas: previewResult?.canvas || null,
      });

      await yieldControl();
    }

    if (
      step > 0 &&
      (!latestExport || latestExport.training.iteration !== step)
    ) {
      latestExport = await trainer.validatedCheckpoint();
    }

    let finalPreview = null;
    if (latestExport?.checkpoint && typeof renderPreview === "function") {
      finalPreview = await renderPreview(latestExport.checkpoint, {
        step,
        final: true,
      });
    }

    const nextResumeState =
      step > 0 ? await trainer.exportResumeState() : resumeState;

    completed = true;
    return {
      checkpoint: latestExport?.checkpoint || null,
      validation: latestExport?.validation || null,
      resumeState: nextResumeState,
      trainingState: retainTrainer && step > 0 ? liveState : null,
      step,
      totalSteps: targetTotalSteps,
      loss: lastLoss,
      stepMs: smoothedStepMs,
      elapsedSeconds: (performance.now() - startedAt) / 1000,
      backend,
      engine: normalizedEngine,
      stopped: stopRequested,
      collapsed: Boolean(finalPreview?.variance?.collapsed),
      variance: finalPreview?.variance || null,
      previewDataUrl: finalPreview?.dataUrl || "",
    };
  } finally {
    if (!retainTrainer || !completed || step === 0) liveState.dispose();
  }
}
