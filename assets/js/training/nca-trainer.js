import {
  CHANNELS,
  PROFILE,
  createRandom,
  createSparseLayout,
  validateCheckpoint,
} from "../models/neural-growth/reference.js";
import { sanitizeModelName } from "../core/utils.js";
import {
  activateTensorFlowBackend,
  ensureTensorFlow,
} from "./tf-runtime.js";
import {
  createFeatureExtractor,
  normalizeExtractorEngine,
  periodicPad2d,
  sort1dDifferentiable,
} from "./nca-feature-extractors.js";

export const NCA_WEIGHT_SCALES = Object.freeze([4, 2]);
const PERCEPTION_FILTERS = Object.freeze([
  [0, 0, 0, 0, 8, 0, 0, 0, 0],
  [-1, 0, 1, -2, 0, 2, -1, 0, 1],
  [-1, -2, -1, 0, 0, 0, 1, 2, 1],
  [1, 2, 1, 2, -12, 2, 1, 2, 1],
]);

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
        const conv = tf.conv2d(periodicPad2d(tf, depth, 1), weights, 1, "valid").relu();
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
      onStatus?.(`Probing ${candidate.toUpperCase()} backend for TF.js gradients…`);
      await activateTensorFlowBackend([candidate]);
      await probeFn(tf, { includeSort: includeSortProbe });
      return {
        tf,
        backend: tf.getBackend(),
        fallbackReason,
      };
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      console.warn(`TF.js ${candidate} probe failed; trying next backend.`, error);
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
    if (patch?.imageData?.data && patch.imageData.width && patch.imageData.height) {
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
    return Boolean(gl && typeof gl.isContextLost === "function" && gl.isContextLost());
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
    size = 64,
    id = "custom-nca",
    name = "Custom Texture",
    engine = "pyramid-patch-ot",
    learningRate = 0.0012,
    poolSize = 16,
    minUnroll = 16,
    maxUnroll = 28,
    loadLayersModel = null,
    onStatus = null,
    onProgress = null,
  } = {},
) {
  if (!Number.isInteger(size) || size < 16 || size > 128 || size % 8 !== 0) {
    throw new RangeError("Training grid resolution must be 48, 64, or 96 (or 16..128 step 8).");
  }
  const normalizedEngine = normalizeExtractorEngine(engine);
  const cleanName = sanitizeModelName(name);
  const checkpointId = createCheckpointId(id);
  const random = createRandom(seed);
  const shape = [1, size, size, CHANNELS];

  const quantize = tf.customGrad((input) => ({
    value: input.add(0.5).floor(),
    gradFunc: (gradient) => gradient,
  }));
  const quant = (input, range, center = 127) =>
    quantize(input.div(range).mul(255).add(center).clipByValue(0, 255))
      .sub(center)
      .div(255)
      .mul(range);

  const filterBytes = [];
  for (let pixel = 0; pixel < 9; pixel += 1) {
    for (let channel = 0; channel < CHANNELS; channel += 1) {
      for (const filter of PERCEPTION_FILTERS) {
        filterBytes.push(filter[pixel] / 8);
      }
    }
  }
  const filters = tf.tensor4d(filterBytes, [3, 3, CHANNELS, 4]);
  const variables = tf.tidy(() => [
    tf.variable(tf.randomNormal([49, 96], 0, 0.22, "float32", seed)),
    tf.variable(
      tf.concat(
        [
          tf.zeros([96, 12]),
          tf.randomNormal([1, 12], 0, 0.025, "float32", seed + 1),
        ],
        0,
      ),
    ),
  ]);
  const optimizer = tf.train.adam(learningRate);

  const targetRgb = targetPatchToTensor4d(tf, patch);
  let extractor;
  try {
    extractor = await createFeatureExtractor(tf, targetRgb, {
      engine: normalizedEngine,
      seed,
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

  const pool = Array.from({ length: poolSize }, () => tf.zeros(shape));
  const layouts = Array.from({ length: 2 }, (_, index) =>
    createTrainingSparseLayout(size, seed + index),
  );

  let iteration = 0;
  let lastLoss = null;
  let disposed = false;
  let contextLost = false;
  let stableTensorCount = null;
  let highDeltaStreak = 0;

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

  const dense = (input, weights, scale, hidden) => {
    const rows = weights.shape[0] - 1;
    const columns = weights.shape[1];
    const values = quant(weights, scale).div(scale);
    const output = tf
      .matMul(input.reshape([-1, rows]), values.slice([0, 0], [rows, columns]))
      .add(values.slice([rows, 0], [1, columns]))
      .mul(scale);
    return quant(output, hidden ? 2 : 4, hidden ? 0 : 127).reshape([
      ...input.shape.slice(0, 3),
      columns,
    ]);
  };

  const step = (state, mask) => {
    const hidden = dense(perceive(state), variables[0], NCA_WEIGHT_SCALES[0], true);
    const delta = dense(hidden, variables[1], NCA_WEIGHT_SCALES[1], false);
    return quant(state.add(delta.mul(mask)), 4);
  };

  const lossFor = (state) => {
    const rgbRaw = state.slice([0, 0, 0, 0], [-1, -1, -1, 3]);
    const rgb = rgbRaw.clipByValue(-1, 1);
    const styleLoss = extractor.loss(rgb);
    const stateOverflow = state.abs().sub(1.7).relu().square().mean().mul(0.01);
    const rgbOverflow = rgbRaw.abs().sub(0.95).relu().square().mean().mul(0.05);
    return styleLoss.add(stateOverflow).add(rgbOverflow);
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
    quant,
    lossFor,
    extractor,
    engine: normalizedEngine,
    backend: tf.getBackend?.() || "tfjs",
    isContextLost: () => contextLost || isWebGlContextLost(tf),
    async trainIteration() {
      if (disposed) throw new Error("Trainer has been disposed.");
      if (contextLost || isWebGlContextLost(tf)) {
        throw new Error(
          "WebGL context was lost during training. Lower grid size or retry.",
        );
      }

      const first = Math.floor(random() * pool.length);
      const second =
        (first + 1 + Math.floor(random() * (pool.length - 1))) % pool.length;
      const span = Math.max(0, maxUnroll - minUnroll);
      const unroll = minUnroll + Math.floor(random() * (span + 1));
      let finalState = null;

      const result = tf.tidy(() => {
        const initial = iteration % 8 === 0 ? tf.zeros(shape) : pool[first];
        const other = iteration % 4 === 0 ? damage(pool[second]) : pool[second];
        const { value, grads } = tf.variableGrads(() => {
          let state = tf.concat([initial, other], 0);
          for (let index = 0; index < unroll; index += 1) {
            state = step(state, makeMask());
          }
          finalState = tf.keep(state);
          return lossFor(state);
        }, variables);

        const gradList = Object.values(grads);
        const norm = tf
          .addN(gradList.map((gradient) => gradient.square().sum()))
          .sqrt()
          .add(1e-8);
        const clipped = Object.fromEntries(
          Object.entries(grads).map(([varName, gradient]) => [
            varName,
            gradient.div(norm.maximum(1)),
          ]),
        );
        optimizer.applyGradients(clipped);
        for (let index = 0; index < variables.length; index += 1) {
          variables[index].assign(
            variables[index].clipByValue(
              (-127 * NCA_WEIGHT_SCALES[index]) / 255,
              (128 * NCA_WEIGHT_SCALES[index]) / 255,
            ),
          );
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
    async checkpoint() {
      const layers = [];
      // Snapshot both dense layers together before asynchronous GPU readback.
      const snapshots = variables.map((variable) => variable.clone());
      try {
        for (let index = 0; index < snapshots.length; index += 1) {
          const values = await snapshots[index].data();
          layers.push({
            shape: [...snapshots[index].shape],
            scale: NCA_WEIGHT_SCALES[index],
            weights: Array.from(
              quantizeWeightsToBytes(values, NCA_WEIGHT_SCALES[index]),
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
        startup: {
          seedState: "zeros",
          noiseStd: 0,
          seed: Number.isInteger(seed) ? seed >>> 0 : 1,
          gridSize: 128,
          previewSteps: 96,
        },
        layers,
      };
      validateCheckpoint(checkpoint);
      return {
        checkpoint,
        training: {
          seed,
          size,
          iteration,
          loss: lastLoss,
          engine: normalizedEngine,
          weightScales: NCA_WEIGHT_SCALES,
        },
      };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      glCanvas?.removeEventListener?.("webglcontextlost", onContextLost);
      for (const tensor of [...variables, ...pool, filters, targetRgb]) {
        try {
          tensor.dispose();
        } catch {
          // Ignore disposal failures if GPU context was lost.
        }
      }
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
 * Runs an interactive pause/resume/stop Texture NCA training session inside a GPU
 * lifecycle, surfacing telemetry, live preview checkpoints, and leak warnings.
 */
export async function runNcaTrainingSession({
  patch,
  gridSize = 64,
  engine = "pyramid-patch-ot",
  name = "Custom Texture",
  maxIterations = 300,
  previewInterval = 25,
  seed = 20261006,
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

  const normalizedEngine = normalizeExtractorEngine(engine);
  const {
    tf: activeTf,
    backend,
    fallbackReason,
  } = await selectBackend(tf, {
    includeSortProbe: normalizedEngine !== "fast-random-gram",
    onStatus,
  });

  if (fallbackReason) {
    onStatus?.(fallbackReason);
  }
  onProgress?.({
    stage: "prepare",
    backend,
    step: 0,
    progress: 1,
    tensors: activeTf.memory?.().numTensors ?? 0,
  });

  const runSuffix = Date.now().toString(36).slice(-5);
  const trainer = await createTrainerImpl(activeTf, patch, {
    seed,
    size: gridSize,
    id: `${name}-${runSuffix}`,
    name,
    engine: normalizedEngine,
    onStatus,
    onProgress: (info) => {
      if (info?.stage === "download") {
        onProgress?.({
          stage: "download",
          backend,
          step: 0,
          progress: Math.round((info.fraction || 0) * 10),
          statusText: `Downloading MobileNet features (${Math.round((info.fraction || 0) * 100)}%)…`,
        });
      }
    },
  });

  let latestExport = null;
  let step = 0;
  let lastLoss = NaN;
  let smoothedStepMs = NaN;
  let leakWarned = false;

  try {
    for (let i = 0; i < maxIterations && !stopRequested; i += 1) {
      if (paused) {
        onProgress?.({
          stage: "paused",
          backend,
          step,
          loss: lastLoss,
          stepMs: smoothedStepMs,
          elapsedSeconds: (performance.now() - startedAt) / 1000,
          progress: (step / maxIterations) * 100,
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

      let previewResult = null;
      const shouldSnapshot =
        step === 1 || step % previewInterval === 0 || i + 1 >= maxIterations;
      if (shouldSnapshot && typeof renderPreview === "function") {
        latestExport = await trainer.checkpoint();
        previewResult = await renderPreview(latestExport.checkpoint, {
          step,
          final: false,
        });
      }

      onProgress?.({
        stage: "train",
        backend,
        step,
        loss: lastLoss,
        stepMs: smoothedStepMs,
        elapsedSeconds: (performance.now() - startedAt) / 1000,
        progress: (step / maxIterations) * 100,
        tensors: metrics.tensors,
        tensorDelta: metrics.tensorDelta,
        leakWarning: metrics.leakWarning,
        previewCanvas: previewResult?.canvas || null,
      });

      await yieldControl();
    }

    if (step > 0 && (!latestExport || latestExport.training.iteration !== step)) {
      latestExport = await trainer.checkpoint();
    }

    let finalVariance = null;
    if (latestExport?.checkpoint && typeof renderPreview === "function") {
      const previewResult = await renderPreview(latestExport.checkpoint, {
        step,
        final: true,
      });
      finalVariance = previewResult?.variance || null;
    }

    return {
      checkpoint: latestExport?.checkpoint || null,
      step,
      loss: lastLoss,
      stepMs: smoothedStepMs,
      elapsedSeconds: (performance.now() - startedAt) / 1000,
      backend,
      engine: normalizedEngine,
      stopped: stopRequested,
      collapsed: Boolean(finalVariance?.collapsed),
      variance: finalVariance,
    };
  } finally {
    trainer.dispose();
  }
}
