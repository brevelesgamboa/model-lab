// On-demand Inception feature previews with explicit graph ownership.
import { ensureTensorFlow } from "../../training/tf-runtime.js";
import { calcTvLoss } from "./tv-loss.js";
import { cachedModelFetch } from "../../core/local-model-cache.js";
import {
  NeuronPreviewCache,
  NEURON_PREVIEW_CACHE_LIMIT,
} from "./neuron-preview-cache.js";
import {
  createFourierImage,
  transformPreview,
  previewSeed,
  NEURON_PREVIEW_SIZE,
  NEURON_PREVIEW_STEPS,
  NEURON_PREVIEW_RECIPE,
} from "./neuron-preview.js";
import {
  INCEPTION_LAYERS,
  INCEPTION_LAYER_CHANNELS,
} from "./inception-layers.js";

function previewDelay(signal) {
  signal?.throwIfAborted();
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, 16);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** Optimize a feature example without reading or changing the simulation. */
export async function generateNeuronPreview(
  model,
  layerName,
  channelIndex,
  size = NEURON_PREVIEW_SIZE,
  steps = NEURON_PREVIEW_STEPS,
  {
    signal,
    beforeStep = () => previewDelay(signal),
    seed = previewSeed(layerName, channelIndex),
    recipe = "fourier",
    onProgress = () => {},
  } = {},
) {
  if (
    !Number.isInteger(size) ||
    size < 2 ||
    !Number.isInteger(steps) ||
    steps < 1
  ) {
    throw new RangeError(
      "Preview size and steps must be positive integers (size >= 2).",
    );
  }
  signal?.throwIfAborted();
  const tf = globalThis.tf || (await ensureTensorFlow());
  await tf.ready();
  const nodeName = INCEPTION_LAYERS[layerName] || layerName;
  // This bundled TF Hub graph accepts [0, 1] and contains its own Mul/Sub.
  // Bare Inception graphs still receive the conventional [-1, 1] input.
  const internalPreprocessing = Boolean(
    model.executor?.graph?.nodes?.["module_apply_default/hub_input/Sub"],
  );
  // Valid-padding reduction blocks need at least 75px to reach Mixed_7b/7c.
  const inferenceSize = Math.max(96, size);
  let parameterization = null;
  let optimizer = null;
  let pixels = null;
  try {
    if (recipe !== "fourier" && recipe !== "pixels")
      throw new RangeError("Unknown neuron preview recipe.");
    parameterization =
      recipe === "fourier"
        ? createFourierImage(tf, size, seed)
        : {
            variable: tf.tidy(() =>
              tf.variable(
                tf.randomUniform([1, size, size, 3], 0.4, 0.6, "float32", seed),
              ),
            ),
            render: (input) => input,
            dispose() {
              this.variable.dispose();
            },
          };
    if (recipe === "fourier") optimizer = tf.train.adam(0.05);
    const variable = parameterization.variable;
    let iteration = 0;
    const valueAndGrad = tf.valueAndGrad((input) => {
      const image = parameterization.render(input);
      const transformed =
        recipe === "fourier"
          ? transformPreview(tf, image, size, iteration, seed)
          : image;
      const resized =
        size === inferenceSize
          ? transformed
          : tf.image.resizeBilinear(transformed, [
              inferenceSize,
              inferenceSize,
            ]);
      const raw = model.execute(
        internalPreprocessing ? resized : resized.mul(2).sub(1),
        nodeName,
      );
      const act = Array.isArray(raw) ? raw[0] : raw;
      const safeCh = Math.max(
        0,
        Math.min(Math.floor(channelIndex), act.shape[3] - 1),
      );
      const feature =
        channelIndex < 0
          ? act.square().mean().add(1e-8).sqrt()
          : act.slice([0, 0, 0, safeCh], [-1, -1, -1, 1]).mean();
      return feature.sub(calcTvLoss(tf, image).mul(0.005));
    });
    for (let step = 0; step < steps; step += 1) {
      iteration = step;
      await beforeStep(step, steps);
      signal?.throwIfAborted();
      const fence = tf.tidy(() => {
        const engine = tf.engine();
        const ownsTape = engine.state.gradientDepth === 0;
        try {
          const { grad } = valueAndGrad(variable);
          if (optimizer) {
            optimizer.applyGradients({ [variable.name]: grad.neg() });
          } else {
            const std = tf.moments(grad).variance.sqrt().add(1e-6);
            variable.assign(
              variable.add(grad.div(std).mul(0.06)).clipByValue(0, 1),
            );
          }
          // Read a scalar after assignment so GPU work cannot accumulate while yielding.
          return variable.mean();
        } catch (error) {
          // TF.js 4.22 retains kept tape tensors when a gradient throws.
          // Only this synchronous, non-nested step owns the tape being freed.
          if (ownsTape && engine.state.gradientDepth === 0) {
            for (const node of engine.state.activeTape || [])
              tf.dispose(node.saved);
            engine.state.activeTape = null;
          }
          throw error;
        }
      });
      try {
        const [mean] = await fence.data();
        if (!Number.isFinite(mean))
          throw new Error("Preview optimization produced non-finite pixels.");
      } finally {
        fence.dispose();
      }
      onProgress(step + 1, steps);
    }
    signal?.throwIfAborted();
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    pixels = tf.tidy(() => parameterization.render(variable).squeeze([0]));
    await tf.browser.toPixels(pixels, canvas);
    signal?.throwIfAborted();
    return canvas.toDataURL("image/webp", 0.85);
  } finally {
    pixels?.dispose();
    optimizer?.dispose();
    parameterization?.dispose();
  }
}

export class NeuronPreviewProvider {
  constructor({
    getInceptionModel = null,
    generatePreview = generateNeuronPreview,
    previewStorage = new NeuronPreviewCache(),
  } = {}) {
    this._getInceptionModel = getInceptionModel;
    this._model = null;
    this._ownsModel = false;
    this._loadingPromise = null;
    this.previewCache = new Map();
    this._generatePreview = generatePreview;
    this._previewQueue = new Map();
    this._previewEntries = new Map();
    this._previewActive = null;
    this.previewErrors = new Map();
    this._previewAttempts = new Set();
    this._previewListeners = new Set();
    this._previewAbort = new AbortController();
    this._previewTask = null;
    this._bundledPreviewTask = null;
    this._savedPreviewTask = null;
    this._previewNamespace = null;
    this._previewCacheEpoch = 0;
    this.previewStorage = previewStorage;
    this._backgroundPreviewJob = null;
    this._backgroundPreviewListeners = new Set();
    this.disposed = false;
  }

  subscribePreviews(listener) {
    this._previewListeners.add(listener);
    return () => this._previewListeners.delete(listener);
  }

  get previewCheckpointId() {
    return this._previewNamespace?.split(":")[0] || "inception-v3";
  }

  onModelReady(model) {
    if (!this.disposed) this._model = model;
  }

  loadBundledPreviews() {
    if (this.disposed || !globalThis.location?.href)
      return Promise.resolve(this.previewCache);
    if (this._bundledPreviewTask) return this._bundledPreviewTask;
    this._bundledPreviewTask = (async () => {
      const base = new URL(
        "../../../../models/inception/previews/",
        import.meta.url,
      );
      const graphUrl = new URL("../model.json", base);
      const [catalogResponse, graphResponse] = await Promise.all([
        fetch(new URL("catalog.json", base)),
        fetch(graphUrl),
      ]);
      if (!catalogResponse.ok || !graphResponse.ok) return this.previewCache;
      const [catalog, graph] = await Promise.all([
        catalogResponse.json(),
        graphResponse.arrayBuffer(),
      ]);
      if (
        catalog.schema !== "inception-v3-preview-catalog-v1" ||
        catalog.recipe !== NEURON_PREVIEW_RECIPE
      )
        return this.previewCache;
      const digest = await crypto.subtle.digest("SHA-256", graph);
      const sha256 = [...new Uint8Array(digest)]
        .map((byte) => byte.toString(16).padStart(2, "0"))
        .join("");
      if (catalog.modelSha256 !== sha256 || this.disposed)
        return this.previewCache;
      if (/^[a-f0-9]{64}$/.test(catalog.checkpointSha256))
        this._previewNamespace = [
          catalog.checkpointSha256,
          sha256,
          NEURON_PREVIEW_RECIPE,
          NEURON_PREVIEW_SIZE,
          NEURON_PREVIEW_STEPS,
        ].join(":");
      for (const entry of catalog.entries) {
        if (
          !Object.hasOwn(INCEPTION_LAYER_CHANNELS, entry.layer) ||
          !Number.isInteger(entry.channel) ||
          entry.channel < -1 ||
          entry.channel >= INCEPTION_LAYER_CHANNELS[entry.layer] ||
          entry.file !== `${entry.layer}-${entry.channel}.webp`
        )
          continue;
        const key = `${entry.layer}_${entry.channel}`;
        if (this.previewCache.has(key)) continue;
        const url = new URL(entry.file, base).href;
        this.previewCache.set(key, url);
        for (const listener of this._previewListeners) listener(key, url);
      }
      return this.previewCache;
    })().catch(() => this.previewCache);
    return this._bundledPreviewTask;
  }

  async loadPreviews() {
    await this.loadBundledPreviews();
    if (this.disposed || !this.previewStorage.enabled) return this.previewCache;
    if (!this._savedPreviewTask) {
      const epoch = this._previewCacheEpoch;
      this._savedPreviewTask = (async () => {
        if (!this._previewNamespace) {
          this.previewStorage.unavailable();
          return;
        }
        const records = await this.previewStorage.load(this._previewNamespace);
        if (this.disposed || epoch !== this._previewCacheEpoch) return;
        for (const { key, url } of records) {
          const split = key.lastIndexOf("_");
          const layer = key.slice(0, split);
          const channel = Number(key.slice(split + 1));
          if (
            !Object.hasOwn(INCEPTION_LAYER_CHANNELS, layer) ||
            channel >= INCEPTION_LAYER_CHANNELS[layer] ||
            this.previewCache.has(key)
          )
            continue;
          this.previewCache.set(key, url);
          for (const listener of this._previewListeners) listener(key, url);
        }
      })();
    }
    await this._savedPreviewTask;
    return this.previewCache;
  }

  async setSavePreviews(enabled) {
    if (!enabled) this.cancelBackgroundPreviews();
    this._previewCacheEpoch += 1;
    this._savedPreviewTask = null;
    this.previewStorage.setEnabled(enabled);
    if (!enabled) return;
    await this.loadPreviews();
    for (const [key, url] of this.previewCache) {
      const split = key.lastIndexOf("_");
      await this.previewStorage.save(
        key,
        url,
        previewSeed(key.slice(0, split), Number(key.slice(split + 1))),
      );
    }
  }

  clearSavedPreviews() {
    this.cancelBackgroundPreviews();
    this._previewCacheEpoch += 1;
    return this.previewStorage.clear();
  }

  get backgroundPreviewStatus() {
    const job = this._backgroundPreviewJob;
    return job
      ? {
          phase: job.phase,
          completed: job.completed,
          total: job.total,
          failed: job.failed,
          current: job.currentKey,
          progress: job.progress,
        }
      : {
          phase: "idle",
          completed: 0,
          total: 0,
          failed: 0,
          current: null,
          progress: 0,
        };
  }

  subscribeBackgroundPreviews(listener) {
    this._backgroundPreviewListeners.add(listener);
    return () => this._backgroundPreviewListeners.delete(listener);
  }

  _notifyBackgroundPreviews() {
    for (const listener of this._backgroundPreviewListeners)
      listener(this.backgroundPreviewStatus);
  }

  pauseBackgroundPreviews(paused = true) {
    const job = this._backgroundPreviewJob;
    if (!job || !["running", "paused"].includes(job.phase)) return;
    job.phase = paused ? "paused" : "running";
    this._notifyBackgroundPreviews();
  }

  cancelBackgroundPreviews() {
    const job = this._backgroundPreviewJob;
    if (!job || !["running", "paused"].includes(job.phase)) return;
    job.phase = "cancelled";
    job.controller.abort();
    this._notifyBackgroundPreviews();
  }

  startBackgroundPreviews(neurons) {
    const active = this._backgroundPreviewJob;
    if (active && ["running", "paused"].includes(active.phase))
      return active.task;
    if (this.disposed) return Promise.resolve();
    const unique = new Map();
    for (const { layer, channel } of neurons) {
      if (
        Object.hasOwn(INCEPTION_LAYER_CHANNELS, layer) &&
        Number.isInteger(channel) &&
        channel >= -1 &&
        channel < INCEPTION_LAYER_CHANNELS[layer]
      )
        unique.set(`${layer}_${channel}`, { layer, channel });
    }
    if (unique.size > NEURON_PREVIEW_CACHE_LIMIT)
      throw new RangeError("Choose a batch within the preview cache limit.");
    const job = {
      phase: "running",
      controller: new AbortController(),
      completed: 0,
      total: unique.size,
      failed: 0,
      currentKey: null,
      progress: 0,
    };
    this._backgroundPreviewJob = job;
    job.task = (async () => {
      await this.loadPreviews();
      if (!this.previewStorage.enabled || !this.previewStorage.available)
        throw new Error(
          "Enable preview saving before starting a background batch.",
        );
      if ([...unique.keys()].some((key) => !this.previewCache.has(key))) {
        while (job.phase === "paused")
          await previewDelay(job.controller.signal);
        job.controller.signal.throwIfAborted();
        // A failed model download stops the batch once, rather than retrying it
        // separately for every channel in a large range.
        await this.ensureModel();
      }
      for (const [key, { layer, channel }] of unique) {
        const signal = job.controller.signal;
        signal.throwIfAborted();
        while (job.phase === "paused") await previewDelay(signal);
        job.currentKey = key;
        job.progress = 0;
        this._notifyBackgroundPreviews();
        try {
          await this.requestPreview(layer, channel, {
            signal,
            priority: false,
            retry: true,
            onProgress: (step, total) => {
              job.progress = step / total;
              this._notifyBackgroundPreviews();
            },
          });
          signal.throwIfAborted();
          if (!this.previewStorage.available)
            throw new Error("Preview storage became unavailable.");
        } catch (error) {
          if (signal.aborted || !this.previewStorage.available) throw error;
          job.failed += 1;
        }
        job.completed += 1;
        this._notifyBackgroundPreviews();
      }
      job.phase = "complete";
    })()
      .catch(() => {
        job.phase = job.controller.signal.aborted ? "cancelled" : "error";
      })
      .finally(() => {
        job.currentKey = null;
        job.progress = 0;
        if (this._backgroundPreviewJob === job)
          this._notifyBackgroundPreviews();
      });
    this._notifyBackgroundPreviews();
    return job.task;
  }

  _previewEntry(layer, channel, background = false) {
    const key = `${layer}_${channel}`;
    let entry = this._previewEntries.get(key);
    if (!entry || (entry.controller?.signal.aborted && !entry.preempted)) {
      entry = {
        key,
        layer,
        channel,
        background,
        priority: false,
        cacheEpoch: this._previewCacheEpoch,
        waiters: new Set(),
      };
      this._previewEntries.set(key, entry);
      this._previewQueue.set(key, entry);
    }
    entry.background ||= background;
    return entry;
  }

  async requestPreview(
    layer,
    channel,
    { signal, priority = true, retry = false, onProgress } = {},
  ) {
    if (this.disposed || signal?.aborted)
      return Promise.reject(
        signal?.reason || new DOMException("Preview cancelled", "AbortError"),
      );
    if (
      !Object.hasOwn(INCEPTION_LAYER_CHANNELS, layer) ||
      !Number.isInteger(channel) ||
      channel < -1 ||
      channel >= INCEPTION_LAYER_CHANNELS[layer]
    )
      return Promise.reject(
        new RangeError("Unknown InceptionV3 layer or channel."),
      );
    const key = `${layer}_${channel}`;
    if (!this.previewCache.has(key)) await this.loadPreviews();
    if (this.disposed || signal?.aborted)
      throw (
        signal?.reason || new DOMException("Preview cancelled", "AbortError")
      );
    if (this.previewCache.has(key)) {
      const url = this.previewCache.get(key);
      this.previewCache.delete(key);
      this.previewCache.set(key, url);
      void this.previewStorage.save(key, url, previewSeed(layer, channel));
      return Promise.resolve(url);
    }
    if (this.previewErrors.has(key) && !retry)
      return Promise.reject(new Error(this.previewErrors.get(key)));
    this.previewErrors.delete(key);
    const entry = this._previewEntry(layer, channel);
    entry.priority ||= priority;
    const result = new Promise((resolve, reject) => {
      const waiter = { resolve, reject, signal, priority, onProgress };
      waiter.abort = () => {
        entry.waiters.delete(waiter);
        entry.priority = [...entry.waiters].some((item) => item.priority);
        signal?.removeEventListener("abort", waiter.abort);
        reject(
          signal?.reason || new DOMException("Preview cancelled", "AbortError"),
        );
        if (!entry.waiters.size && !entry.background) {
          this._previewQueue.delete(key);
          if (this._previewEntries.get(key) === entry)
            this._previewEntries.delete(key);
          entry.controller?.abort();
        }
      };
      entry.waiters.add(waiter);
      signal?.addEventListener("abort", waiter.abort, { once: true });
    });
    const active = this._previewActive;
    if (priority && active && active !== entry && !active.priority) {
      active.preempted = true;
      active.controller.abort();
    }
    this._startPreviewQueue();
    return result;
  }

  warmArchetypePreviews(archetypes) {
    if (this.disposed) return Promise.resolve(this.previewCache);
    for (const neuron of archetypes) {
      const key = `${neuron.layer}_${neuron.channel}`;
      if (!this.previewCache.has(key) && !this._previewAttempts.has(key))
        this._previewEntry(neuron.layer, neuron.channel, true);
    }
    return this._startPreviewQueue();
  }

  _finishPreview(entry, url, error) {
    if (this._previewEntries.get(entry.key) === entry)
      this._previewEntries.delete(entry.key);
    for (const waiter of entry.waiters) {
      waiter.signal?.removeEventListener("abort", waiter.abort);
      if (error) waiter.reject(error);
      else waiter.resolve(url);
    }
    entry.waiters.clear();
  }

  _startPreviewQueue() {
    if (this._previewTask) return this._previewTask;
    if (!this._previewQueue.size || this.disposed)
      return Promise.resolve(this.previewCache);
    this._previewTask = (async () => {
      await previewDelay(this._previewAbort.signal);
      const model = await this.ensureModel();
      while (this._previewQueue.size && !this.disposed) {
        const entry =
          [...this._previewQueue.values()].find((item) => item.priority) ||
          this._previewQueue.values().next().value;
        this._previewQueue.delete(entry.key);
        this._previewActive = entry;
        entry.preempted = false;
        entry.controller = new AbortController();
        const signal = entry.controller.signal;
        const abort = () => entry.controller.abort();
        this._previewAbort.signal.addEventListener("abort", abort, {
          once: true,
        });
        try {
          const url = await this._generatePreview(
            model,
            entry.layer,
            entry.channel,
            NEURON_PREVIEW_SIZE,
            NEURON_PREVIEW_STEPS,
            {
              signal,
              onProgress: (step, total) => {
                for (const waiter of entry.waiters)
                  waiter.onProgress?.(step, total);
              },
              beforeStep: async () => {
                do {
                  await previewDelay(signal);
                } while (
                  this._getInceptionModel?.()?.isRunning ||
                  this._getInceptionModel?.()?.isOctaveRunning ||
                  (this._backgroundPreviewJob?.currentKey === entry.key &&
                    this._backgroundPreviewJob.phase === "paused" &&
                    !entry.priority) ||
                  (globalThis.document?.hidden &&
                    this._backgroundPreviewJob?.currentKey !== entry.key)
                );
              },
            },
          );
          signal.throwIfAborted();
          if (entry.cacheEpoch === this._previewCacheEpoch)
            await this.previewStorage.save(
              entry.key,
              url,
              previewSeed(entry.layer, entry.channel),
            );
          signal.throwIfAborted();
          this.previewCache.set(entry.key, url);
          while (this.previewCache.size > NEURON_PREVIEW_CACHE_LIMIT)
            this.previewCache.delete(this.previewCache.keys().next().value);
          this._previewAttempts.add(entry.key);
          for (const listener of this._previewListeners)
            listener(entry.key, url);
          this._finishPreview(entry, url);
        } catch (error) {
          if (
            entry.preempted &&
            !this.disposed &&
            (entry.waiters.size || entry.background)
          ) {
            this._previewQueue.set(entry.key, entry);
          } else {
            if (!signal.aborted) {
              this.previewErrors.set(entry.key, error.message);
              this._previewAttempts.add(entry.key);
            }
            this._finishPreview(entry, null, error);
          }
        } finally {
          this._previewAbort.signal.removeEventListener("abort", abort);
          this._previewActive = null;
        }
      }
    })()
      .catch((error) => {
        for (const entry of this._previewEntries.values())
          this._finishPreview(entry, null, error);
        this._previewQueue.clear();
      })
      .then(() => this.previewCache)
      .finally(() => {
        this._previewTask = null;
        if (this._previewQueue.size && !this.disposed)
          this._startPreviewQueue();
      });
    return this._previewTask;
  }

  async getTensorFlow() {
    if (globalThis.tf) {
      await globalThis.tf.ready?.();
      return globalThis.tf;
    }
    return ensureTensorFlow();
  }

  async ensureModel() {
    if (this.disposed) return null;
    if (this._model) return this._model;
    if (this._loadingPromise) return this._loadingPromise;
    this._loadingPromise = (async () => {
      const owner = this._getInceptionModel?.();
      let model = owner?.model;
      let owned = false;
      if (!model && typeof owner?.ensureModel === "function")
        model = await owner.ensureModel();
      if (!model) {
        const tf = await this.getTensorFlow();
        if (this.disposed) return null;
        model = await tf.loadGraphModel(
          new URL("../../../../models/inception/model.json", import.meta.url)
            .href,
          { streamWeights: true, fetchFunc: cachedModelFetch },
        );
        owned = true;
      }
      if (this.disposed) {
        if (owned) model?.dispose();
        return null;
      }
      this._model = model;
      this._ownsModel = owned;
      return model;
    })().finally(() => {
      this._loadingPromise = null;
    });
    return this._loadingPromise;
  }

  dispose() {
    if (this.disposed) return this._disposePromise;
    this.cancelBackgroundPreviews();
    this.disposed = true;
    this._previewAbort.abort();
    this._previewQueue.clear();
    for (const entry of this._previewEntries.values())
      this._finishPreview(
        entry,
        null,
        new DOMException("Preview cancelled", "AbortError"),
      );
    this._previewEntries.clear();
    this.previewErrors.clear();
    this._previewAttempts.clear();
    this._previewListeners.clear();
    this._backgroundPreviewListeners.clear();
    this.previewStorage.dispose();
    this.previewCache.clear();
    const graph = this._ownsModel ? this._model : null;
    this._model = null;
    this._ownsModel = false;
    // A graph loaded after disposal is released by ensureModel. An active
    // generator must settle before its owned graph can safely be destroyed.
    this._disposePromise = Promise.allSettled([
      this._previewTask,
      this._loadingPromise,
    ]).then(() => graph?.dispose());
    return this._disposePromise;
  }
}
