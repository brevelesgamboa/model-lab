import {
  BASELINE_DEFAULTS,
  ShaderBaselineEngine,
  createCanvas,
  drawStudyHud,
  resolveRegion,
  resolveRenderSize,
  releaseCanvas,
} from "./neural-resynthesis/baseline.js";
import { NeuralVaeEngine } from "./neural-resynthesis/neural-engine.js";
import {
  RESYNTHESIS_DEFAULTS,
  normalizeResynthesisParameters,
} from "./neural-resynthesis/parameters.js";
const select = (key, label, values, value) => ({
  key,
  label,
  type: "select",
  default: value,
  options: values.map(([value, label]) => ({ value, label })),
});
const range = (key, label, min, max, value, help = "") => ({
  key,
  label,
  type: "range",
  min,
  max,
  step: 1,
  default: value,
  help,
  format: "integer",
  modulation: false,
});
const floatRange = (key, label, min, max, step, value, help = "") => ({
  key,
  label,
  type: "range",
  min,
  max,
  step,
  default: value,
  help,
  modulation: false,
});
export const NEURAL_RESYNTHESIS_CONTROLS = [
  select(
    "processingMode",
    "Processing Mode",
    [
      ["shader-baseline", "Shader Baseline"],
      ["vae-roundtrip", "VAE Round-Trip · WebGPU"],
      ["full-denoise", "Full Denoise · WebGPU"],
    ],
    "shader-baseline",
  ),
  range(
    "passes",
    "Passes",
    1,
    8,
    4,
    "Visible re-synthesis iterations. Each pass uses the preceding result.",
  ),
  floatRange(
    "strength",
    "Denoise Strength",
    0,
    1,
    0.05,
    0.55,
    "LCM img2img noise strength. At 0, the UNet is bypassed and the VAE Round-Trip latent is decoded directly.",
  ),
  range(
    "steps",
    "LCM Steps",
    1,
    8,
    4,
    "Maximum UNet steps. Strength scales both the noise level and step count; below one effective step, only VAE Round-Trip runs.",
  ),
  select(
    "seedMode",
    "Seed Mode",
    [
      ["fixed", "Fixed"],
      ["per-pass-drift", "Per-Pass Drift"],
    ],
    "fixed",
  ),
  range(
    "seed",
    "Seed",
    0,
    999999,
    42,
    "Deterministic Gaussian noise seed for Full Denoise.",
  ),
  range(
    "modelResolution",
    "Model Resolution (%)",
    25,
    100,
    50,
    "Percent of the working input; capped at a 1024-pixel long edge. Display size is independent.",
  ),
  range(
    "originalRescue",
    "Original Rescue (%)",
    0,
    100,
    25,
    "Blend the original working image back into every pass. At 100%, Linear Blend returns the exact original.",
  ),
  {
    ...select(
      "rescueMode",
      "Rescue Mode",
      [
        ["linear", "Linear Blend"],
        ["frequency", "Frequency-Separated"],
      ],
      "linear",
    ),
    help: "Frequency-Separated keeps synthesized micro-detail while anchoring low-frequency color, geometry, and lighting (switch to Linear Blend for exact original-pixel bypass at 100%). Neural modes only.",
  },
  {
    ...select(
      "toneAnchor",
      "Tone Anchor",
      [
        [false, "Off"],
        [true, "On"],
      ],
      false,
    ),
    help: "Transfers per-channel RGB mean/std from the original working crop before rescue blending (skips scaling on flat channels; clamps scale to 0.5–2.0). Neural modes only.",
  },
  select(
    "priorPreset",
    "Prior Preset",
    [
      ["balanced", "Balanced"],
      ["structure", "Structure"],
      ["soft", "Soft"],
      ["warm", "Warm"],
      ["cool", "Cool"],
      ["neutral", "Neutral · embedding"],
      ["weathered-natural", "Weathered Natural · embedding"],
      ["micro-detail", "Micro Detail · embedding"],
      ["empty-prompt", "Empty Prompt · embedding"],
    ],
    "balanced",
  ),
  select(
    "regionMode",
    "Region Mode",
    [
      ["full-frame", "Full Frame"],
      ["focused-crop", "Focused Crop"],
    ],
    "full-frame",
  ),
  range("cropX", "Crop Position X (%)", 0, 100, 50),
  range("cropY", "Crop Position Y (%)", 0, 100, 50),
  select(
    "inspectionView",
    "Inspection View",
    [
      ["output", "Output"],
      ["wipe", "Wipe Compare"],
      ["filmstrip", "Filmstrip"],
      ["delta", "Delta / Drift Map"],
      ["conditioning", "Conditioning"],
    ],
    "output",
  ),
  range("wipePosition", "Wipe Position (%)", 0, 100, 50),
  select(
    "hudOverlay",
    "HUD Overlay",
    [
      ["off", "Off"],
      ["pre-pass", "Pre-Pass"],
      ["post-pass", "Post-Pass"],
    ],
    "off",
  ),
  range(
    "viewportFps",
    "Viewport FPS",
    0,
    60,
    30,
    "Viewport redraw limit while CLOCK is on. Zero uses explicit image/inspection updates. Processing passes have their own schedule.",
  ),
];
const COMPUTE_KEYS = new Set([
  "processingMode",
  "passes",
  "strength",
  "steps",
  "seedMode",
  "seed",
  "modelResolution",
  "originalRescue",
  "rescueMode",
  "toneAnchor",
  "priorPreset",
  "regionMode",
  "cropX",
  "cropY",
  "hudOverlay",
]);
function drawContain(ctx, image, width, height, x = 0, y = 0) {
  if (!image?.width || !image?.height) return;
  const scale = Math.min(width / image.width, height / image.height);
  const w = image.width * scale,
    h = image.height * scale;
  ctx.drawImage(image, x + (width - w) / 2, y + (height - h) / 2, w, h);
}
export class NeuralResynthesisModel {
  constructor({
    canvasFactory = createCanvas,
    engineFactory = (opts) => new ShaderBaselineEngine(opts),
    neuralEngineFactory = (opts) => new NeuralVaeEngine(opts),
    schedule = (cb) => setTimeout(cb, 32),
    cancelSchedule = (handle) => clearTimeout(handle),
  } = {}) {
    Object.assign(this, {
      canvasFactory,
      engineFactory,
      neuralEngineFactory,
      schedule,
      cancelSchedule,
    });
    this.id = "neural-resynthesis";
    this.name = "Neural Re-Synthesis";
    this.family = "Iterative still-image re-synthesis";
    this.description =
      "Inspect progressive image changes with Shader Baseline, strict WebGPU VAE Round-Trip, or DreamShaper 8 LCM Full Denoise.";
    this.available = true;
    this.supportsModulation = false;
    this.supportsRandomize = false;
    this.statefulSimulation = true;
    this.captureCapabilities = {
      png: true,
      gif: false,
      savedRun: false,
      highResolution: false,
    };
    this.captureDisabledReason =
      "Pass history and source images are session-only. Export a PNG snapshot.";
    this.controls = NEURAL_RESYNTHESIS_CONTROLS;
    this.controlSections = [
      {
        id: "re-synthesis",
        label: "Pass settings",
        keys: [
          "processingMode",
          "passes",
          "strength",
          "steps",
          "seedMode",
          "seed",
          "modelResolution",
          "originalRescue",
          "rescueMode",
          "toneAnchor",
          "priorPreset",
        ],
      },
      {
        id: "re-synthesis-region",
        label: "Region",
        keys: ["regionMode", "cropX", "cropY"],
      },
      {
        id: "re-synthesis-inspect",
        label: "Inspection",
        keys: ["inspectionView", "wipePosition", "hudOverlay", "viewportFps"],
      },
    ];
    this.presets = [
      { name: "Balanced Study", parameters: { ...BASELINE_DEFAULTS } },
      {
        name: "Structure Study",
        parameters: {
          ...BASELINE_DEFAULTS,
          priorPreset: "structure",
          originalRescue: 35,
        },
      },
      {
        name: "Gentle Study",
        parameters: {
          ...BASELINE_DEFAULTS,
          priorPreset: "soft",
          originalRescue: 55,
          passes: 2,
        },
      },
    ];
    this.parameters = { ...RESYNTHESIS_DEFAULTS };
    this.processingLabel = "SHADER BASELINE";
    this.fallbackReason = "";
    this.failedNeuralAttempt = null;
    this._failedAttemptId = 0;
    this.packId = null;
    this.packProfiles = [];
    this.progress = null;
    this._releaseError = null;
    this.history = [];
    this.deltas = [];
    this.sourceName = "";
    this.status = "empty";
    this.error = "";
    this.isRunning = false;
    this.isPaused = false;
    this.selectedPass = -1;
    this._generation = 0;
    this._job = null;
    this._activeOperation = null;
    this._retiring = Promise.resolve();
    this.onStateChange = null;
  }
  get backend() {
    if (this.processingLabel === "FULL DENOISE") return "WEBGPU / FULL DENOISE";
    return this.processingLabel === "VAE ROUND-TRIP"
      ? "WEBGPU / VAE ROUND-TRIP"
      : "WEBGL2 / SHADER BASELINE";
  }
  get state() {
    return this.error || this.status.toUpperCase();
  }
  get sourceImage() {
    return this._source;
  }
  get completedPasses() {
    return this.history.length;
  }
  get conditioning() {
    return this._conditioning;
  }
  get selectedFrame() {
    return (
      this.history[this.selectedPass] ||
      this.history.at(-1) ||
      this._reference ||
      this._source
    );
  }
  getConditioningSlot() {
    return {
      version: 1,
      kind: "preset",
      presetId: this.parameters.priorPreset,
      embedding: null,
    };
  }
  setWeightPack(record) {
    const next = record?.executionReady ? record.id : null;
    const nextProfiles =
      record?.executionReady && Array.isArray(record.profiles)
        ? [...record.profiles]
        : [];
    if (
      next !== this.packId &&
      this.parameters.processingMode !== "shader-baseline"
    )
      this.cancel({ silent: true });
    this.packId = next;
    this.packProfiles = nextProfiles;
    this._notify();
  }
  getDiagnostics() {
    return {
      backend: this.backend,
      packId: this.packId,
      fallbackReason: this.fallbackReason,
      ...this._diagnostics,
      ...(this._job?.engine?.getDiagnostics?.() ?? {}),
      failedNeuralAttempt: structuredClone(this.failedNeuralAttempt),
    };
  }
  getOutputDimensions() {
    return {
      width: this.selectedFrame?.width || 1,
      height: this.selectedFrame?.height || 1,
    };
  }
  getState() {
    return {
      status: this.status,
      processingLabel: this.processingLabel,
      fallbackReason: this.fallbackReason,
      progress: this.progress,
      error: this.error,
      completedPasses: this.completedPasses,
      totalPasses: this._runParameters?.passes || this.parameters.passes,
      isRunning: this.isRunning,
      isPaused: this.isPaused,
      selectedPass: this.selectedPass,
      sourceName: this.sourceName,
      ...this.getOutputDimensions(),
      settingsChanged: Boolean(this.settingsChanged),
    };
  }
  _notify() {
    this.onStateChange?.(this.getState());
  }
  _clearFrames() {
    for (const c of new Set([
      ...this.history,
      ...this.deltas,
      this._reference,
      this._conditioning,
    ]))
      releaseCanvas(c);
    this.history = [];
    this.deltas = [];
    this._reference = null;
    this._conditioning = null;
    this.selectedPass = -1;
  }
  setSource(image, name = "Local image") {
    const w = Number(image?.naturalWidth || image?.width),
      h = Number(image?.naturalHeight || image?.height);
    if (!(w > 0 && h > 0)) throw new Error("The image has no pixels.");
    const scale = Math.min(1, 2048 / Math.max(w, h));
    const source = this.canvasFactory(
      Math.max(1, Math.round(w * scale)),
      Math.max(1, Math.round(h * scale)),
    );
    try {
      source
        .getContext("2d")
        .drawImage(image, 0, 0, source.width, source.height);
    } catch (error) {
      releaseCanvas(source);
      throw error;
    }
    this.cancel({ silent: true });
    this._clearFrames();
    releaseCanvas(this._source);
    this._source = source;
    this.sourceName = String(name);
    this.status = "ready";
    this.error = "";
    this.settingsChanged = false;
    this._runParameters = null;
    this._notify();
  }
  onParameterChange(key, value, p = {}) {
    const next = normalizeResynthesisParameters({
      ...this.parameters,
      ...p,
      [key]: value,
    });
    const affectsPass =
      COMPUTE_KEYS.has(key) &&
      (key !== "hudOverlay" ||
        next[key] === "pre-pass" ||
        this.parameters[key] === "pre-pass");
    if (affectsPass && next[key] !== this.parameters[key]) {
      this.cancel({ silent: true });
      this.settingsChanged = Boolean(this.history.length);
    }
    this.parameters = next;
    this._notify();
  }
  start(parameters = {}) {
    if (!this._source) {
      this.error = "Choose a study still or image first.";
      this.status = "error";
      this._notify();
      return Promise.resolve(this.getState());
    }
    this.cancel({ silent: true });
    this._clearFrames();
    this.parameters = normalizeResynthesisParameters({
      ...this.parameters,
      ...parameters,
    });
    this._runParameters = { ...this.parameters };
    this.settingsChanged = false;
    this.error = "";
    this.status = "preparing";
    this.isRunning = true;
    this.isPaused = false;
    const job = {
      generation: this._generation,
      parameters: { ...this.parameters },
      source: this._source,
    };
    const finished = new Promise((resolve) => {
      job.resolve = resolve;
    });
    this._job = job;
    this.processingLabel =
      this.parameters.processingMode === "full-denoise"
        ? "FULL DENOISE"
        : this.parameters.processingMode === "vae-roundtrip"
          ? "VAE ROUND-TRIP"
          : "SHADER BASELINE";
    this.fallbackReason = "";
    this._diagnostics = null;
    this.progress = null;
    this._notify();
    const operation = Promise.resolve(this._retiring)
      .then(async () => {
        if (this._job !== job) return;
        if (this._releaseError) throw this._releaseError;
        const mode = job.parameters.processingMode;
        const neural = mode === "vae-roundtrip" || mode === "full-denoise";
        const profile =
          mode === "full-denoise" ? "full_denoise" : "vae_roundtrip";
        await this._initializeJob(job, neural, profile);
      })
      .catch((error) => this._handleFailure(job, error));
    this._track(job, operation, () => this._schedule(job));
    return finished;
  }
  async _initializeJob(job, neural, profile = "vae_roundtrip") {
    const region = resolveRegion(
      job.source.width,
      job.source.height,
      job.parameters.regionMode,
      job.parameters.cropX,
      job.parameters.cropY,
    );
    const size = resolveRenderSize(
      region.width,
      region.height,
      neural ? 100 : job.parameters.modelResolution,
    );
    const attemptId = neural ? ++this._failedAttemptId : null;
    job.neural = neural;
    job.profile = profile;
    job.attemptId = attemptId;
    job.disposal = null;
    if (
      neural &&
      profile === "full_denoise" &&
      !this.packProfiles.includes("full_denoise")
    ) {
      const error = new Error(
        "Full Denoise requires a verified v2 pack with the full_denoise profile.",
      );
      error.code = "FULL_DENOISE_PACK_REQUIRED";
      throw error;
    }
    job.engine = (neural ? this.neuralEngineFactory : this.engineFactory)({
      canvasFactory: this.canvasFactory,
      packId: this.packId,
      ...(neural ? { profile } : {}),
      onProgress: (progress) => {
        if (this._job !== job) return;
        this.progress = progress;
        this._notify();
      },
      ...(neural
        ? {
            onDeviceEvent: (event) => {
              if (
                attemptId !== this._failedAttemptId ||
                !this.failedNeuralAttempt ||
                this.failedNeuralAttempt.attemptId !== attemptId
              )
                return;
              if (event.type === "uncapturederror" && event.entry) {
                const list = this.failedNeuralAttempt.uncapturedErrors;
                const duplicate = list.some(
                  (item) =>
                    item.atMs === event.entry.atMs &&
                    item.type === event.entry.type &&
                    item.message === event.entry.message,
                );
                if (!duplicate) {
                  list.push(structuredClone(event.entry));
                  if (list.length > 20) list.shift();
                }
              } else if (event.type === "device-lost") {
                if (event.deviceLost)
                  this.failedNeuralAttempt.deviceLost = structuredClone(
                    event.deviceLost,
                  );
                if (Array.isArray(event.uncapturedErrors)) {
                  for (const entry of event.uncapturedErrors) {
                    const list = this.failedNeuralAttempt.uncapturedErrors;
                    const duplicate = list.some(
                      (item) =>
                        item.atMs === entry.atMs &&
                        item.type === entry.type &&
                        item.message === entry.message,
                    );
                    if (!duplicate) {
                      list.push(structuredClone(entry));
                      if (list.length > 20) list.shift();
                    }
                  }
                }
                if (typeof event.deviceOwner === "string")
                  this.failedNeuralAttempt.deviceOwner = event.deviceOwner;
              }
            },
          }
        : {}),
    });
    await job.engine.initialize(job.source, { ...size, region });
    if (this._job !== job) return;
    this._reference = job.engine.reference;
    this._conditioning = job.engine.conditioning;
    job.published = true;
    this.processingLabel = !neural
      ? "SHADER BASELINE"
      : profile === "full_denoise"
        ? "FULL DENOISE"
        : "VAE ROUND-TRIP";
    this.status = this.isPaused ? "paused" : "running";
    this._notify();
  }
  _track(job, operation, after) {
    job.pending = operation;
    this._activeOperation = operation;
    const done = () => {
      if (job.pending === operation) job.pending = null;
      if (this._activeOperation === operation) this._activeOperation = null;
      if (this._job === job) after?.();
    };
    void operation.then(done, done);
  }
  _schedule(job) {
    if (this._job !== job || this.isPaused || job.timer != null || job.pending)
      return;
    job.timer = this.schedule(() => {
      job.timer = null;
      this._tick(job);
    });
  }
  _disposeJob(job) {
    if (job.disposal) return job.disposal;
    try {
      job.disposal = Promise.resolve(job.engine?.dispose())
        .then(() => {
          if (!job.published) {
            releaseCanvas(job.engine?.reference);
            releaseCanvas(job.engine?.conditioning);
          }
        })
        .catch((error) => {
          this._releaseError = error;
          throw error;
        });
    } catch (error) {
      this._releaseError = error;
      job.disposal = Promise.reject(error);
    }
    return job.disposal;
  }
  _tick(job) {
    if (this._job !== job || this.isPaused || job.pending) return;
    const operation = Promise.resolve()
      .then(() =>
        job.engine.renderPass(job.parameters, this.history.length + 1),
      )
      .then(async (result) => {
        if (this._job !== job) {
          releaseCanvas(result?.frame);
          releaseCanvas(result?.delta);
          return;
        }
        if (!result?.frame) throw new Error("The pass returned no image.");
        this.history.push(result.frame);
        this.deltas.push(result.delta);
        this.selectedPass = this.history.length - 1;
        if (this.history.length >= job.parameters.passes) {
          await this._disposeJob(job);
          if (this._job !== job) return;
          this._diagnostics = job.engine.getDiagnostics?.();
          this._job = null;
          this.isRunning = false;
          this.isPaused = false;
          this.status = "completed";
          job.resolve(this.getState());
        }
        this._notify();
      })
      .catch((error) => this._handleFailure(job, error));
    this._track(job, operation, () => this._schedule(job));
  }
  async _handleFailure(job, error) {
    if (this._job !== job) return;
    if (
      error.name === "AbortError" ||
      ["STALE_REPLY", "NEURAL_CANCELLED"].includes(error.code)
    ) {
      this.cancel();
      return;
    }
    // Snapshot the failed neural engine before replacing it. Baseline passes
    // have their own diagnostics lifetime and must not erase this evidence.
    if (job.neural) {
      const diagnostics = job.engine?.getDiagnostics?.() ?? {};
      const failure = diagnostics.failure ?? {};
      this.failedNeuralAttempt = structuredClone({
        attemptId: job.attemptId,
        capturedAt: new Date().toISOString(),
        packId: this.packId,
        adapterInfo: diagnostics.adapter ?? null,
        name: failure.name ?? error.name ?? "Error",
        code: failure.code ?? error.code ?? "NEURAL_ERROR",
        message: failure.message ?? error.message ?? String(error),
        failedRole: failure.failedRole ?? error.failedRole ?? null,
        failedStage: failure.failedStage ?? error.failedStage ?? null,
        requestId: failure.requestId ?? error.requestId ?? null,
        passId: failure.passId ?? error.passId ?? null,
        sourceSha256: failure.sourceSha256 ?? error.sourceSha256 ?? null,
        transformIdentity:
          failure.transformIdentity ?? error.transformIdentity ?? null,
        uncapturedErrors:
          failure.uncapturedErrors ??
          diagnostics.uncapturedErrors ??
          error.uncapturedErrors ??
          [],
        deviceLost:
          failure.deviceLost ??
          diagnostics.deviceLost ??
          error.deviceLost ??
          null,
        deviceOwner:
          failure.deviceOwner ??
          diagnostics.deviceOwner ??
          error.deviceOwner ??
          null,
        placementLogs:
          failure.placementLogs ??
          diagnostics.placementLogs ??
          error.placementLogs ??
          [],
        events: failure.events ?? diagnostics.events ?? [],
        ortLogs: error.ortLogs ?? diagnostics.ortLogs ?? [],
        verboseLogging:
          diagnostics.verboseLogging ?? error.verboseLogging ?? false,
        contracts: diagnostics.contracts ?? null,
        scaling: diagnostics.scaling ?? null,
      });
    }
    try {
      await this._disposeJob(job);
      if (this._job !== job) return;
      if (job.neural && !job.fellBack && !this._releaseError) {
        job.fellBack = true;
        this.fallbackReason = error.message || String(error);
        this._clearFrames();
        job.published = false;
        await this._initializeJob(job, false);
        return;
      }
    } catch (releaseError) {
      error = releaseError;
    }
    if (this._job !== job) return;
    this._job = null;
    this.error = error.message || String(error);
    this.isRunning = false;
    this.isPaused = false;
    this.status = "error";
    job.resolve(this.getState());
    this._notify();
  }
  pause() {
    if (this._job && !this.isPaused) {
      this.isPaused = true;
      this.status = "paused";
      if (this._job.timer != null) this.cancelSchedule(this._job.timer);
      this._job.timer = null;
      this._notify();
    }
  }
  resume() {
    if (this._job && this.isPaused) {
      this.isPaused = false;
      this.status = "running";
      this._schedule(this._job);
      this._notify();
    }
  }
  // Run Passes owns this finite job. CLOCK/visibility only govern viewport
  // redraws; playback sync must neither pause it nor undo a manual Pause.
  isDynamic() {
    return this.isRunning && !this.isPaused;
  }
  cancel({ silent = false } = {}) {
    this._generation++;
    const job = this._job;
    this._job = null;
    if (job) {
      if (job.timer != null) this.cancelSchedule(job.timer);
      job.engine?.cancel?.();
      const prior = this._retiring;
      this._retiring = Promise.all([prior, job.pending?.catch(() => {})]).then(
        () => this._disposeJob(job),
      );
      // Keep the rejected release barrier for subsequent starts, while avoiding
      // an unhandled rejection when cancellation has no awaiting caller.
      void this._retiring.catch(() => {});
      job.resolve({ ...this.getState(), cancelled: true });
    }
    this.isRunning = false;
    this.isPaused = false;
    this.status = this._source ? "ready" : "empty";
    if (!silent) this._notify();
  }
  reset() {
    this.cancel({ silent: true });
    this._clearFrames();
    this.error = "";
    this.settingsChanged = false;
    this._notify();
  }
  waitForIdle() {
    return Promise.all([this._activeOperation, this._retiring]);
  }
  selectPass(index) {
    if (this.history[index]) {
      this.selectedPass = index;
      this._notify();
    }
  }
  render(canvas, parameters = {}) {
    this.parameters = normalizeResynthesisParameters({
      ...this.parameters,
      ...parameters,
    });
    this._paint(canvas, this.parameters);
    return {
      backend: this.backend,
      status: this.error ? "error" : "ready",
      inferenceMs: 0,
      modelMetrics: {
        passes: this.completedPasses,
        selectedPass: this.selectedPass + 1,
        sourceName: this.sourceName,
        processingResolution: this.getOutputDimensions(),
        engine: this.processingLabel,
      },
    };
  }
  renderSnapshot(canvas) {
    const size = this.getOutputDimensions();
    canvas.width = size.width;
    canvas.height = size.height;
    this._paint(canvas, this.parameters);
  }
  _paint(canvas, p) {
    const ctx = canvas.getContext("2d", { alpha: false }),
      w = canvas.width,
      h = canvas.height;
    if (!ctx) return;
    ctx.save();
    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    const frame = this.selectedFrame,
      original = this._reference || this._source;
    const label = (text, x = 12, y = 23) => {
      ctx.fillStyle = "#e6f6ef";
      ctx.font = "11px monospace";
      ctx.textAlign = "left";
      ctx.fillText(text, x, y);
    };
    if (!frame) {
      label("Choose a study still or local image", 16, h / 2);
      ctx.restore();
      return;
    }
    if (p.inspectionView === "wipe") {
      drawContain(ctx, frame, w, h);
      const split = (w * p.wipePosition) / 100;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, split, h);
      ctx.clip();
      drawContain(ctx, original, w, h);
      ctx.restore();
      ctx.fillStyle = "#f1f5ef";
      ctx.fillRect(Math.round(split), 0, 1, h);
      label("ORIGINAL");
      label("OUTPUT", Math.max(12, w - 75));
    } else if (p.inspectionView === "filmstrip" && this.history.length) {
      const strip = Math.max(45, Math.min(110, h * 0.23));
      drawContain(ctx, frame, w, h - strip);
      const tile = w / this.history.length;
      this.history.forEach((image, i) => {
        drawContain(ctx, image, tile - 8, strip - 22, tile * i + 4, h - strip);
        ctx.strokeStyle = i === this.selectedPass ? "#98dcc5" : "#3c4a53";
        ctx.strokeRect(tile * i + 2, h - strip + 1, tile - 4, strip - 3);
        label(`${i + 1}`, tile * i + 8, h - 8);
      });
    } else if (p.inspectionView === "delta") {
      drawContain(
        ctx,
        this.deltas[this.selectedPass] || this.deltas.at(-1),
        w,
        h,
      );
      label("ABSOLUTE RGB DRIFT ×4");
    } else if (p.inspectionView === "conditioning") {
      drawContain(ctx, this._conditioning || original, w, h);
      label("SOBEL EDGES");
    } else drawContain(ctx, frame, w, h);
    if (p.hudOverlay === "post-pass")
      drawStudyHud(ctx, w, h, {
        pass: this.selectedPass + 1,
        total: this._runParameters?.passes || p.passes,
        placement: "POST-PASS",
        backendLabel: this.processingLabel,
        imageWidth: frame.width,
        imageHeight: frame.height,
        state: this.status.toUpperCase(),
      });
    ctx.restore();
  }
  deactivate() {
    return this.dispose();
  }
  dispose() {
    this.cancel({ silent: true });
    this._clearFrames();
    releaseCanvas(this._source);
    this._source = null;
    this.sourceName = "";
    this.status = "empty";
    this.onStateChange = null;
    return this._retiring;
  }
}
