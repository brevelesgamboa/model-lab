import {
  BASELINE_DEFAULTS,
  ShaderBaselineEngine,
  createCanvas,
  drawStudyHud,
  normalizeBaselineParameters,
  resolveRegion,
  resolveRenderSize,
  releaseCanvas,
} from "./neural-resynthesis/baseline.js";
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
export const NEURAL_RESYNTHESIS_CONTROLS = [
  range(
    "passes",
    "Passes",
    1,
    8,
    4,
    "Visible re-synthesis iterations. Each pass uses the preceding result.",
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
    "Blend the original working image back into every pass. At 100%, output returns to the original.",
  ),
  select(
    "priorPreset",
    "Prior Preset",
    [
      ["balanced", "Balanced"],
      ["structure", "Structure"],
      ["soft", "Soft"],
      ["warm", "Warm"],
      ["cool", "Cool"],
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
  "passes",
  "modelResolution",
  "originalRescue",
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
    schedule = (cb) => setTimeout(cb, 32),
    cancelSchedule = (handle) => clearTimeout(handle),
  } = {}) {
    Object.assign(this, {
      canvasFactory,
      engineFactory,
      schedule,
      cancelSchedule,
    });
    this.id = "neural-resynthesis";
    this.name = "Neural Re-Synthesis";
    this.family = "Iterative still-image re-synthesis";
    this.description =
      "Inspect progressive image changes with an instant Shader Baseline. Neural weight packs are reserved for Milestone B.";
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
        keys: ["passes", "modelResolution", "originalRescue", "priorPreset"],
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
    this.parameters = { ...BASELINE_DEFAULTS };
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
    return "WEBGL2 / SHADER BASELINE";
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
  getOutputDimensions() {
    return {
      width: this.selectedFrame?.width || 1,
      height: this.selectedFrame?.height || 1,
    };
  }
  getState() {
    return {
      status: this.status,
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
    const next = normalizeBaselineParameters({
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
    this.parameters = normalizeBaselineParameters({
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
    this._notify();
    const operation = Promise.resolve(this._retiring)
      .then(async () => {
        if (this._job !== job) return;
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
          job.parameters.modelResolution,
        );
        job.engine = this.engineFactory({ canvasFactory: this.canvasFactory });
        await job.engine.initialize(job.source, { ...size, region });
        if (this._job !== job) return;
        this._reference = job.engine.reference;
        this._conditioning = job.engine.conditioning;
        job.published = true;
        this.status = this.isPaused ? "paused" : "running";
        this._notify();
      })
      .catch((error) => {
        if (this._job === job) this._fail(job, error);
      });
    this._track(job, operation, () => this._schedule(job));
    return finished;
  }
  _track(job, operation, after) {
    job.pending = operation;
    this._activeOperation = operation;
    void operation.finally(() => {
      if (job.pending === operation) job.pending = null;
      if (this._activeOperation === operation) this._activeOperation = null;
      if (this._job === job) after?.();
    });
  }
  _schedule(job) {
    if (this._job !== job || this.isPaused || job.timer != null || job.pending)
      return;
    job.timer = this.schedule(() => {
      job.timer = null;
      this._tick(job);
    });
  }
  _tick(job) {
    if (this._job !== job || this.isPaused || job.pending) return;
    const operation = Promise.resolve()
      .then(() =>
        job.engine.renderPass(job.parameters, this.history.length + 1),
      )
      .then((result) => {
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
          this._job = null;
          job.engine.dispose();
          this.isRunning = false;
          this.isPaused = false;
          this.status = "completed";
          job.resolve(this.getState());
        }
        this._notify();
      })
      .catch((error) => {
        if (this._job === job) this._fail(job, error);
      });
    this._track(job, operation, () => this._schedule(job));
  }
  _fail(job, error) {
    this._job = null;
    job.engine?.dispose();
    if (!job.published) {
      releaseCanvas(job.engine?.reference);
      releaseCanvas(job.engine?.conditioning);
    }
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
  setClockRunning(running) {
    if (running) this.resume();
    else this.pause();
  }
  isDynamic() {
    return this.isRunning && !this.isPaused;
  }
  cancel({ silent = false } = {}) {
    this._generation++;
    const job = this._job;
    this._job = null;
    if (job) {
      if (job.timer != null) this.cancelSchedule(job.timer);
      const cleanup = () => {
        job.engine?.dispose();
        if (!job.published) {
          releaseCanvas(job.engine?.reference);
          releaseCanvas(job.engine?.conditioning);
        }
      };
      if (job.pending)
        this._retiring = Promise.all([this._retiring, job.pending])
          .then(cleanup)
          .catch(() => {});
      else cleanup();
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
    this.parameters = normalizeBaselineParameters({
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
        engine: "Shader Baseline",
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
