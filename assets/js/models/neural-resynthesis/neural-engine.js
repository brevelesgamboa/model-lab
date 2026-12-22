import { createCanvas, releaseCanvas, drawStudyHud } from "./baseline.js";
import { NeuralWorkerClient, isNeuralCancellation } from "./worker-client.js";
import { isVerboseResynthesisLogging } from "./worker-diagnostics.js";
const MAX_UNCAPTURED_ERRORS = 20;
export class NeuralVaeEngine {
  constructor({
    packId,
    onProgress,
    onDeviceEvent,
    workerFactory,
    canvasFactory = createCanvas,
    createBitmap = (image) => createImageBitmap(image),
    clientFactory,
    verboseLogging = isVerboseResynthesisLogging(),
  } = {}) {
    this.packId = packId;
    this.verboseLogging = verboseLogging === true;
    this.onProgress = onProgress;
    this.onDeviceEvent = onDeviceEvent;
    this.workerFactory = workerFactory;
    this.canvasFactory = canvasFactory;
    this.createBitmap = createBitmap;
    this.clientFactory =
      clientFactory ?? ((options) => new NeuralWorkerClient(options));
    this.backendLabel = "VAE ROUND-TRIP";
    this.epoch = 0;
    this.diagnostics = {
      profile: "vae_roundtrip",
      verboseLogging: this.verboseLogging,
      deviceOwner: null,
      ortLogs: [],
      placementLogs: [],
      uncapturedErrors: [],
      deviceLost: null,
      failure: null,
      adapter: null,
      contracts: null,
      scaling: null,
      sessions: {},
      events: [],
      timings: { initializeMs: null, passesMs: [], releaseMs: null },
      metrics: {
        reference: "Original working crop; display-only HUD excluded",
        passes: [],
      },
    };
  }
  getDiagnostics() {
    return structuredClone(this.diagnostics);
  }
  _appendUncapturedError(entry) {
    if (!entry || typeof entry !== "object") return;
    const normalized = {
      atMs: Number.isFinite(entry.atMs) ? entry.atMs : null,
      type: String(entry.type || "GPUError"),
      message: String(entry.message ?? ""),
    };
    const duplicate = this.diagnostics.uncapturedErrors.some(
      (item) =>
        item.atMs === normalized.atMs &&
        item.type === normalized.type &&
        item.message === normalized.message,
    );
    if (!duplicate) {
      this.diagnostics.uncapturedErrors.push(normalized);
      if (this.diagnostics.uncapturedErrors.length > MAX_UNCAPTURED_ERRORS)
        this.diagnostics.uncapturedErrors.shift();
    }
    if (this.diagnostics.failure) {
      this.diagnostics.failure.uncapturedErrors = structuredClone(
        this.diagnostics.uncapturedErrors,
      );
    }
  }
  _recordDeviceEvent(event) {
    if (!event || typeof event !== "object") return;
    if (event.type === "uncapturederror" && event.entry) {
      this._appendUncapturedError(event.entry);
    } else if (event.type === "device-lost") {
      if (event.deviceLost) {
        this.diagnostics.deviceLost = structuredClone(event.deviceLost);
        if (this.diagnostics.failure)
          this.diagnostics.failure.deviceLost = structuredClone(
            this.diagnostics.deviceLost,
          );
      }
      if (Array.isArray(event.uncapturedErrors)) {
        for (const entry of event.uncapturedErrors)
          this._appendUncapturedError(entry);
      }
      if (typeof event.deviceOwner === "string") {
        this.diagnostics.deviceOwner = event.deviceOwner;
        if (this.diagnostics.failure)
          this.diagnostics.failure.deviceOwner = event.deviceOwner;
      }
    }
    this.onDeviceEvent?.(structuredClone(event));
  }
  _recordFailure(error) {
    if (isNeuralCancellation(error)) return;
    this.diagnostics.ortLogs = structuredClone(error.ortLogs ?? []);
    if (Array.isArray(error.placementLogs))
      this.diagnostics.placementLogs = structuredClone(error.placementLogs);
    if (Array.isArray(error.uncapturedErrors)) {
      for (const entry of error.uncapturedErrors)
        this._appendUncapturedError(entry);
    }
    if (error.deviceLost !== undefined && error.deviceLost !== null)
      this.diagnostics.deviceLost = structuredClone(error.deviceLost);
    if (typeof error.deviceOwner === "string")
      this.diagnostics.deviceOwner = error.deviceOwner;
    this.diagnostics.failure = {
      name: error.name || "Error",
      code: error.code || "NEURAL_ERROR",
      message: error.message || String(error),
      failedRole: error.failedRole ?? null,
      failedStage: error.failedStage ?? null,
      requestId: error.requestId ?? null,
      passId: error.passId ?? this.currentPass ?? null,
      sourceSha256: error.sourceSha256 ?? null,
      transformIdentity: error.transformIdentity ?? null,
      deviceOwner: this.diagnostics.deviceOwner,
      uncapturedErrors: structuredClone(this.diagnostics.uncapturedErrors),
      deviceLost: structuredClone(this.diagnostics.deviceLost),
      placementLogs: structuredClone(this.diagnostics.placementLogs),
      events: structuredClone(this.diagnostics.events),
    };
  }
  async initialize(source, { width, height, region }) {
    if (this.closed)
      throw new DOMException("Neural engine disposed.", "AbortError");
    const token = this.epoch,
      started = performance.now();
    this.eventOrigin = started;
    this.reference = this.canvasFactory(width, height);
    this.reference
      .getContext("2d")
      .drawImage(
        source,
        region.x,
        region.y,
        region.width,
        region.height,
        0,
        0,
        width,
        height,
      );
    this.current = this.canvasFactory(width, height);
    this.current.getContext("2d").drawImage(this.reference, 0, 0);
    this.conditioning = this.canvasFactory(width, height);
    const input = this.reference
        .getContext("2d")
        .getImageData(0, 0, width, height),
      edge = this.conditioning.getContext("2d").createImageData(width, height),
      gray = new Float32Array(width * height);
    for (let i = 0; i < gray.length; i++)
      gray[i] =
        input.data[i * 4] * 0.2126 +
        input.data[i * 4 + 1] * 0.7152 +
        input.data[i * 4 + 2] * 0.0722;
    const at = (x, y) =>
      gray[
        Math.max(0, Math.min(height - 1, y)) * width +
          Math.max(0, Math.min(width - 1, x))
      ];
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const gx =
            -at(x - 1, y - 1) -
            2 * at(x - 1, y) -
            at(x - 1, y + 1) +
            at(x + 1, y - 1) +
            2 * at(x + 1, y) +
            at(x + 1, y + 1),
          gy =
            -at(x - 1, y - 1) -
            2 * at(x, y - 1) -
            at(x + 1, y - 1) +
            at(x - 1, y + 1) +
            2 * at(x, y + 1) +
            at(x + 1, y + 1),
          i = (y * width + x) * 4,
          value = Math.min(255, Math.hypot(gx, gy) * 0.6);
        edge.data[i] = edge.data[i + 1] = edge.data[i + 2] = value;
        edge.data[i + 3] = 255;
      }
    this.conditioning.getContext("2d").putImageData(edge, 0, 0);
    this.client = this.clientFactory({
      workerFactory: this.workerFactory,
      onDeviceEvent: (event) => this._recordDeviceEvent(event),
      onProgress: (progress) => {
        this.diagnostics.events.push({
          atMs: performance.now() - this.eventOrigin,
          pass: this.currentPass ?? 0,
          phase: progress.phase,
          role: progress.role ?? null,
          requestId: progress.requestId ?? null,
        });
        if (this.diagnostics.events.length > 128)
          this.diagnostics.events.shift();
        if (progress.role && progress.inputMetadata)
          this.diagnostics.sessions[progress.role] = {
            inputMetadata: progress.inputMetadata,
            outputMetadata: progress.outputMetadata,
          };
        this.onProgress?.(progress);
      },
    });
    try {
      const details = await this.client.initialize({
        packId: this.packId,
        profile: "vae_roundtrip",
        verboseLogging: this.verboseLogging,
      });
      if (this.closed || token !== this.epoch)
        throw new DOMException("Neural engine cancelled.", "AbortError");
      this.diagnostics.adapter = details.adapter ?? null;
      this.diagnostics.deviceOwner = details.deviceOwner ?? null;
      this.diagnostics.contracts = details.contracts ?? null;
      this.diagnostics.scaling = details.scaling ?? null;
      this.diagnostics.timings.initializeMs = performance.now() - started;
      return details;
    } catch (error) {
      this._recordFailure(error);
      throw error;
    }
  }
  async renderPass(parameters, pass) {
    if (this.closed)
      throw new DOMException("Neural engine disposed.", "AbortError");
    const token = this.epoch,
      started = performance.now(),
      { width, height } = this.current;
    this.currentPass = pass;
    const input = this.canvasFactory(width, height);
    let bitmap, frame, delta;
    try {
      input.getContext("2d").drawImage(this.current, 0, 0);
      if (parameters.hudOverlay === "pre-pass")
        drawStudyHud(input.getContext("2d"), width, height, {
          pass,
          total: parameters.passes,
          placement: "PRE-PASS",
          backendLabel: this.backendLabel,
        });
      bitmap = await this.createBitmap(input);
      if (this.closed || token !== this.epoch)
        throw new DOMException("Neural engine cancelled.", "AbortError");
      const reply = await this.client.roundTrip(bitmap, { pass });
      if (this.verboseLogging) {
        if (Array.isArray(reply.ortLogs))
          this.diagnostics.ortLogs = structuredClone(reply.ortLogs);
        if (Array.isArray(reply.placementLogs))
          this.diagnostics.placementLogs = structuredClone(reply.placementLogs);
      }
      bitmap = reply.frame;
      if (this.closed || token !== this.epoch)
        throw new DOMException("Neural engine cancelled.", "AbortError");
      frame = this.canvasFactory(width, height);
      const context = frame.getContext("2d");
      context.drawImage(bitmap, 0, 0);
      const result = context.getImageData(0, 0, width, height),
        original = this.reference
          .getContext("2d")
          .getImageData(0, 0, width, height),
        rescue = Math.min(
          1,
          Math.max(0, Number(parameters.originalRescue ?? 25) / 100),
        );
      delta = this.canvasFactory(width, height);
      const deltaContext = delta.getContext("2d"),
        drift = deltaContext.createImageData(width, height);
      let squaredError = 0;
      for (let i = 0; i < result.data.length; i += 4) {
        for (let c = 0; c < 3; c++) {
          result.data[i + c] =
            result.data[i + c] * (1 - rescue) + original.data[i + c] * rescue;
          drift.data[i + c] = Math.min(
            255,
            Math.abs(result.data[i + c] - original.data[i + c]) * 4,
          );
          squaredError += (result.data[i + c] - original.data[i + c]) ** 2;
        }
        result.data[i + 3] = drift.data[i + 3] = 255;
      }
      context.putImageData(result, 0, 0);
      deltaContext.putImageData(drift, 0, 0);
      this.current.getContext("2d").clearRect(0, 0, width, height);
      this.current.getContext("2d").drawImage(frame, 0, 0);
      this.diagnostics.timings.passesMs.push(performance.now() - started);
      const mse = squaredError / (width * height * 3);
      this.diagnostics.metrics.passes.push({
        pass,
        mse,
        psnrDb: mse === 0 ? Infinity : 10 * Math.log10(255 ** 2 / mse),
        originalRescue: parameters.originalRescue ?? 25,
        hudOverlay: parameters.hudOverlay ?? "off",
      });
      return { frame, delta };
    } catch (error) {
      this._recordFailure(error);
      releaseCanvas(frame);
      releaseCanvas(delta);
      throw error;
    } finally {
      releaseCanvas(input);
      bitmap?.close?.();
    }
  }
  cancel() {
    this.epoch++;
    this.client?.cancel();
  }
  dispose() {
    if (this.disposal) return this.disposal;
    this.closed = true;
    this.epoch++;
    const started = performance.now();
    return (this.disposal = (async () => {
      try {
        await this.client?.dispose();
      } finally {
        releaseCanvas(this.current);
        this.current = null;
        this.diagnostics.timings.releaseMs = performance.now() - started;
      }
      // reference and conditioning belong to the adapter's inspection history.
    })());
  }
}
