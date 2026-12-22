import { PackLoader } from "./pack-loader.js";
import { createVaePipeline } from "./vae-pipeline.js";
import { createIsolatedWebGpuRuntime } from "./webgpu-runtime.js";
import { loadBuiltinConditioning } from "./builtin-conditioning.js";
import { nchwToRgba, resolveFit, rgbaToNchw } from "./tensor-utils.js";
import {
  createWorkerConsoleCapture,
  serializeNeuralError,
} from "./worker-diagnostics.js";
// Installed before createIsolatedWebGpuRuntime dynamically imports ORT.
// Capture is opt-in; the normal console always receives its original arguments.
const consoleCapture = createWorkerConsoleCapture();
let activeRequest = null,
  lastFailedRequestId = null,
  activeProfile = "vae_roundtrip",
  closing = false,
  deviceFailure,
  verboseLogging = false;
const post = (message, transfer = []) => self.postMessage(message, transfer);
const pipeline = createVaePipeline({
  loader: new PackLoader(),
  getRuntime: ({
    requiresShaderF16 = false,
    minBufferBytes = 128 * 1024 * 1024,
  } = {}) =>
    createIsolatedWebGpuRuntime({
      baseUrl: import.meta.url,
      verboseLogging,
      requiresShaderF16,
      minBufferBytes,
      onUncapturedError(entry) {
        if (closing) return;
        const targetId = activeRequest ?? lastFailedRequestId;
        if (targetId === null) return;
        post({
          id: targetId,
          type: "uncapturederror",
          error: entry,
        });
      },
      onDeviceLost(reason) {
        if (closing || reason?.reason === "destroyed") return;
        const deviceDiagnostics = pipeline.getDeviceDiagnostics?.() ?? {};
        deviceFailure = Object.assign(
          new Error(`WebGPU device lost: ${reason.message || reason.reason}`),
          { code: "DEVICE_LOST" },
        );
        void pipeline.fail(deviceFailure);
        post({
          id: activeRequest ?? lastFailedRequestId,
          type: "device-lost",
          error: {
            message: deviceFailure.message,
            reason: reason.reason ?? null,
            atMs: reason.atMs ?? null,
            deviceLost: reason,
            ...deviceDiagnostics,
          },
        });
      },
    }),
  onProgress: (progress) =>
    post({ id: activeRequest, type: "progress", progress }),
});
self.addEventListener("message", async ({ data }) => {
  if (!data || !Number.isSafeInteger(data.id) || typeof data.type !== "string")
    return;
  const { id, type } = data;
  // Cancellation is immediate, while dispose waits for ORT to finish and release.
  if (type === "cancel") {
    pipeline.cancel();
    post({ id, type: "cancelled" });
    return;
  }
  if (type === "dispose") {
    closing = true;
    await pipeline.dispose();
    post({ id, type: "disposed" });
    self.close();
    return;
  }
  if (type === "status") {
    post({
      id,
      type: "status",
      executionReady: true,
      profile: activeProfile,
      profiles: ["vae_roundtrip", "full_denoise"],
      webgpuApi: Boolean(self.navigator?.gpu),
      provider: "webgpu",
      cpuFallback: false,
      reason:
        "VAE Round-Trip and Full Denoise require a verified compatible v2 pack and hardware WebGPU.",
    });
    return;
  }
  let output, native, padded;
  try {
    if (activeRequest !== null || closing)
      throw new Error("The neural worker is busy or closing.");
    activeRequest = id;
    if (deviceFailure) throw deviceFailure;
    if (type === "initialize") {
      verboseLogging = data.verboseLogging === true;
      consoleCapture.setEnabled(verboseLogging);
      activeProfile = data.profile || "vae_roundtrip";
      const details = await pipeline.initialize({
        packId: data.packId,
        profile: activeProfile,
        verboseLogging,
      });
      post({ id, type: "initialized", ...details });
    } else if (type === "run") {
      if (!data.frame || data.frame.width < 1 || data.frame.height < 1)
        throw new Error("A valid owned input frame is required.");
      const fit = resolveFit(data.frame.width, data.frame.height);
      padded = new OffscreenCanvas(512, 512);
      const context = padded.getContext("2d", { willReadFrequently: true });
      context.fillStyle = "rgb(127,127,127)";
      context.fillRect(0, 0, 512, 512);
      context.drawImage(data.frame, fit.x, fit.y, fit.fitWidth, fit.fitHeight);
      const input = rgbaToNchw(
        context.getImageData(0, 0, 512, 512).data,
        512,
        512,
      );
      let result,
        lcm = null;
      if (activeProfile === "full_denoise") {
        const conditioning = await loadBuiltinConditioning(
          data.conditioningPresetId || "neutral",
        );
        const denoise = await pipeline.fullDenoise(input, {
          conditioning,
          strength: data.strength ?? 0.55,
          steps: data.steps ?? 4,
          seed: data.seed ?? 42,
          seedMode: data.seedMode ?? "fixed",
          pass: data.pass ?? 1,
          requestId: id,
          passId: data.pass ?? null,
        });
        result = denoise.image;
        lcm = {
          ...denoise.lcm,
          conditioningPresetId: conditioning.presetId,
          conditioningContractId: conditioning.conditioningContractId,
        };
      } else {
        result = await pipeline.roundTrip(input, {
          requestId: id,
          passId: data.pass ?? null,
        });
      }
      context.putImageData(
        new ImageData(nchwToRgba(result, 512, 512), 512, 512),
        0,
        0,
      );
      native = new OffscreenCanvas(fit.width, fit.height);
      native
        .getContext("2d")
        .drawImage(
          padded,
          fit.x,
          fit.y,
          fit.fitWidth,
          fit.fitHeight,
          0,
          0,
          fit.width,
          fit.height,
        );
      output = native.transferToImageBitmap();
      const memory = self.performance?.memory
        ? {
            usedJSHeapSize: self.performance.memory.usedJSHeapSize,
            totalJSHeapSize: self.performance.memory.totalJSHeapSize,
            jsHeapSizeLimit: self.performance.memory.jsHeapSizeLimit,
          }
        : null;
      post(
        {
          id,
          type: "frame",
          frame: output,
          fit,
          pass: data.pass,
          ...(lcm ? { lcm } : {}),
          memory,
          ...(verboseLogging
            ? {
                ortLogs: consoleCapture.snapshot(),
                placementLogs: consoleCapture.placementSnapshot(),
              }
            : {}),
        },
        [output],
      );
      output = null;
    } else throw new Error("Unknown neural worker operation.");
  } catch (error) {
    lastFailedRequestId = id;
    const deviceDiagnostics = pipeline.getDeviceDiagnostics?.() ?? {};
    post({
      id,
      type: "error",
      error: serializeNeuralError(error, {
        requestId: id,
        passId: data.pass ?? null,
        verboseLogging,
        ortLogs: consoleCapture.snapshot(),
        placementLogs: consoleCapture.placementSnapshot(),
        ...deviceDiagnostics,
      }),
    });
  } finally {
    data.frame?.close?.();
    output?.close?.();
    if (native) native.width = native.height = 1;
    if (padded) padded.width = padded.height = 1;
    if (activeRequest === id) activeRequest = null;
  }
});
