const MAX_UNCAPTURED_ERRORS = 20;
export function configureIsolatedRuntime(runtime, baseUrl) {
  runtime.env.wasm.wasmPaths = {
    wasm: new URL(
      "../../../vendor/onnxruntime/ort-wasm-simd-threaded.asyncify.wasm",
      baseUrl,
    ).href,
  };
  runtime.env.wasm.numThreads = 1;
  runtime.env.wasm.proxy = false;
  return runtime;
}
export async function createIsolatedWebGpuRuntime({
  navigatorRef = globalThis.navigator,
  importRuntime = () =>
    import("../../../vendor/onnxruntime/ort.webgpu.bundle.min.mjs"),
  baseUrl = import.meta.url,
  onDeviceLost,
  onUncapturedError,
  verboseLogging = false,
} = {}) {
  if (!navigatorRef?.gpu) throw new Error("WebGPU is unavailable.");
  const adapter = await navigatorRef.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  const info = adapter?.info;
  if (
    !adapter ||
    adapter.isFallbackAdapter ||
    info?.isFallbackAdapter ||
    /swiftshader|llvmpipe|lavapipe|software/i.test(
      `${info?.architecture} ${info?.description}`,
    )
  )
    throw new Error("A hardware WebGPU adapter is required.");
  // The B1 VAEs expose float32 tensors. Older hardware may execute them
  // without shader-f16; later fp16 packs must declare that feature explicitly.
  const shaderF16 = adapter.features.has("shader-f16");
  const minimum = 128 * 1024 * 1024;
  if (
    adapter.limits.maxBufferSize < minimum ||
    adapter.limits.maxStorageBufferBindingSize < minimum
  )
    throw new Error(
      "WebGPU buffer limits are insufficient for this VAE contract.",
    );
  const adapterInfo = {
    vendor: info?.vendor || "",
    architecture: info?.architecture || "",
    description: info?.description || "",
    shaderF16,
    features: Array.from(adapter.features),
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
  };
  const runtime = configureIsolatedRuntime(await importRuntime(), baseUrl);
  if (verboseLogging === true) runtime.env.logLevel = "verbose";
  if (runtime.env.webgpu) {
    runtime.env.webgpu.powerPreference = "high-performance";
    runtime.env.webgpu.forceFallbackAdapter = false;
  }
  const origin = performance.now();
  const uncapturedErrors = [];
  const observedDevices = new WeakSet();
  let deviceLost = null;
  const handleUncapturedError = (event) => {
    const gpuError = event?.error;
    const entry = {
      atMs: performance.now() - origin,
      type: gpuError?.constructor?.name || "GPUError",
      message: String(gpuError?.message ?? gpuError ?? "").slice(0, 8192),
    };
    uncapturedErrors.push(entry);
    if (uncapturedErrors.length > MAX_UNCAPTURED_ERRORS)
      uncapturedErrors.shift();
    onUncapturedError?.({ ...entry });
  };
  // ORT creates and owns the GPUDevice so its native requestDevice path wires
  // up correctly in Firefox 162; addEventListener observes errors without
  // overwriting ORT's own device.onuncapturederror handler.
  const observeDevice = (gpuDevice) => {
    if (!gpuDevice || typeof gpuDevice !== "object") return;
    if (observedDevices.has(gpuDevice)) return;
    observedDevices.add(gpuDevice);
    gpuDevice.addEventListener?.("uncapturederror", handleUncapturedError);
    gpuDevice.lost?.then?.((reason) => {
      // ORT destroys its own device when releasing a sequential session (e.g.
      // between vae_encoder and vae_decoder); only unexpected loss is fatal.
      if (reason?.reason === "destroyed") return;
      deviceLost = {
        atMs: performance.now() - origin,
        reason: reason?.reason ?? null,
        message: String(reason?.message || "").slice(0, 8192),
      };
      onDeviceLost?.({ ...deviceLost });
    });
  };
  const getDeviceDiagnostics = () => ({
    uncapturedErrors: uncapturedErrors.map((entry) => ({ ...entry })),
    deviceLost: deviceLost ? { ...deviceLost } : null,
    deviceOwner: "onnxruntime-web",
  });
  return {
    runtime,
    device: null,
    deviceOwner: "onnxruntime-web",
    observeDevice,
    getDeviceDiagnostics,
    adapterInfo,
  };
}
