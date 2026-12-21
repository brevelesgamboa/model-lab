import { createSessionPipeline } from "./session-pipeline.js";
async function loadIsolatedWebGpuRuntime() {
  if (!self.navigator?.gpu) throw new Error("WebGPU is unavailable.");
  const adapter = await navigator.gpu.requestAdapter({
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
  const runtime =
    await import("../../../vendor/onnxruntime/ort.webgpu.bundle.min.mjs");
  runtime.env.wasm.wasmPaths = new URL(
    "../../../vendor/onnxruntime/",
    import.meta.url,
  ).href;
  runtime.env.wasm.numThreads = 1;
  runtime.env.wasm.proxy = false;
  return runtime;
}
// Session/tensor orchestration is testable now; actual model execution is gated
// until the graph, scheduler, and conditioning contract are validated in B.
const pipeline = createSessionPipeline({
  enabled: false,
  getRuntime: loadIsolatedWebGpuRuntime,
});
self.addEventListener("message", async ({ data }) => {
  if (!data || typeof data.type !== "string") return;
  const id = data.id ?? null;
  try {
    if (data.type === "status")
      self.postMessage({
        id,
        type: "status",
        executionReady: false,
        webgpuApi: Boolean(self.navigator?.gpu),
        provider: "webgpu",
        cpuFallback: false,
        reason:
          "Neural execution arrives in Milestone B. Shader Baseline is ready.",
      });
    else if (data.type === "cancel") {
      pipeline.cancel();
      self.postMessage({ id, type: "cancelled" });
    } else if (data.type === "dispose") {
      await pipeline.dispose();
      self.postMessage({ id, type: "disposed" });
      self.close();
    } else if (data.type === "initialize")
      await pipeline.initialize(data.graphs || []);
    else if (data.type === "run")
      await pipeline.run(data.role, data.feeds || {});
    else throw new Error("Unknown neural worker operation.");
  } catch (error) {
    self.postMessage({
      id,
      type: "error",
      error: {
        name: error.name,
        code: error.code || "NEURAL_ERROR",
        message: error.message,
      },
    });
  }
});
