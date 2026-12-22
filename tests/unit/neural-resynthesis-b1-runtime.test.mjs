import test from "node:test";
import assert from "node:assert/strict";
import {
  float32ToFloat16,
  float16ToFloat32,
  toFloat32,
  toTensorData,
  resolveFit,
  rgbaToNchw,
  nchwToRgba,
  posteriorMean,
  mapLatentScaling,
} from "../../assets/js/models/neural-resynthesis/tensor-utils.js";
import {
  configureIsolatedRuntime,
  createIsolatedWebGpuRuntime,
} from "../../assets/js/models/neural-resynthesis/webgpu-runtime.js";
import {
  NeuralWorkerClient,
  neuralWorkerUrl,
  isNeuralCancellation,
} from "../../assets/js/models/neural-resynthesis/worker-client.js";
import {
  createVaePipeline,
  validateVaeArtifacts,
} from "../../assets/js/models/neural-resynthesis/vae-pipeline.js";
import { strictWebGpuSessionOptions } from "../../assets/js/models/neural-resynthesis/session-pipeline.js";
import { NeuralVaeEngine } from "../../assets/js/models/neural-resynthesis/neural-engine.js";
const flush = async () => {
  for (let i = 0; i < 20; i++) await Promise.resolve();
};
test("IEEE half conversion preserves signed zeros, subnormals, infinities and ties-to-even", () => {
  for (const [value, bits] of [
    [0, 0],
    [-0, 0x8000],
    [1, 0x3c00],
    [-2, 0xc000],
    [65504, 0x7bff],
    [2 ** -24, 1],
    [2 ** -25, 0],
    [Infinity, 0x7c00],
    [-Infinity, 0xfc00],
    [1 + 2 ** -11, 0x3c00],
    [1 + 3 * 2 ** -11, 0x3c02],
  ]) {
    assert.equal(float32ToFloat16(value), bits);
  }
  assert.equal(float16ToFloat32(0x0001), 2 ** -24);
  assert.equal(Object.is(float16ToFloat32(0x8000), -0), true);
  assert.equal(Number.isNaN(float16ToFloat32(0x7e01)), true);
  assert.equal(float32ToFloat16(NaN) & 0x7c00, 0x7c00);
  // Exhaust all finite half bit patterns, including both subnormal ranges.
  for (let bits = 0; bits < 65536; bits++)
    if ((bits & 0x7c00) !== 0x7c00)
      assert.equal(float32ToFloat16(float16ToFloat32(bits)), bits);
  const source = new Float32Array([1, -2, 0.5]);
  assert.deepEqual(
    [...toTensorData(source, "float16")],
    [0x3c00, 0xc000, 0x3800],
  );
  assert.deepEqual(
    [...toFloat32(toTensorData(source, "float16"), "float16")],
    [...source],
  );
});
test("fixed fit/padding is reversible for landscape, portrait, odd crops and planar RGB", () => {
  for (const [width, height] of [
    [640, 480],
    [480, 640],
    [307, 230],
    [1, 2048],
    [512, 512],
  ]) {
    const fit = resolveFit(width, height);
    assert.equal(fit.size, 512);
    assert.equal(Math.max(fit.fitWidth, fit.fitHeight), 512);
    assert.ok(
      fit.x >= 0 &&
        fit.y >= 0 &&
        fit.x + fit.fitWidth <= 512 &&
        fit.y + fit.fitHeight <= 512,
    );
    for (const [x, y] of [
      [0, 0],
      [width, height],
      [width / 2, height / 2],
    ]) {
      const px = fit.x + (x / width) * fit.fitWidth,
        py = fit.y + (y / height) * fit.fitHeight;
      assert.ok(Math.abs(((px - fit.x) / fit.fitWidth) * width - x) < 1e-9);
      assert.ok(Math.abs(((py - fit.y) / fit.fitHeight) * height - y) < 1e-9);
    }
  }
  const rgba = new Uint8ClampedArray([0, 128, 255, 255, 31, 89, 173, 255]);
  assert.deepEqual(nchwToRgba(rgbaToNchw(rgba, 2, 1), 2, 1), rgba);
  assert.throws(
    () => nchwToRgba(new Float32Array([NaN, 0, 0]), 1, 1),
    /Nonfinite/,
  );
});
test("posterior means and scaling ownership prevent stochastic or double-scaled Round-Trip", () => {
  const moments = new Float32Array(8 * 64 * 64).fill(8);
  moments.fill(0.5, 0, 4 * 64 * 64);
  const mean = posteriorMean(moments, [1, 8, 64, 64], "moments");
  assert.equal(mean.length, 4 * 64 * 64);
  assert.equal(
    mean.every((v) => v === 0.5),
    true,
  );
  assert.throws(
    () => posteriorMean(mean, [1, 4, 64, 64], "sample"),
    /posterior/,
  );
  const raw = { factor: 0.18215, output: "raw" },
    rawDecoder = { factor: 0.18215, input: "raw" },
    scaledDecoder = { factor: 0.18215, input: "scaled" };
  assert.equal(mapLatentScaling(mean, raw, rawDecoder)[0], 0.5);
  assert.ok(
    Math.abs(mapLatentScaling(mean, raw, scaledDecoder)[0] - 0.5 * 0.18215) <
      1e-8,
  );
  assert.throws(
    () => mapLatentScaling(mean, raw, { factor: 1, input: "raw" }),
    /ownership/,
  );
});
test("isolated runtime uses bundled glue/object WASM path and defaults to ORT-owned WebGPU device after hardware checks", async () => {
  const runtime = { env: { wasm: {}, webgpu: {} } },
    requestDeviceCalls = [];
  const adapter = {
    features: new Set(["shader-f16"]),
    limits: {
      maxBufferSize: 256 * 1024 * 1024,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
    },
    info: { description: "Hardware GPU" },
    async requestDevice(options) {
      requestDeviceCalls.push(options);
      throw new Error("should not pre-create device");
    },
  };
  const environment = await createIsolatedWebGpuRuntime({
    navigatorRef: {
      gpu: {
        async requestAdapter() {
          return adapter;
        },
      },
    },
    importRuntime: async () => runtime,
    baseUrl:
      "https://example.test/project/assets/js/models/neural-resynthesis/neural.worker.js",
  });
  assert.equal(environment.device, null);
  assert.equal(environment.deviceOwner, "onnxruntime-web");
  assert.equal(requestDeviceCalls.length, 0);
  assert.equal(runtime.env.webgpu.powerPreference, "high-performance");
  assert.equal(runtime.env.webgpu.forceFallbackAdapter, false);
  assert.deepEqual(runtime.env.wasm.wasmPaths, {
    wasm: "https://example.test/project/assets/vendor/onnxruntime/ort-wasm-simd-threaded.asyncify.wasm",
  });
  assert.equal(runtime.env.wasm.numThreads, 1);
  assert.equal(runtime.env.wasm.proxy, false);
  assert.deepEqual(
    configureIsolatedRuntime(
      { env: { wasm: {} } },
      "https://a.test/x/assets/js/models/neural-resynthesis/neural.worker.js",
    ).env.wasm.wasmPaths,
    {
      wasm: "https://a.test/x/assets/vendor/onnxruntime/ort-wasm-simd-threaded.asyncify.wasm",
    },
  );
  await assert.rejects(
    createIsolatedWebGpuRuntime({
      navigatorRef: {
        gpu: {
          async requestAdapter() {
            return { ...adapter, isFallbackAdapter: true };
          },
        },
      },
    }),
    /hardware/,
  );
  const float32Only = await createIsolatedWebGpuRuntime({
    navigatorRef: {
      gpu: {
        async requestAdapter() {
          return { ...adapter, features: new Set() };
        },
      },
    },
    importRuntime: async () => ({ env: { wasm: {}, webgpu: {} } }),
  });
  assert.equal(float32Only.adapterInfo.shaderF16, false);
  assert.equal(requestDeviceCalls.length, 0);
});
class WorkerMock {
  constructor() {
    this.listeners = new Map();
    this.sent = [];
    this.terminated = 0;
  }
  addEventListener(type, fn) {
    this.listeners.set(type, fn);
  }
  postMessage(data, transfer) {
    this.sent.push({ data, transfer });
  }
  reply(data) {
    this.listeners.get("message")({ data });
  }
  terminate() {
    this.terminated++;
  }
}
test("worker RPC correlates replies/progress and closes stale frames without surfacing fallback errors", async () => {
  const worker = new WorkerMock(),
    progress = [],
    client = new NeuralWorkerClient({
      workerFactory: () => worker,
      onProgress: (p) => progress.push(p),
    });
  const first = client.request("status"),
    second = client.request("status");
  const [a, b] = worker.sent.map((e) => e.data.id);
  worker.reply({ id: b, type: "status", value: 2 });
  worker.reply({ id: a, type: "progress", progress: { phase: "load" } });
  worker.reply({ id: a, type: "status", value: 1 });
  assert.equal((await first).value, 1);
  assert.equal((await second).value, 2);
  assert.equal(progress[0].requestId, a);
  const frame = {
      closed: 0,
      close() {
        this.closed++;
      },
    },
    pending = client.roundTrip(frame),
    rejected = assert.rejects(pending, { name: "AbortError" });
  const runId = worker.sent.at(-1).data.id;
  client.cancel();
  await rejected;
  const stale = {
    closed: 0,
    close() {
      this.closed++;
    },
  };
  worker.reply({ id: runId, type: "frame", frame: stale });
  assert.equal(stale.closed, 1);
  assert.equal(
    isNeuralCancellation(new DOMException("cancel", "AbortError")),
    true,
  );
  assert.equal(isNeuralCancellation({ code: "STALE_REPLY" }), true);
  assert.equal(isNeuralCancellation(Error("unsupported GPU op")), false);
  const done = client.dispose();
  assert.equal(worker.terminated, 0);
  worker.reply({ id: worker.sent.at(-1).data.id, type: "disposed" });
  await done;
  assert.equal(worker.terminated, 1);
  assert.equal(
    neuralWorkerUrl(
      "https://a.test/project/assets/js/models/neural-resynthesis/worker-client.js",
    ).href,
    "https://a.test/project/assets/js/models/neural-resynthesis/neural.worker.js",
  );
});
test("worker release timeout is explicit and never pretends acknowledgement", async () => {
  const worker = new WorkerMock(),
    client = new NeuralWorkerClient({
      workerFactory: () => worker,
      timeoutMs: 5,
    });
  await assert.rejects(client.dispose(), {
    code: "NEURAL_RELEASE_UNCONFIRMED",
  });
  assert.equal(worker.terminated, 1);
});
function graph(role, id, inputDims, outputDims) {
  return {
    id,
    kind: "graph",
    role,
    path: `${id}.onnx`,
    externalData: [],
    contract: {
      imageRange: "minus-one-to-one",
      inputs: [{ name: "input", dtype: "float32", dims: inputDims }],
      outputs: [{ name: "output", dtype: "float32", dims: outputDims }],
    },
    scaling:
      role === "vae_encoder"
        ? { factor: 0.18215, output: "raw", representation: "posterior-mean" }
        : { factor: 0.18215, input: "raw" },
  };
}
function pipelineFixture({
  createHook,
  runHook,
  releaseHook,
  disposeHook,
  outputsHook,
} = {}) {
  const encoder = graph(
      "vae_encoder",
      "encoder",
      [1, 3, 512, 512],
      [1, 4, 64, 64],
    ),
    decoder = graph("vae_decoder", "decoder", [1, 4, 64, 64], [1, 3, 512, 512]),
    manifest = {
      version: 2,
      artifacts: [encoder, decoder],
      profiles: {
        vae_roundtrip: {
          artifacts: { vae_encoder: "encoder", vae_decoder: "decoder" },
        },
      },
    },
    record = { id: "pair", verified: true, executionReady: true, manifest },
    events = [],
    device = {
      destroy() {
        events.push("destroy");
      },
    },
    loader = {
      async inspect() {
        return record;
      },
      async readArtifact(_id, path) {
        events.push(`read:${path}`);
        return new Blob([new Uint8Array([path.startsWith("encoder") ? 1 : 2])]);
      },
    };
  const runtime = {
    Tensor: class {
      constructor(type, data, dims) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
      dispose() {
        events.push("input-dispose");
        disposeHook?.("input");
      }
    },
    InferenceSession: {
      async create(bytes, options) {
        const role = bytes[0] === 1 ? "encoder" : "decoder",
          g = role === "encoder" ? encoder : decoder;
        events.push(`create:${role}`);
        assert.equal(options.executionProviders[0].device, device);
        assert.equal(options.extra.session.disable_cpu_ep_fallback, "1");
        await createHook?.(role);
        return {
          inputNames: ["input"],
          outputNames: ["output"],
          inputMetadata: [
            {
              name: "input",
              type: "float32",
              shape: g.contract.inputs[0].dims,
            },
          ],
          outputMetadata: [
            {
              name: "output",
              type: "float32",
              shape: g.contract.outputs[0].dims,
            },
          ],
          async run(feeds) {
            events.push(`run:${role}`);
            await runHook?.(role, feeds);
            const outputs = {
              output: {
                type: "float32",
                dims: g.contract.outputs[0].dims,
                data: new Float32Array(
                  g.contract.outputs[0].dims.reduce((a, b) => a * b, 1),
                ).fill(0.25),
                dispose() {
                  events.push(`output-dispose:${role}`);
                  disposeHook?.("output");
                },
              },
            };
            outputsHook?.(outputs, feeds);
            return outputs;
          },
          async release() {
            events.push(`release:${role}`);
            await releaseHook?.(role);
          },
        };
      },
    },
  };
  return {
    pipeline: createVaePipeline({
      loader,
      getRuntime: async () => ({ runtime, device }),
    }),
    manifest,
    record,
    events,
  };
}
test("VAE sessions run sequentially, validate actual metadata and release every owned tensor", async () => {
  const { pipeline, events, manifest } = pipelineFixture();
  assert.equal(validateVaeArtifacts(manifest).encoder.id, "encoder");
  const initialized = await pipeline.initialize({ packId: "pair" });
  assert.deepEqual(initialized.scaling, {
    encoder: {
      factor: 0.18215,
      output: "raw",
      representation: "posterior-mean",
    },
    decoder: { factor: 0.18215, input: "raw" },
  });
  const output = await pipeline.roundTrip(new Float32Array(3 * 512 * 512));
  assert.equal(output.length, 3 * 512 * 512);
  assert.ok(
    events.indexOf("release:encoder") < events.indexOf("create:decoder"),
  );
  assert.equal(events.filter((e) => e === "input-dispose").length, 2);
  assert.equal(events.filter((e) => e.startsWith("output-dispose")).length, 2);
  await pipeline.dispose();
  assert.equal(events.at(-1), "destroy");
  await assert.rejects(pipeline.roundTrip(new Float32Array(3 * 512 * 512)), {
    name: "AbortError",
  });
});
test("strict provider failure never retries CPU and Full Denoise/missing provenance contracts stay gated", async () => {
  let creates = 0;
  const f = pipelineFixture({
    createHook() {
      creates++;
      throw Error("Unsupported GPU operator");
    },
  });
  await f.pipeline.initialize({ packId: "pair" });
  await assert.rejects(
    f.pipeline.roundTrip(new Float32Array(3 * 512 * 512)),
    /Unsupported GPU/,
  );
  assert.equal(creates, 1);
  await f.pipeline.dispose();
  assert.throws(() => validateVaeArtifacts(f.manifest, "full_denoise"), {
    code: "FULL_DENOISE_PACK_REQUIRED",
  });
  f.manifest.artifacts[0].scaling.representation = "sample";
  assert.throws(() => validateVaeArtifacts(f.manifest), /posterior/);
  f.manifest.version = 1;
  assert.throws(() => validateVaeArtifacts(f.manifest), /legacy/);
});
test("cancel fences stale output and disposal awaits encoder release before device destruction", async () => {
  let finish, release;
  const f = pipelineFixture({
    runHook: () =>
      new Promise((r) => {
        finish = r;
      }),
    releaseHook: () =>
      new Promise((r) => {
        release = r;
      }),
  });
  await f.pipeline.initialize({ packId: "pair" });
  const run = f.pipeline.roundTrip(new Float32Array(3 * 512 * 512)),
    rejected = assert.rejects(run, { name: "AbortError" });
  await flush();
  assert.equal(typeof finish, "function");
  f.pipeline.cancel();
  const done = f.pipeline.dispose();
  assert.equal(f.events.includes("destroy"), false);
  finish();
  await flush();
  assert.equal(typeof release, "function");
  assert.equal(f.events.includes("destroy"), false);
  release();
  await rejected;
  await done;
  assert.equal(f.events.at(-1), "destroy");
  assert.equal(f.events.includes("create:decoder"), false);
});
test("throwing tensor disposals still attempt every unique tensor and await session release", async () => {
  let finishRelease,
    completed = false;
  const disposed = [],
    f = pipelineFixture({
      disposeHook(kind) {
        disposed.push(kind);
        throw Error(`${kind} cleanup`);
      },
      outputsHook(outputs, feeds) {
        outputs.inputAlias = feeds.input;
        outputs.extra = {
          dispose() {
            disposed.push("extra");
            throw Error("extra cleanup");
          },
        };
      },
      releaseHook() {
        return new Promise((resolve) => {
          finishRelease = resolve;
        });
      },
    });
  await f.pipeline.initialize({ packId: "pair" });
  const run = f.pipeline.roundTrip(new Float32Array(3 * 512 * 512)),
    rejected = assert.rejects(run, (error) => {
      assert.equal(error.code, "NEURAL_CLEANUP_FAILED");
      assert.equal(error.errors.length, 3);
      completed = true;
      return true;
    });
  await flush();
  assert.equal(typeof finishRelease, "function");
  assert.equal(completed, false);
  assert.deepEqual([...disposed].sort(), ["extra", "input", "output"]);
  assert.equal(f.events.includes("create:decoder"), false);
  finishRelease();
  await rejected;
  await f.pipeline.dispose();
  assert.equal(f.events.at(-1), "destroy");
});
function memoryCanvas(width = 1, height = 1) {
  const canvas = {
    width,
    height,
    pixels: new Uint8ClampedArray(width * height * 4),
    marks: [],
  };
  const context = {
    drawImage(source) {
      canvas.pixels.set(source.pixels);
    },
    getImageData() {
      return { data: canvas.pixels.slice(), width, height };
    },
    createImageData() {
      return { data: new Uint8ClampedArray(width * height * 4), width, height };
    },
    putImageData(image) {
      canvas.pixels.set(image.data);
    },
    clearRect() {
      canvas.pixels.fill(0);
    },
    save() {},
    restore() {},
    scale() {},
    fillRect() {},
    fillText(text) {
      canvas.marks.push(text);
    },
  };
  canvas.getContext = () => context;
  return canvas;
}
test("VAE engine preserves rescue/drift, pre-pass labels, correlated frame ownership and awaited release", async () => {
  const source = memoryCanvas(2, 1);
  source.pixels.set([40, 80, 120, 255, 80, 120, 160, 255]);
  const sent = [],
    replies = [],
    progress = [];
  let acknowledge, options;
  const engine = new NeuralVaeEngine({
    packId: "pair",
    canvasFactory: memoryCanvas,
    createBitmap: async (canvas) => ({
      pixels: canvas.pixels.slice(),
      marks: canvas.marks.slice(),
      close() {},
    }),
    onProgress: (p) => progress.push(p),
    clientFactory(o) {
      options = o;
      return {
        async initialize() {
          return {
            adapter: { description: "test" },
            contracts: { encoder: {} },
          };
        },
        async roundTrip(bitmap) {
          sent.push(bitmap);
          const frame = {
            pixels: new Uint8ClampedArray([
              140, 180, 220, 255, 180, 220, 255, 255,
            ]),
            closes: 0,
            close() {
              this.closes++;
            },
          };
          replies.push(frame);
          return { frame };
        },
        cancel() {},
        dispose() {
          return new Promise((r) => {
            acknowledge = r;
          });
        },
      };
    },
  });
  await engine.initialize(source, {
    width: 2,
    height: 1,
    region: { x: 0, y: 0, width: 2, height: 1 },
  });
  options.onProgress({
    role: "vae_encoder",
    phase: "running",
    inputMetadata: [{ name: "sample" }],
    outputMetadata: [{ name: "mean" }],
  });
  const result = await engine.renderPass(
    { originalRescue: 50, hudOverlay: "pre-pass", passes: 1 },
    1,
  );
  assert.equal(
    sent[0].marks.some((m) => m.includes("VAE ROUND-TRIP")),
    true,
  );
  assert.equal(result.frame.pixels[0], 90);
  assert.equal(result.delta.pixels[0], 200);
  assert.equal(replies[0].closes, 1);
  const metric = engine.getDiagnostics().metrics.passes[0];
  assert.equal(metric.pass, 1);
  assert.ok(metric.mse > 0 && Number.isFinite(metric.psnrDb));
  assert.equal(
    engine.getDiagnostics().sessions.vae_encoder.inputMetadata[0].name,
    "sample",
  );
  assert.equal(progress.length, 1);
  const event = engine.getDiagnostics().events[0];
  assert.equal(event.phase, "running");
  assert.equal(event.role, "vae_encoder");
  assert.ok(event.atMs >= 0);
  assert.equal(progress[0].inputMetadata[0].name, "sample");
  for (let index = 0; index < 130; index++)
    options.onProgress({ phase: "releasing-session", role: "vae_encoder" });
  assert.equal(engine.getDiagnostics().events.length, 128);
  let released = false;
  const done = engine.dispose().then(() => {
    released = true;
  });
  await flush();
  assert.equal(released, false);
  assert.equal(engine.current.width, 2);
  acknowledge();
  await done;
  assert.equal(engine.current, null);
  assert.ok(engine.getDiagnostics().timings.releaseMs >= 0);
});

test("VAE engine forwards opt-in logging and snapshots role events and logs before failure cleanup", async () => {
  const source = memoryCanvas(2, 1);
  let clientOptions, initialization;
  const annotation = {
    failedRole: "vae_decoder",
    failedStage: "session-create",
    requestId: 9,
    passId: 3,
    sourceSha256: "d".repeat(64),
    transformIdentity: null,
  };
  const ortLogs = [
    { level: "info", message: "webgpu kernel not found: /decoder/shape" },
  ];
  const engine = new NeuralVaeEngine({
    packId: "pair",
    verboseLogging: true,
    canvasFactory: memoryCanvas,
    createBitmap: async () => ({ close() {} }),
    clientFactory(options) {
      clientOptions = options;
      return {
        async initialize(options) {
          initialization = options;
          return {
            adapter: { features: ["shader-f16"], description: "hardware" },
          };
        },
        async roundTrip(_bitmap, options) {
          assert.equal(options.pass, 3);
          clientOptions.onProgress({
            phase: "session-create-failed",
            role: "vae_decoder",
            requestId: 9,
          });
          throw Object.assign(
            new Error("strict provider failure"),
            annotation,
            { ortLogs },
          );
        },
        cancel() {},
        async dispose() {},
      };
    },
  });
  await engine.initialize(source, {
    width: 2,
    height: 1,
    region: { x: 0, y: 0, width: 2, height: 1 },
  });
  assert.equal(initialization.verboseLogging, true);
  await assert.rejects(
    engine.renderPass({ passes: 3 }, 3),
    /strict provider failure/,
  );
  const diagnostics = engine.getDiagnostics();
  for (const [key, value] of Object.entries(annotation))
    assert.equal(diagnostics.failure[key], value);
  assert.deepEqual(diagnostics.adapter.features, ["shader-f16"]);
  assert.deepEqual(diagnostics.ortLogs, ortLogs);
  assert.equal(diagnostics.failure.events.at(-1).role, "vae_decoder");
  assert.equal(diagnostics.failure.events.at(-1).pass, 3);
  clientOptions.onProgress({
    phase: "releasing-session",
    role: "vae_decoder",
    requestId: 10,
  });
  assert.equal(
    engine.getDiagnostics().failure.events.at(-1).phase,
    "session-create-failed",
  );
  await engine.dispose();
});

test("validationMode full is gated by strict verboseLogging and preserves disable_cpu_ep_fallback", () => {
  const device = { id: "dev" };
  for (const verboseLogging of [undefined, false, "true", 1]) {
    const opts = strictWebGpuSessionOptions([], device, null, {
      verboseLogging,
    });
    assert.deepEqual(opts.executionProviders, [{ name: "webgpu", device }]);
    assert.equal(opts.extra.session.disable_cpu_ep_fallback, "1");
    assert.equal(
      strictWebGpuSessionOptions([], undefined, null, { verboseLogging })
        .executionProviders[0],
      "webgpu",
    );
  }
  const verboseOpts = strictWebGpuSessionOptions([], device, null, {
    verboseLogging: true,
  });
  assert.deepEqual(verboseOpts.executionProviders, [
    { name: "webgpu", device, validationMode: "full" },
  ]);
  assert.equal(verboseOpts.extra.session.disable_cpu_ep_fallback, "1");
  assert.deepEqual(
    strictWebGpuSessionOptions([], undefined, null, { verboseLogging: true })
      .executionProviders,
    [{ name: "webgpu", validationMode: "full" }],
  );
});

test("worker client forwards late uncapturederror and device-lost events after error settles", async () => {
  const worker = new WorkerMock();
  const deviceEvents = [];
  const client = new NeuralWorkerClient({
    workerFactory: () => worker,
    onDeviceEvent: (event) => deviceEvents.push(event),
  });
  const initPromise = client.initialize({ packId: "pair" });
  const reqId = worker.sent.at(-1).data.id;
  worker.reply({
    id: reqId,
    type: "error",
    error: {
      message: "Failed to wait for the operation:3",
      verboseLogging: false,
      ortLogs: [],
      uncapturedErrors: [],
      deviceLost: null,
      requestedFeatures: ["shader-f16"],
      requestedLimits: {
        maxBufferSize: 2147483644,
        maxStorageBufferBindingSize: 2147483644,
      },
    },
  });
  await assert.rejects(initPromise, /Failed to wait for the operation:3/);
  assert.equal(client.pending.size, 0);
  worker.reply({
    id: reqId,
    type: "uncapturederror",
    error: { atMs: 14.5, type: "GPUValidationError", message: "bad bind group" },
  });
  worker.reply({
    id: reqId,
    type: "device-lost",
    error: {
      message: "WebGPU device lost: unknown",
      reason: "unknown",
      atMs: 15.2,
      deviceLost: { atMs: 15.2, reason: "unknown", message: "gpu hung" },
    },
  });
  assert.equal(deviceEvents.length, 2);
  assert.equal(deviceEvents[0].type, "uncapturederror");
  assert.equal(deviceEvents[0].entry.message, "bad bind group");
  assert.equal(deviceEvents[1].type, "device-lost");
  assert.equal(deviceEvents[1].deviceLost.reason, "unknown");
  const disposed = client.dispose();
  worker.reply({ id: worker.sent.at(-1).data.id, type: "disposed" });
  await disposed;
});

test("VAE pipeline defaults to ORT-owned device, observes runtime.env.webgpu.device, and keeps disable_cpu_ep_fallback", async () => {
  const encoder = graph(
      "vae_encoder",
      "encoder",
      [1, 3, 512, 512],
      [1, 4, 64, 64],
    ),
    decoder = graph("vae_decoder", "decoder", [1, 4, 64, 64], [1, 3, 512, 512]),
    manifest = {
      version: 2,
      artifacts: [encoder, decoder],
      profiles: {
        vae_roundtrip: {
          artifacts: { vae_encoder: "encoder", vae_decoder: "decoder" },
        },
      },
    },
    seenOptions = [],
    observed = [],
    ortGpuDevice = { id: "ort-owned" };
  const pipeline = createVaePipeline({
    loader: {
      async inspect() {
        return { id: "pair", verified: true, executionReady: true, manifest };
      },
      async readArtifact(_id, path) {
        return new Blob([new Uint8Array([path.startsWith("encoder") ? 1 : 2])]);
      },
    },
    getRuntime: async ({ verboseLogging }) => {
      assert.equal(verboseLogging, true);
      const runtime = {
        env: { webgpu: {} },
        Tensor: class {
          constructor(type, data, dims) {
            this.type = type;
            this.data = data;
            this.dims = dims;
          }
          dispose() {}
        },
        InferenceSession: {
          async create(bytes, options) {
            seenOptions.push(options);
            runtime.env.webgpu.device = ortGpuDevice;
            const g = bytes[0] === 1 ? encoder : decoder;
            return {
              inputNames: ["input"],
              outputNames: ["output"],
              inputMetadata: [
                {
                  name: "input",
                  type: "float32",
                  shape: g.contract.inputs[0].dims,
                },
              ],
              outputMetadata: [
                {
                  name: "output",
                  type: "float32",
                  shape: g.contract.outputs[0].dims,
                },
              ],
              async run() {
                return {
                  output: {
                    type: "float32",
                    dims: g.contract.outputs[0].dims,
                    data: new Float32Array(
                      g.contract.outputs[0].dims.reduce((a, b) => a * b, 1),
                    ),
                    dispose() {},
                  },
                };
              },
              async release() {},
            };
          },
        },
      };
      return {
        device: null,
        deviceOwner: "onnxruntime-web",
        observeDevice: (dev) => observed.push(dev),
        runtime,
      };
    },
  });
  const init = await pipeline.initialize({
    packId: "pair",
    verboseLogging: true,
  });
  assert.equal(init.deviceOwner, "onnxruntime-web");
  await pipeline.roundTrip(new Float32Array(3 * 512 * 512));
  assert.equal(seenOptions.length, 2);
  assert.deepEqual(observed, [ortGpuDevice, ortGpuDevice]);
  for (const opts of seenOptions) {
    assert.deepEqual(opts.executionProviders, [
      { name: "webgpu", validationMode: "full" },
    ]);
    assert.equal(opts.extra.session.disable_cpu_ep_fallback, "1");
  }
  await pipeline.dispose();
});

test("VAE engine saves verbose ortLogs and placementLogs on passing round-trip frames", async () => {
  const source = memoryCanvas(2, 1);
  const engine = new NeuralVaeEngine({
    packId: "pair",
    verboseLogging: true,
    canvasFactory: memoryCanvas,
    createBitmap: async (canvas) => ({ pixels: canvas.pixels.slice(), close() {} }),
    clientFactory() {
      return {
        async initialize() {
          return {
            adapter: { description: "Radeon 680M" },
            deviceOwner: "onnxruntime-web",
          };
        },
        async roundTrip() {
          return {
            frame: {
              pixels: new Uint8ClampedArray([10, 20, 30, 255, 40, 50, 60, 255]),
              close() {},
            },
            ortLogs: [
              { level: "info", message: "verbose line" },
              {
                level: "info",
                message: "All nodes placed on [WebGpuExecutionProvider]",
              },
            ],
            placementLogs: [
              {
                level: "info",
                message: "All nodes placed on [WebGpuExecutionProvider]",
              },
            ],
          };
        },
        cancel() {},
        async dispose() {},
      };
    },
  });
  await engine.initialize(source, {
    width: 2,
    height: 1,
    region: { x: 0, y: 0, width: 2, height: 1 },
  });
  await engine.renderPass({ passes: 1, originalRescue: 0 }, 1);
  const diag = engine.getDiagnostics();
  assert.equal(diag.deviceOwner, "onnxruntime-web");
  assert.equal(diag.ortLogs.length, 2);
  assert.equal(diag.placementLogs.length, 1);
  await engine.dispose();
});
