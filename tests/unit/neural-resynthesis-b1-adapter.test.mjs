import test from "node:test";
import assert from "node:assert/strict";
import { NeuralResynthesisModel } from "../../assets/js/models/neural-resynthesis.js";
import { normalizeResynthesisParameters } from "../../assets/js/models/neural-resynthesis/parameters.js";
const flush = async () => {
  for (let i = 0; i < 60; i++) await Promise.resolve();
};
function canvas(width = 1, height = 1) {
  return {
    width,
    height,
    getContext: () => ({
      drawImage() {},
      save() {},
      restore() {},
      fillRect() {},
    }),
  };
}
function fixture({ initialize, run, release } = {}) {
  const scheduled = new Map(),
    engines = [];
  let index = 0;
  function create(neural) {
    const engine = {
      neural,
      disposed: 0,
      cancelled: 0,
      initialize(source, opts) {
        this.options = opts;
        this.reference = canvas(opts.width, opts.height);
        this.conditioning = canvas(opts.width, opts.height);
        return initialize?.(this, source, opts);
      },
      renderPass(p, pass) {
        return (
          run?.(this, p, pass) ?? {
            frame: canvas(this.reference.width, this.reference.height),
            delta: canvas(),
          }
        );
      },
      cancel() {
        this.cancelled++;
      },
      async dispose() {
        this.disposed++;
        await release?.(this);
      },
      getDiagnostics() {
        return { released: this.disposed > 0 };
      },
    };
    engines.push(engine);
    return engine;
  }
  const model = new NeuralResynthesisModel({
    canvasFactory: canvas,
    engineFactory: () => create(false),
    neuralEngineFactory: () => create(true),
    schedule(cb) {
      scheduled.set(++index, cb);
      return index;
    },
    cancelSchedule(id) {
      scheduled.delete(id);
    },
  });
  model.setSource(canvas(800, 400));
  async function tick() {
    await flush();
    const [key, cb] = scheduled.entries().next().value ?? [];
    if (cb) {
      scheduled.delete(key);
      cb();
      await flush();
    }
  }
  return { model, engines, scheduled, tick };
}
test("neural parameters survive normalization; neural crop ignores baseline percentage", async () => {
  assert.equal(
    normalizeResynthesisParameters({
      processingMode: "vae-roundtrip",
      priorPreset: "empty-prompt",
    }).priorPreset,
    "empty-prompt",
  );
  const { model, engines, tick } = fixture();
  const result = model.start({
    processingMode: "vae-roundtrip",
    passes: 1,
    modelResolution: 25,
    regionMode: "focused-crop",
  });
  await tick();
  await result;
  assert.equal(engines[0].neural, true);
  assert.deepEqual(
    [engines[0].options.width, engines[0].options.height],
    [480, 240],
  );
  assert.equal(model.processingLabel, "VAE ROUND-TRIP");
  assert.equal(model.getDiagnostics().released, true);
});
test("provider failure releases neural resources before explicit Shader Baseline fallback", async () => {
  let free;
  const { model, engines, tick } = fixture({
    initialize(engine) {
      if (engine.neural)
        throw Error("Strict WebGPU provider rejected the graph");
    },
    release(engine) {
      if (engine.neural)
        return new Promise((resolve) => {
          free = resolve;
        });
    },
  });
  const finished = model.start({ processingMode: "vae-roundtrip", passes: 1 });
  await flush();
  assert.equal(engines.length, 1);
  free();
  await tick();
  const result = await finished;
  assert.equal(engines.length, 2);
  assert.equal(engines[1].neural, false);
  assert.match(result.fallbackReason, /Strict WebGPU/);
  assert.equal(model.processingLabel, "SHADER BASELINE");
});
test("user cancellation and late replies never allocate a Shader Baseline fallback", async () => {
  let complete;
  const { model, engines, tick } = fixture({
    run() {
      return new Promise((resolve) => {
        complete = resolve;
      });
    },
  });
  const finished = model.start({ processingMode: "vae-roundtrip", passes: 1 });
  await tick();
  model.cancel();
  const frame = canvas(400, 200);
  complete({ frame, delta: canvas() });
  await model.waitForIdle();
  assert.equal((await finished).cancelled, true);
  assert.equal(engines.length, 1);
  assert.equal(engines[0].cancelled, 1);
  assert.equal(frame.width, 1);
  assert.equal(model.history.length, 0);
  assert.equal(model.fallbackReason, "");
});
test("replacement engine allocation waits for acknowledged release", async () => {
  let free;
  const { model, engines } = fixture({
    release(engine) {
      if (engine === engines[0])
        return new Promise((resolve) => {
          free = resolve;
        });
    },
  });
  void model.start({ processingMode: "vae-roundtrip" });
  await flush();
  model.cancel();
  void model.start({ processingMode: "vae-roundtrip" });
  await flush();
  assert.equal(engines.length, 1);
  free();
  await flush();
  assert.equal(engines.length, 2);
  model.cancel();
  await model.waitForIdle();
});
test("unconfirmed release blocks replacement allocation instead of silently falling back", async () => {
  const { model, engines } = fixture({
    release() {
      throw Error("Worker release unconfirmed");
    },
  });
  void model.start({ processingMode: "vae-roundtrip" });
  await flush();
  model.cancel();
  await assert.rejects(model.waitForIdle(), /release unconfirmed/);
  const result = await model.start({ processingMode: "vae-roundtrip" });
  assert.match(result.error, /release unconfirmed/);
  assert.equal(engines.length, 1);
});
test("Full Denoise remains gated without allocating either engine", async () => {
  const { model, engines } = fixture();
  const result = await model.start({ processingMode: "full-denoise" });
  assert.match(result.error, /pending Milestone B2/);
  assert.equal(engines.length, 0);
});

test("failed neural evidence survives fallback, undefined baseline diagnostics and later baseline runs", async () => {
  const event = {
    phase: "session-create-failed",
    role: "vae_encoder",
    requestId: 2,
    pass: 1,
  };
  const annotation = {
    failedRole: "vae_encoder",
    failedStage: "session-create",
    requestId: 2,
    passId: 1,
    sourceSha256: "f".repeat(64),
    transformIdentity: "simian-posterior-mean-v1",
  };
  const error = Object.assign(
    new Error("CPU EP fallback explicitly disabled"),
    annotation,
    {
      ortLogs: [
        { level: "info", message: "webgpu kernel not found: ShapeGather" },
      ],
    },
  );
  const adapterInfo = {
    vendor: "amd",
    architecture: "rembrandt",
    description: "Radeon 680M",
    shaderF16: true,
    maxBufferSize: 2 ** 30,
    maxStorageBufferBindingSize: 2 ** 28,
    features: ["shader-f16"],
  };
  const evidence = {
    adapter: adapterInfo,
    verboseLogging: true,
    events: [event],
    ortLogs: error.ortLogs,
    failure: { ...annotation, message: error.message, events: [event] },
  };
  const { model, engines, tick } = fixture({
    initialize(engine) {
      engine.getDiagnostics = engine.neural ? () => evidence : undefined;
    },
    run(engine) {
      if (engine.neural) throw error;
    },
  });
  const finished = model.start({ processingMode: "vae-roundtrip", passes: 2 });
  await tick();
  await tick();
  await tick();
  await finished;
  assert.equal(model.processingLabel, "SHADER BASELINE");
  assert.equal(engines[1].getDiagnostics, undefined);
  const retained = model.getDiagnostics().failedNeuralAttempt;
  for (const [key, value] of Object.entries(annotation))
    assert.equal(retained[key], value);
  assert.deepEqual(retained.adapterInfo, adapterInfo);
  assert.deepEqual(retained.events, [event]);
  assert.deepEqual(retained.ortLogs, error.ortLogs);
  assert.equal(retained.verboseLogging, true);
  // Export callers cannot mutate the saved snapshot.
  retained.ortLogs[0].message = "changed";
  assert.match(
    model.getDiagnostics().failedNeuralAttempt.ortLogs[0].message,
    /ShapeGather/,
  );
  const baseline = model.start({
    processingMode: "shader-baseline",
    passes: 1,
  });
  await tick();
  await baseline;
  assert.equal(
    model.getDiagnostics().failedNeuralAttempt.sourceSha256,
    annotation.sourceSha256,
  );
});

test("late session rejection after cancellation never publishes a failed neural attempt", async () => {
  let rejectPass;
  const { model, engines, tick } = fixture({
    run() {
      return new Promise((_resolve, reject) => {
        rejectPass = reject;
      });
    },
  });
  const finished = model.start({ processingMode: "vae-roundtrip", passes: 1 });
  await tick();
  model.cancel();
  rejectPass(
    Object.assign(new Error("late strict provider failure"), {
      failedRole: "vae_encoder",
      failedStage: "session-create",
      requestId: 2,
      passId: 1,
    }),
  );
  await model.waitForIdle();
  assert.equal((await finished).cancelled, true);
  assert.equal(model.getDiagnostics().failedNeuralAttempt, null);
  assert.equal(engines.length, 1);
});

test("failedNeuralAttempt captures device diagnostics with verboseLogging off and attaches late events", async () => {
  let emitDeviceEvent;
  const scheduled = new Map();
  let index = 0;
  const deviceDiag = {
    uncapturedErrors: [
      { atMs: 14, type: "GPUValidationError", message: "transpose mismatch" },
    ],
    deviceOwner: "onnxruntime-web",
    placementLogs: [],
    deviceLost: null,
  };
  const model = new NeuralResynthesisModel({
    canvasFactory: canvas,
    schedule(cb) {
      scheduled.set(++index, cb);
      return index;
    },
    cancelSchedule(id) {
      scheduled.delete(id);
    },
    engineFactory: () => ({
      initialize(_s, opts) {
        this.reference = canvas(opts.width, opts.height);
        this.conditioning = canvas(opts.width, opts.height);
      },
      renderPass() {
        return { frame: canvas(800, 400), delta: canvas() };
      },
      dispose() {},
    }),
    neuralEngineFactory: (opts) => {
      emitDeviceEvent = opts.onDeviceEvent;
      return {
        initialize() {
          throw Object.assign(
            new Error("Failed to wait for the operation:3"),
            { verboseLogging: false, ortLogs: [], ...deviceDiag },
          );
        },
        dispose() {},
        getDiagnostics() {
          return {
            verboseLogging: false,
            ortLogs: [],
            events: [],
            ...deviceDiag,
          };
        },
      };
    },
  });
  model.setSource(canvas(800, 400));
  const finished = model.start({ processingMode: "vae-roundtrip", passes: 1 });
  await flush();
  emitDeviceEvent({
    type: "uncapturederror",
    entry: { atMs: 15, type: "GPUInternalError", message: "late driver error" },
  });
  emitDeviceEvent({
    type: "device-lost",
    deviceLost: { atMs: 16, reason: "unknown", message: "device reset" },
  });
  const [key, cb] = scheduled.entries().next().value ?? [];
  if (cb) {
    scheduled.delete(key);
    cb();
  }
  await finished;
  const retained = model.getDiagnostics().failedNeuralAttempt;
  assert.equal(retained.verboseLogging, false);
  assert.deepEqual(retained.ortLogs, []);
  assert.equal(retained.deviceOwner, "onnxruntime-web");
  assert.equal(retained.uncapturedErrors.length, 2);
  assert.equal(retained.uncapturedErrors[1].message, "late driver error");
  assert.deepEqual(retained.deviceLost, {
    atMs: 16,
    reason: "unknown",
    message: "device reset",
  });
});
