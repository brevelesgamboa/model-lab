import test from "node:test";
import assert from "node:assert/strict";
import { createPlaybackController } from "../../assets/js/app/playback-controller.js";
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
for (const processingMode of ["vae-roundtrip", "full-denoise"]) {
  for (const passes of [4, 8]) {
    test(`${processingMode} completes ${passes} passes across visibility changes with CLOCK off and no Resume`, async () => {
      let finishPass;
      const started = [],
        states = [];
      const { model, engines, tick, scheduled } = fixture({
        run(engine, p, pass) {
          started.push(pass);
          return new Promise((resolve) => {
            finishPass = () => resolve({ frame: canvas(), delta: canvas() });
          });
        },
      });
      model.setWeightPack({
        id: "multi-pass-fixture",
        executionReady: true,
        profiles: ["vae_roundtrip", "full_denoise"],
      });
      model.onStateChange = (state) => states.push(state);
      let hidden = false;
      const playback = createPlaybackController({
        getModel: () => model,
        getEnabled: () => false,
        getView: () => "lab",
        isHidden: () => hidden,
      });
      playback.sync();
      const finished = model.start({ processingMode, passes });
      for (let pass = 1; pass <= passes; pass++) {
        await tick();
        assert.deepEqual(
          started,
          Array.from({ length: pass }, (_, i) => i + 1),
        );
        hidden = true;
        playback.sync();
        assert.equal(model.isPaused, false);
        finishPass();
        await flush();
        assert.equal(model.completedPasses, pass);
        assert.equal(engines.length, 1);
        assert.equal(engines[0].disposed, pass === passes ? 1 : 0);
        hidden = false;
        playback.sync();
      }
      assert.equal((await finished).status, "completed");
      assert.equal(scheduled.size, 0);
      assert.equal(
        states.some((state) => state.isPaused),
        false,
      );
      assert.equal(model.fallbackReason, "");
    });
  }

  test(`${processingMode} manual Pause finishes the active pass and Resume runs the remaining passes`, async () => {
    let finishPass;
    const { model, engines, tick, scheduled } = fixture({
      run() {
        return new Promise((resolve) => {
          finishPass = () => resolve({ frame: canvas(), delta: canvas() });
        });
      },
    });
    model.setWeightPack({
      id: "multi-pass-fixture",
      executionReady: true,
      profiles: ["vae_roundtrip", "full_denoise"],
    });
    let hidden = false;
    const playback = createPlaybackController({
      getModel: () => model,
      getEnabled: () => true,
      getView: () => "lab",
      isHidden: () => hidden,
    });
    playback.sync();
    const finished = model.start({ processingMode, passes: 4 });
    await tick();
    model.pause();
    finishPass();
    await model.waitForIdle();
    hidden = true;
    playback.sync();
    hidden = false;
    playback.sync();
    await tick();
    assert.equal(model.isPaused, true);
    assert.equal(model.completedPasses, 1);
    assert.equal(scheduled.size, 0);
    assert.equal(engines[0].disposed, 0);
    model.resume();
    for (let pass = 2; pass <= 4; pass++) {
      await tick();
      finishPass();
      await flush();
      assert.equal(model.completedPasses, pass);
    }
    assert.equal((await finished).status, "completed");
    assert.equal(engines.length, 1);
    assert.equal(engines[0].disposed, 1);
    assert.equal(model.fallbackReason, "");
  });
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
test("Full Denoise falls back cleanly without allocating a neural engine when pack lacks full_denoise, and runs when present", async () => {
  const { model, engines, tick } = fixture();
  const missing = model.start({
    processingMode: "full-denoise",
    passes: 1,
  });
  await tick();
  const missingState = await missing;
  assert.match(missingState.fallbackReason, /full_denoise/);
  assert.equal(engines.length, 1);
  assert.equal(engines[0].neural, false);
  assert.equal(
    model.getDiagnostics().failedNeuralAttempt.code,
    "FULL_DENOISE_PACK_REQUIRED",
  );

  const ready = fixture();
  ready.model.setWeightPack({
    id: "dreamshaper-8-lcm-int8-b2",
    executionReady: true,
    profiles: ["vae_roundtrip", "full_denoise"],
  });
  const ok = ready.model.start({
    processingMode: "full-denoise",
    passes: 1,
  });
  await ready.tick();
  await ok;
  assert.equal(ready.engines.length, 1);
  assert.equal(ready.engines[0].neural, true);
  assert.equal(ready.model.processingLabel, "FULL DENOISE");
  assert.equal(ready.model.backend, "WEBGPU / FULL DENOISE");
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
          throw Object.assign(new Error("Failed to wait for the operation:3"), {
            verboseLogging: false,
            ortLogs: [],
            ...deviceDiag,
          });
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
