import assert from "node:assert/strict";
import test from "node:test";
import {
  createWorkerConsoleCapture,
  isVerboseResynthesisLogging,
  serializeNeuralError,
} from "../../assets/js/models/neural-resynthesis/worker-diagnostics.js";
import { createIsolatedWebGpuRuntime } from "../../assets/js/models/neural-resynthesis/webgpu-runtime.js";

function mockConsole() {
  const calls = [],
    consoleRef = {};
  for (const level of ["log", "info", "warn", "error", "debug"])
    consoleRef[level] = function (...args) {
      calls.push({ level, receiver: this, args });
      return level;
    };
  return { consoleRef, calls };
}

test("worker verbose logging requires the exact explicit URL opt-in", () => {
  for (const query of [
    "",
    "?resynthesisLog=",
    "?resynthesisLog=false",
    "?resynthesisLog=Verbose",
    "?other=verbose",
  ])
    assert.equal(isVerboseResynthesisLogging(query), false);
  assert.equal(isVerboseResynthesisLogging("?resynthesisLog=verbose"), true);
  assert.equal(
    isVerboseResynthesisLogging(
      "?model=neural-resynthesis&resynthesisLog=verbose",
    ),
    true,
  );
});

test("worker capture defaults off and preserves every console argument, receiver and return value", () => {
  const { consoleRef, calls } = mockConsole(),
    originals = { ...consoleRef },
    capture = createWorkerConsoleCapture({ consoleRef }),
    object = { marker: 42 };
  for (const level of Object.keys(originals)) {
    assert.equal(consoleRef[level]("%s", object, 123), level);
    assert.equal(calls.at(-1).receiver, consoleRef);
    assert.deepEqual(calls.at(-1).args, ["%s", object, 123]);
    assert.equal(calls.at(-1).args[1], object);
  }
  assert.deepEqual(capture.snapshot(), []);
  capture.setEnabled("true");
  consoleRef.log("still disabled");
  assert.deepEqual(capture.snapshot(), []);
  capture.setEnabled(true);
  consoleRef.warn("captured", object);
  assert.deepEqual(capture.snapshot(), [
    { level: "warn", ortSeverity: null, message: "captured {marker: 42}" },
  ]);
  capture.setEnabled(false);
  assert.deepEqual(capture.snapshot(), []);
  capture.restore();
  for (const level of Object.keys(originals))
    assert.equal(consoleRef[level], originals[level]);
});

test("worker console ring retains only the last 400 independent bounded lines", () => {
  const { consoleRef, calls } = mockConsole(),
    capture = createWorkerConsoleCapture({ consoleRef, enabled: true });
  for (let i = 0; i < 450; i++) consoleRef.debug(`line ${i}`);
  const snapshot = capture.snapshot();
  assert.equal(snapshot.length, 400);
  assert.deepEqual(snapshot[0], {
    level: "debug",
    ortSeverity: null,
    message: "line 50",
  });
  assert.deepEqual(snapshot.at(-1), {
    level: "debug",
    ortSeverity: null,
    message: "line 449",
  });
  snapshot[0].message = "mutated";
  snapshot.pop();
  assert.equal(capture.snapshot()[0].message, "line 50");
  assert.equal(capture.snapshot().length, 400);
  consoleRef.log("x".repeat(20000));
  assert.equal(capture.snapshot().at(-1).message.length, 8192);
  assert.equal(calls.length, 451);
  assert.equal(calls.at(-1).args[0].length, 20000);
  capture.restore();
});

test("worker capture safely previews cycles, tensors and getters without mutating console objects", () => {
  const { consoleRef, calls } = mockConsole(),
    capture = createWorkerConsoleCapture({ consoleRef, enabled: true }),
    object = { value: 2 },
    tensor = new Float32Array([1, 2, 3]);
  let getterReads = 0;
  Object.defineProperty(object, "secret", {
    enumerable: true,
    get() {
      getterReads++;
      return "secret";
    },
  });
  object.self = object;
  consoleRef.info(object, tensor, 100n, new Error("ORT message"));
  const line = capture.snapshot()[0].message;
  assert.match(line, /\[Circular\]/);
  assert.match(line, /\[Getter\]/);
  assert.match(line, /Float32Array\(3\)/);
  assert.match(line, /Error: ORT message/);
  assert.equal(getterReads, 0);
  assert.equal(calls[0].args[0], object);
  assert.equal(calls[0].args[1], tensor);
  assert.equal(object.self, object);
  assert.deepEqual([...tensor], [1, 2, 3]);
  capture.restore();
});

test("worker capture never hides normal console exceptions or clobbers later wrappers", () => {
  const failure = new Error("original console failed"),
    consoleRef = {
      log() {
        throw failure;
      },
    },
    capture = createWorkerConsoleCapture({ consoleRef, enabled: true });
  assert.throws(
    () => consoleRef.log("ORT line"),
    (error) => error === failure,
  );
  assert.equal(capture.snapshot()[0].message, "ORT line");
  const replacement = () => {};
  consoleRef.log = replacement;
  capture.restore();
  assert.equal(consoleRef.log, replacement);
});

test("worker serialization preserves session-create identity and correlation through structured clone", () => {
  const sha = "a".repeat(64),
    error = Object.assign(new Error("CPU EP forbidden"), {
      code: "SESSION_CREATE_FAILED",
      failedRole: "vae_encoder",
      failedStage: "session-create",
      sourceSha256: sha,
      transformIdentity: "simian-posterior-mean-v1",
      requestId: 14,
      passId: 2,
    }),
    serialized = structuredClone(
      serializeNeuralError(error, {
        requestId: 999,
        passId: 999,
        verboseLogging: true,
        ortLogs: [
          { level: "warn", message: "Missing kernel for node /Gather" },
        ],
      }),
    );
  assert.deepEqual(serialized, {
    name: "Error",
    code: "SESSION_CREATE_FAILED",
    message: "CPU EP forbidden",
    failedRole: "vae_encoder",
    failedStage: "session-create",
    sourceSha256: sha,
    transformIdentity: "simian-posterior-mean-v1",
    requestId: 14,
    passId: 2,
    uncapturedErrors: [],
    deviceLost: null,
    deviceOwner: null,
    verboseLogging: true,
    ortLogs: [
      {
        level: "warn",
        ortSeverity: null,
        message: "Missing kernel for node /Gather",
      },
    ],
    placementLogs: [],
  });
});

test("worker serialization preserves unadapted decoder null identity and uses RPC correlation when absent", () => {
  const serialized = serializeNeuralError(
    Object.assign(new Error("decoder failed"), {
      failedRole: "vae_decoder",
      failedStage: "session-create",
      sourceSha256: "b".repeat(64),
      transformIdentity: null,
    }),
    { requestId: 20, passId: 3, transformIdentity: "must not replace null" },
  );
  assert.equal(serialized.transformIdentity, null);
  assert.equal(serialized.requestId, 20);
  assert.equal(serialized.passId, 3);
  assert.equal(serialized.failedRole, "vae_decoder");
  assert.equal(serialized.failedStage, "session-create");
  assert.equal(serialized.sourceSha256, "b".repeat(64));
});

test("worker serialization gates logs by literal true and bounds exported log snapshots", () => {
  const logs = Array.from({ length: 410 }, (_, index) => ({
    level: "info",
    message: `${index}:` + "x".repeat(9000),
  }));
  for (const verboseLogging of [undefined, false, "true", 1]) {
    const serialized = serializeNeuralError(new Error("failure"), {
      verboseLogging,
      ortLogs: logs,
    });
    assert.equal(serialized.verboseLogging, false);
    assert.deepEqual(serialized.ortLogs, []);
  }
  const serialized = serializeNeuralError(new Error("failure"), {
    verboseLogging: true,
    ortLogs: logs,
  });
  assert.equal(serialized.ortLogs.length, 400);
  assert.ok(serialized.ortLogs[0].message.startsWith("10:"));
  assert.equal(serialized.ortLogs[0].message.length, 8192);
  assert.equal(logs[10].message.length, 9003);
});

test("isolated WebGPU runtime exposes adapter features and only enables verbose env logging explicitly", async () => {
  const features = new Set(["shader-f16", "texture-compression-bc"]),
    device = { lost: new Promise(() => {}), destroy() {} },
    adapter = {
      features,
      info: {
        vendor: "AMD",
        architecture: "RDNA2",
        description: "Radeon 680M",
      },
      limits: {
        maxBufferSize: 256 * 1024 ** 2,
        maxStorageBufferBindingSize: 128 * 1024 ** 2,
      },
      async requestDevice() {
        return device;
      },
    };
  for (const verboseLogging of [undefined, false, "true", true]) {
    const runtime = { env: { wasm: {}, logLevel: "warning" } },
      environment = await createIsolatedWebGpuRuntime({
        navigatorRef: {
          gpu: {
            async requestAdapter() {
              return adapter;
            },
          },
        },
        importRuntime: async () => runtime,
        verboseLogging,
      });
    assert.equal(
      runtime.env.logLevel,
      verboseLogging === true ? "verbose" : "warning",
    );
    assert.deepEqual(environment.adapterInfo, {
      ...adapter.info,
      shaderF16: true,
      features: [...features],
      ...adapter.limits,
    });
    assert.equal(runtime.env.wasm.numThreads, 1);
    assert.equal(runtime.env.wasm.proxy, false);
  }
});

test("device error fields serialize independently of verboseLogging and bound uncapturedErrors to 20", () => {
  const uncapturedErrors = Array.from({ length: 25 }, (_, index) => ({
    atMs: index,
    type: "GPUValidationError",
    message: `err ${index}`,
  }));
  const deviceLost = { atMs: 42, reason: "unknown", message: "driver reset" };
  const serialized = serializeNeuralError(
    new Error("Failed to wait for the operation:3"),
    {
      verboseLogging: false,
      ortLogs: [{ level: "info", message: "evicted when non-verbose" }],
      placementLogs: [
        { level: "info", message: "All nodes placed on [WebGpuExecutionProvider]" },
      ],
      uncapturedErrors,
      deviceLost,
      deviceOwner: "onnxruntime-web",
    },
  );
  assert.equal(serialized.verboseLogging, false);
  assert.deepEqual(serialized.ortLogs, []);
  assert.deepEqual(serialized.placementLogs, []);
  assert.equal(serialized.uncapturedErrors.length, 20);
  assert.deepEqual(serialized.uncapturedErrors[0], {
    atMs: 5,
    type: "GPUValidationError",
    message: "err 5",
  });
  assert.deepEqual(serialized.uncapturedErrors.at(-1), {
    atMs: 24,
    type: "GPUValidationError",
    message: "err 24",
  });
  assert.deepEqual(serialized.deviceLost, deviceLost);
  assert.equal(serialized.deviceOwner, "onnxruntime-web");
});

test("isolated WebGPU runtime defaults to ORT-owned device and observes uncapturederror and device.lost once", async () => {
  const listeners = new Map();
  let resolveLost;
  const lost = new Promise((resolve) => {
    resolveLost = resolve;
  });
  const uncapturedSeen = [];
  const lostSeen = [];
  let requestDeviceCalls = 0;
  let listenerAdds = 0;
  const ortOnUncaptured = () => {};
  const device = {
    lost,
    onuncapturederror: ortOnUncaptured,
    addEventListener(type, fn) {
      listenerAdds++;
      listeners.set(type, fn);
    },
  };
  const adapter = {
    features: new Set(["shader-f16", "timestamp-query"]),
    info: { vendor: "AMD", architecture: "RDNA2", description: "Radeon 680M" },
    limits: {
      maxBufferSize: 2147483644,
      maxStorageBufferBindingSize: 2147483644,
    },
    async requestDevice() {
      requestDeviceCalls++;
      return device;
    },
  };
  const runtime = { env: { wasm: {}, webgpu: {} } };
  const env = await createIsolatedWebGpuRuntime({
    navigatorRef: {
      gpu: {
        async requestAdapter() {
          return adapter;
        },
      },
    },
    importRuntime: async () => runtime,
    onUncapturedError: (entry) => uncapturedSeen.push(entry),
    onDeviceLost: (info) => lostSeen.push(info),
  });
  assert.equal(requestDeviceCalls, 0);
  assert.equal(env.device, null);
  assert.equal(env.deviceOwner, "onnxruntime-web");
  assert.equal(runtime.env.webgpu.powerPreference, "high-performance");
  assert.equal(runtime.env.webgpu.forceFallbackAdapter, false);
  env.observeDevice(device);
  env.observeDevice(device);
  assert.equal(listenerAdds, 1);
  assert.equal(device.onuncapturederror, ortOnUncaptured);
  const emit = listeners.get("uncapturederror");
  assert.equal(typeof emit, "function");
  for (let i = 0; i < 22; i++)
    emit({ error: new TypeError(`validation ${i}`) });
  resolveLost({ reason: "unknown", message: "lost during transpose" });
  await lost;
  await Promise.resolve();
  const diag = env.getDeviceDiagnostics();
  assert.equal(diag.deviceOwner, "onnxruntime-web");
  assert.equal(diag.uncapturedErrors.length, 20);
  assert.equal(diag.uncapturedErrors[0].type, "TypeError");
  assert.equal(diag.uncapturedErrors[0].message, "validation 2");
  assert.equal(diag.uncapturedErrors.at(-1).message, "validation 21");
  assert.ok(diag.uncapturedErrors.at(-1).atMs >= 0);
  assert.equal(diag.deviceLost.reason, "unknown");
  assert.equal(diag.deviceLost.message, "lost during transpose");
  assert.ok(diag.deviceLost.atMs >= 0);
  assert.equal(uncapturedSeen.length, 22);
  assert.equal(lostSeen.length, 1);

  let resolveDestroyed;
  const destroyedDevice = {
    lost: new Promise((resolve) => {
      resolveDestroyed = resolve;
    }),
    addEventListener() {},
  };
  env.observeDevice(destroyedDevice);
  resolveDestroyed({ reason: "destroyed", message: "Device destroyed" });
  await destroyedDevice.lost;
  await Promise.resolve();
  assert.equal(lostSeen.length, 1);
});

test("placementLogs retains node placement lines even when ortLogs rolls past 400 lines", () => {
  const { consoleRef } = mockConsole(),
    capture = createWorkerConsoleCapture({ consoleRef, enabled: true });
  consoleRef.info("All nodes placed on [WebGpuExecutionProvider]");
  for (let i = 0; i < 420; i++) consoleRef.debug(`shader line ${i}`);
  consoleRef.info("MemcpyTransformer modified: 0");
  assert.equal(capture.snapshot().length, 400);
  assert.equal(
    capture.snapshot().some((line) => line.message.includes("All nodes placed")),
    false,
  );
  assert.deepEqual(capture.placementSnapshot(), [
    {
      level: "info",
      ortSeverity: null,
      message: "All nodes placed on [WebGpuExecutionProvider]",
    },
    {
      level: "info",
      ortSeverity: null,
      message: "MemcpyTransformer modified: 0",
    },
  ]);
  capture.setEnabled(false);
  assert.deepEqual(capture.placementSnapshot(), []);
  capture.restore();
});

test("worker console capture separates console level from parsed ORT severity", () => {
  const { consoleRef } = mockConsole(),
    capture = createWorkerConsoleCapture({ consoleRef, enabled: true });
  for (const severity of ["I", "V", "W", "E", "F"]) {
    consoleRef.error(
      `\u001b[0;93m2026-12-22 12:00:00 [${severity}:onnxruntime:, run] msg ${severity}\u001b[0m`,
    );
  }
  consoleRef.warn("[W:onnxruntime:Default, session] warn msg");
  consoleRef.error("plain console error");
  const snapshot = capture.snapshot();
  assert.deepEqual(
    snapshot.slice(0, 5).map(({ level, ortSeverity }) => ({
      level,
      ortSeverity,
    })),
    ["I", "V", "W", "E", "F"].map((ortSeverity) => ({
      level: "error",
      ortSeverity,
    })),
  );
  assert.equal(snapshot[5].level, "warn");
  assert.equal(snapshot[5].ortSeverity, "W");
  assert.equal(snapshot[6].level, "error");
  assert.equal(snapshot[6].ortSeverity, null);
  const serialized = serializeNeuralError(new Error("boom"), {
    verboseLogging: true,
    ortLogs: [
      {
        level: "error",
        message: "2026-12-22 [W:onnxruntime:, run] warning via stderr",
      },
    ],
  });
  assert.equal(serialized.ortLogs[0].level, "error");
  assert.equal(serialized.ortLogs[0].ortSeverity, "W");
  capture.restore();
});
