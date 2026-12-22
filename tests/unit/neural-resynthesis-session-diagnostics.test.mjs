import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  createVaePipeline,
  validateVaeArtifacts,
} from "../../assets/js/models/neural-resynthesis/vae-pipeline.js";
import { strictWebGpuSessionOptions } from "../../assets/js/models/neural-resynthesis/session-pipeline.js";

const catalog = JSON.parse(
  await readFile(
    new URL(
      "../../assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json",
      import.meta.url,
    ),
    "utf8",
  ),
);
const simianSources = Object.fromEntries(
  catalog.artifacts.map((artifact) => [artifact.role, artifact.source.sha256]),
);
const fixedDimensions = {
  batch_size: 1,
  num_channels: 3,
  height: 512,
  width: 512,
  num_channels_latent: 4,
  height_latent: 64,
  width_latent: 64,
};

const input = () => new Float32Array(3 * 512 * 512);
const context = { requestId: 17, passId: 3 };
function graph(role, marker) {
  const encoder = role === "vae_encoder";
  return {
    id: role,
    kind: "graph",
    role,
    path: `${role}.onnx`,
    source: { sha256: String(marker).repeat(64) },
    contract: {
      imageRange: "minus-one-to-one",
      inputs: [
        {
          name: "input",
          dtype: "float32",
          dims: encoder ? [1, 3, 512, 512] : [1, 4, 64, 64],
        },
      ],
      outputs: [
        {
          name: "output",
          dtype: "float32",
          dims: encoder ? [1, 4, 64, 64] : [1, 3, 512, 512],
        },
      ],
    },
    scaling: encoder
      ? { factor: 0.18215, output: "raw", representation: "posterior-mean" }
      : { factor: 0.18215, input: "raw" },
  };
}
function fixture({ createHook, runHook } = {}) {
  const graphs = [graph("vae_encoder", 1), graph("vae_decoder", 2)],
    events = [],
    options = [],
    released = [],
    device = { destroy() {} },
    record = {
      id: "test-pair",
      verified: true,
      executionReady: true,
      manifest: {
        version: 2,
        artifacts: graphs,
        profiles: {
          vae_roundtrip: {
            artifacts: {
              vae_encoder: "vae_encoder",
              vae_decoder: "vae_decoder",
            },
          },
        },
      },
    },
    runtime = {
      Tensor: class {
        constructor(type, data, dims) {
          Object.assign(this, { type, data, dims });
        }
        dispose() {}
      },
      InferenceSession: {
        async create(bytes, sessionOptions) {
          const selected = graphs[bytes[0] - 1];
          options.push({ role: selected.role, options: sessionOptions });
          await createHook?.(selected, sessionOptions);
          return {
            inputNames: ["input"],
            outputNames: ["output"],
            inputMetadata: [
              {
                name: "input",
                type: "float32",
                shape: selected.contract.inputs[0].dims,
              },
            ],
            outputMetadata: [
              {
                name: "output",
                type: "float32",
                shape: selected.contract.outputs[0].dims,
              },
            ],
            async run() {
              await runHook?.(selected);
              const dims = selected.contract.outputs[0].dims;
              return {
                output: {
                  type: "float32",
                  dims,
                  data: new Float32Array(dims.reduce((a, b) => a * b, 1)),
                  dispose() {},
                },
              };
            },
            async release() {
              released.push(selected.role);
            },
          };
        },
      },
    },
    pipeline = createVaePipeline({
      loader: {
        async inspect() {
          return record;
        },
        async readArtifact(_packId, path) {
          return new Blob([new Uint8Array([path === graphs[0].path ? 1 : 2])]);
        },
      },
      getRuntime: async () => ({ runtime, device }),
      onProgress: (event) => events.push(event),
    });
  return { pipeline, graphs, options, events, released, device };
}

test("only the role-matched, checksum-pinned Simian VAEs get fixed symbolic dimensions", () => {
  const device = {};
  for (const role of ["vae_encoder", "vae_decoder"]) {
    const artifact = { role, source: { sha256: simianSources[role] } };
    const options = strictWebGpuSessionOptions([], device, artifact);
    assert.deepEqual(options.freeDimensionOverrides, fixedDimensions);
    assert.deepEqual(options.executionProviders, [{ name: "webgpu", device }]);
    assert.equal(options.extra.session.disable_cpu_ep_fallback, "1");
    options.freeDimensionOverrides.height = 1;
    assert.deepEqual(
      strictWebGpuSessionOptions([], device, artifact).freeDimensionOverrides,
      fixedDimensions,
    );
  }
  for (const artifact of [
    undefined,
    {},
    { role: "vae_encoder", source: { sha256: "f".repeat(64) } },
    { role: "vae_encoder", source: { sha256: simianSources.vae_decoder } },
    { role: "vae_decoder", source: { sha256: simianSources.vae_encoder } },
    { role: "unet", source: { sha256: simianSources.vae_encoder } },
    { role: "toString", source: { sha256: simianSources.vae_encoder } },
  ]) {
    const options = strictWebGpuSessionOptions([], device, artifact);
    assert.equal(Object.hasOwn(options, "freeDimensionOverrides"), false);
    assert.equal(options.extra.session.disable_cpu_ep_fallback, "1");
  }
});

test("both sequential VAE sessions receive and export the pinned dimension map", async () => {
  const f = fixture();
  for (const graph of f.graphs) graph.source.sha256 = simianSources[graph.role];
  await f.pipeline.initialize({ packId: "test-pair", verboseLogging: true });
  await f.pipeline.roundTrip(input(), context);
  assert.deepEqual(
    f.options.map(({ role }) => role),
    ["vae_encoder", "vae_decoder"],
  );
  for (const { role, options } of f.options) {
    assert.deepEqual(options.freeDimensionOverrides, fixedDimensions);
    assert.equal(options.extra.session.disable_cpu_ep_fallback, "1");
    assert.equal(options.executionProviders[0].device, f.device);
    assert.equal(options.logId, `neural-resynthesis:${role}`);
    const event = f.events.find(
      (e) => e.phase === "session-create" && e.role === role,
    );
    assert.deepEqual(event.freeDimensionOverrides, fixedDimensions);
    assert.equal(event.requestId, context.requestId);
    assert.equal(event.passId, context.passId);
  }
  assert.deepEqual(f.released, ["vae_encoder", "vae_decoder"]);
  await f.pipeline.dispose();
});

test("profile references establish local artifact roles without mutating the manifest", () => {
  const encoder = graph("vae_encoder", 1),
    decoder = graph("vae_decoder", 2);
  delete encoder.role;
  delete decoder.role;
  const manifest = {
    version: 2,
    artifacts: [encoder, decoder],
    profiles: {
      vae_roundtrip: {
        artifacts: { vae_encoder: encoder.id, vae_decoder: decoder.id },
      },
    },
  };
  const validated = validateVaeArtifacts(manifest);
  assert.equal(validated.encoder.role, "vae_encoder");
  assert.equal(validated.decoder.role, "vae_decoder");
  assert.equal(Object.hasOwn(encoder, "role"), false);
  assert.equal(Object.hasOwn(decoder, "role"), false);
});

for (const role of ["vae_encoder", "vae_decoder"])
  test(`session-create failure identifies ${role}, request/pass and source provenance`, async () => {
    const original = Object.assign(new Error("strict provider rejected"), {
        name: "OrtError",
        code: 1,
      }),
      f = fixture({
        createHook(graph) {
          if (graph.role !== role) return;
          // Adaptation itself is tested separately against its pinned bytes.
          // This fixture supplies the transform identity at ORT creation time.
          if (role === "vae_encoder")
            graph.contract.transform = {
              kind: "simian-posterior-mean-v1",
            };
          throw original;
        },
      });
    await f.pipeline.initialize({ packId: "test-pair" });
    await assert.rejects(f.pipeline.roundTrip(input(), context), (error) => {
      assert.equal(error, original);
      assert.equal(error.message, "strict provider rejected");
      assert.equal(error.name, "OrtError");
      assert.equal(error.code, 1);
      assert.equal(error.failedRole, role);
      assert.equal(error.failedStage, "session-create");
      assert.equal(error.requestId, 17);
      assert.equal(error.passId, 3);
      assert.equal(
        error.sourceSha256,
        role === "vae_encoder" ? "1".repeat(64) : "2".repeat(64),
      );
      assert.equal(
        error.transformIdentity,
        role === "vae_encoder" ? "simian-posterior-mean-v1" : null,
      );
      return true;
    });
    assert.equal(f.events.at(-1).phase, "session-create-failed");
    assert.equal(f.events.at(-1).role, role);
    assert.equal(f.events.at(-1).failedRole, role);
    assert.equal(f.events.at(-1).requestId, 17);
    assert.equal(f.events.at(-1).sourceSha256, original.sourceSha256);
    assert.equal(f.options.length, role === "vae_encoder" ? 1 : 2);
    if (role === "vae_decoder") assert.deepEqual(f.released, ["vae_encoder"]);
    await f.pipeline.dispose();
  });

for (const verboseLogging of [false, true, "verbose"])
  test(`session logging options are opt-in only (${String(verboseLogging)})`, async () => {
    const f = fixture();
    await f.pipeline.initialize({ packId: "test-pair", verboseLogging });
    await f.pipeline.roundTrip(input(), context);
    assert.equal(f.options.length, 2);
    for (const { role, options } of f.options) {
      assert.equal(options.extra.session.disable_cpu_ep_fallback, "1");
      assert.equal(options.executionProviders[0].device, f.device);
      if (verboseLogging === true) {
        assert.equal(options.logSeverityLevel, 0);
        assert.equal(options.logVerbosityLevel, 1);
        assert.equal(options.logId, `neural-resynthesis:${role}`);
      } else {
        assert.equal(Object.hasOwn(options, "logSeverityLevel"), false);
        assert.equal(Object.hasOwn(options, "logVerbosityLevel"), false);
        assert.equal(Object.hasOwn(options, "logId"), false);
      }
    }
    await f.pipeline.dispose();
  });

test("non-Error session rejection keeps its message/name/code and has null optional IDs", async () => {
  const f = fixture({
    createHook() {
      throw { name: "OrtFailure", message: "creation failed", code: 7 };
    },
  });
  await f.pipeline.initialize({ packId: "test-pair" });
  await assert.rejects(f.pipeline.roundTrip(input()), (error) => {
    assert.equal(error instanceof Error, true);
    assert.equal(error.name, "OrtFailure");
    assert.equal(error.message, "creation failed");
    assert.equal(error.code, 7);
    assert.equal(error.failedStage, "session-create");
    assert.equal(error.requestId, null);
    assert.equal(error.passId, null);
    return true;
  });
  await f.pipeline.dispose();
});

test("cancellation during rejected creation fences session-failure reporting", async () => {
  let rejectCreation;
  const f = fixture({
    createHook: () =>
      new Promise((_resolve, reject) => {
        rejectCreation = reject;
      }),
  });
  await f.pipeline.initialize({ packId: "test-pair" });
  const pending = f.pipeline.roundTrip(input(), context),
    rejected = assert.rejects(pending, (error) => {
      assert.equal(error.name, "AbortError");
      assert.equal(error.failedStage, undefined);
      return true;
    });
  for (let tick = 0; tick < 20 && !rejectCreation; tick++)
    await Promise.resolve();
  assert.equal(typeof rejectCreation, "function");
  f.pipeline.cancel();
  rejectCreation(Error("late provider rejection"));
  await rejected;
  assert.equal(
    f.events.some((event) => event.phase === "session-create-failed"),
    false,
  );
  await f.pipeline.dispose();
});

for (const cancelled of [
  new DOMException("cancelled", "AbortError"),
  Object.assign(new Error("stale"), { code: "STALE_REPLY" }),
])
  test(`cancel/stale session errors stay unannotated (${cancelled.code || cancelled.name})`, async () => {
    const f = fixture({
      createHook() {
        throw cancelled;
      },
    });
    await f.pipeline.initialize({ packId: "test-pair" });
    await assert.rejects(f.pipeline.roundTrip(input(), context), (error) => {
      assert.equal(error, cancelled);
      assert.equal(error.failedStage, undefined);
      return true;
    });
    assert.equal(
      f.events.some((event) => event.phase === "session-create-failed"),
      false,
    );
    await f.pipeline.dispose();
  });

test("inference errors are not mislabeled session-create errors", async () => {
  const f = fixture({
    runHook() {
      throw Error("execution failed");
    },
  });
  await f.pipeline.initialize({ packId: "test-pair" });
  await assert.rejects(f.pipeline.roundTrip(input(), context), (error) => {
    assert.equal(error.message, "execution failed");
    assert.equal(error.failedRole, undefined);
    assert.equal(error.failedStage, undefined);
    return true;
  });
  assert.deepEqual(f.released, ["vae_encoder"]);
  assert.equal(
    f.events.some((event) => event.phase === "session-create-failed"),
    false,
  );
  await f.pipeline.dispose();
});
