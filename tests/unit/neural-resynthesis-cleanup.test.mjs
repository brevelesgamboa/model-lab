import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createVaePipeline } from "../../assets/js/models/neural-resynthesis/vae-pipeline.js";

const deferred = () => {
  let resolve;
  const promise = new Promise((done) => {
    resolve = done;
  });
  return { promise, resolve };
};
async function fixture({ cleanupFailures = new Map(), holdRole = null } = {}) {
  const manifest = JSON.parse(
    await readFile(
      new URL(
        "../../assets/js/models/neural-resynthesis/packs/dreamshaper-8-lcm-b2.json",
        import.meta.url,
      ),
      "utf8",
    ),
  );
  for (const [index, graph] of manifest.artifacts.entries()) {
    graph.source.sha256 = String(index + 1).repeat(64);
    delete graph.contract.transform;
  }
  const graphByteCache = new Map(),
    events = [];
  const running = deferred(),
    runGate = deferred(),
    releasing = deferred(),
    releaseGate = deferred();
  let currentRole;
  const tensor = (role, label, dims, data) => ({
    type: "float32",
    dims,
    data,
    async getData() {
      return data;
    },
    dispose() {
      const key = `${role}:${label}`;
      events.push(`dispose:${key}`);
      if (cleanupFailures.has(key)) throw cleanupFailures.get(key);
    },
  });
  const runtime = {
    Tensor: class {
      constructor(_type, data, dims) {
        const label =
          dims.join(",") === "1,77,768"
            ? "conditioning"
            : dims.length === 1
              ? "timestep"
              : "sample";
        return tensor(currentRole, label, dims, data);
      }
    },
    InferenceSession: {
      async create(bytes) {
        const graph = manifest.artifacts[bytes[0] - 1];
        const role = (currentRole = graph.role);
        const specs = (entries) =>
          entries.map((entry) => ({
            name: entry.name,
            type: entry.dtype,
            shape: entry.dims,
          }));
        return {
          inputNames: graph.contract.inputs.map((i) => i.name),
          outputNames: graph.contract.outputs.map((o) => o.name),
          inputMetadata: specs(graph.contract.inputs),
          outputMetadata: specs(graph.contract.outputs),
          async run() {
            events.push(`run:${role}`);
            if (role === holdRole) {
              running.resolve();
              await runGate.promise;
            }
            const spec = graph.contract.outputs[0];
            return {
              [spec.name]: tensor(
                role,
                "output",
                spec.dims,
                new Float32Array(spec.dims.reduce((n, dim) => n * dim, 1)).fill(
                  0.1,
                ),
              ),
            };
          },
          async release() {
            events.push(`release-start:${role}`);
            if (role === holdRole) {
              releasing.resolve();
              await releaseGate.promise;
            }
            events.push(`release-end:${role}`);
          },
        };
      },
    },
  };
  const pipeline = createVaePipeline({
    graphByteCache,
    loader: {
      async inspect() {
        return {
          id: manifest.id,
          verified: true,
          executionReady: true,
          manifest,
        };
      },
      async readArtifact(_id, path) {
        return new Blob([
          new Uint8Array([
            manifest.artifacts.findIndex((g) => g.path === path) + 1,
          ]),
        ]);
      },
    },
    getRuntime: async () => ({ runtime, deviceOwner: "onnxruntime-web" }),
  });
  await pipeline.initialize({ packId: manifest.id, profile: "full_denoise" });
  const run = () =>
    pipeline.fullDenoise(new Float32Array(3 * 512 * 512), {
      conditioning: { data: new Float32Array(77 * 768) },
      strength: 1,
      steps: 4,
    });
  return {
    pipeline,
    graphByteCache,
    events,
    run,
    running,
    runGate,
    releasing,
    releaseGate,
  };
}

test("UNet cleanup aggregates every failed tensor disposal and awaits session release", async () => {
  const cleanupFailures = new Map(
    ["sample", "timestep", "output", "conditioning"].map((label) => [
      `unet:${label}`,
      new Error(`failed ${label}`),
    ]),
  );
  const f = await fixture({ cleanupFailures, holdRole: "unet" });
  const run = f.run();
  let settled = false;
  void run.then(
    () => {
      settled = true;
    },
    () => {
      settled = true;
    },
  );
  await f.running.promise;
  f.runGate.resolve();
  await f.releasing.promise;
  assert.equal(settled, false);
  for (const key of cleanupFailures.keys())
    assert.ok(f.events.includes(`dispose:${key}`));
  assert.equal(f.events.filter((event) => event === "run:unet").length, 1);
  f.releaseGate.resolve();
  await assert.rejects(run, (error) => {
    assert.equal(error.code, "NEURAL_CLEANUP_FAILED");
    assert.deepEqual(new Set(error.errors), new Set(cleanupFailures.values()));
    assert.ok(f.events.includes("release-end:unet"));
    return true;
  });
  assert.equal(
    f.graphByteCache.size,
    0,
    "fatal cleanup failure drops encoder bytes",
  );
  await f.pipeline.dispose();
});

test("fatal device loss clears a populated encoder cache while the pipeline is idle/paused", async () => {
  const f = await fixture();
  await f.run();
  assert.equal(f.graphByteCache.size, 1);
  const failure = Object.assign(new Error("device lost while paused"), {
    code: "DEVICE_LOST",
  });
  await f.pipeline.fail(failure);
  assert.equal(f.graphByteCache.size, 0);
  await assert.rejects(f.run(), (error) => error === failure);
  await f.pipeline.dispose();
});

for (const cancelled of [false, true]) {
  test(`fatal cache cleanup awaits active release${cancelled ? " and preserves explicit cancellation" : ""}`, async () => {
    const f = await fixture({ holdRole: "vae_encoder" });
    const run = f.run();
    await f.running.promise;
    assert.equal(f.graphByteCache.size, 1);
    if (cancelled) f.pipeline.cancel();
    const failure = Object.assign(new Error("device lost during run"), {
      code: "DEVICE_LOST",
    });
    const failed = f.pipeline.fail(failure);
    const rejected = assert.rejects(run, (error) =>
      cancelled ? error.name === "AbortError" : error === failure,
    );
    f.runGate.resolve();
    await f.releasing.promise;
    assert.equal(
      f.graphByteCache.size,
      1,
      "cache is retained until session release settles",
    );
    const disposed = f.pipeline.dispose();
    f.releaseGate.resolve();
    await Promise.all([failed, rejected, disposed]);
    assert.equal(f.graphByteCache.size, 0);
    assert.equal(
      f.events.filter((event) => event === "release-end:vae_encoder").length,
      1,
    );
  });
}
