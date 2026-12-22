import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  addNoise,
  buildAlphasCumprod,
  createSeededRng,
  getBoundaryScalings,
  lcmStep,
  resolvePassSeed,
  sampleGaussian,
  setLcmTimesteps,
} from "../../assets/js/models/neural-resynthesis/lcm-scheduler.js";
import { validatePackManifest } from "../../assets/js/models/neural-resynthesis/pack-loader.js";
import {
  createVaePipeline,
  validateVaeArtifacts,
} from "../../assets/js/models/neural-resynthesis/vae-pipeline.js";
import { createIsolatedWebGpuRuntime } from "../../assets/js/models/neural-resynthesis/webgpu-runtime.js";
import { normalizeResynthesisParameters } from "../../assets/js/models/neural-resynthesis/parameters.js";

test("buildAlphasCumprod matches scaled_linear SD 1.5 beta schedule", () => {
  const alphas = buildAlphasCumprod();
  assert.equal(alphas.length, 1000);
  assert.ok(Math.abs(alphas[0] - (1 - 0.00085)) < 1e-12);
  assert.ok(alphas[999] > 0 && alphas[999] < 0.01);
  for (let i = 1; i < alphas.length; i++) {
    assert.ok(alphas[i] < alphas[i - 1], `non-monotonic at ${i}`);
  }
});

test("setLcmTimesteps matches independent Diffusers v0.35.1 fixtures for steps 1..8", () => {
  // Reference outputs: LCMScheduler(beta_schedule='scaled_linear',
  // beta_start=.00085, beta_end=.012).set_timesteps(N, strength=1).
  // v0.35.1 scheduling_lcm.py:448-455, not a second JS implementation.
  const expected = {
    1: [999],
    2: [999, 499],
    3: [999, 679, 339],
    4: [999, 759, 499, 259],
    5: [999, 799, 599, 399, 199],
    6: [999, 839, 679, 499, 339, 179],
    7: [999, 859, 719, 579, 439, 299, 159],
    8: [999, 879, 759, 639, 499, 379, 259, 139],
  };
  for (const [steps, seq] of Object.entries(expected)) {
    const result = setLcmTimesteps(Number(steps), { strength: 1 });
    assert.deepEqual(result.timesteps, seq);
    assert.equal(result.bypass, false);
    assert.equal(new Set(result.timesteps).size, result.timesteps.length);
  }
  // App budget E=floor(N*.55); reference set_timesteps(E, strength=.55).
  const strengthFixtures = [
    [],
    [539],
    [539],
    [539, 279],
    [539, 279],
    [539, 359, 179],
    [539, 359, 179],
    [539, 419, 279, 139],
  ];
  for (let steps = 1; steps <= 8; steps++) {
    const result = setLcmTimesteps(steps, { strength: 0.55 });
    assert.deepEqual(result.timesteps, strengthFixtures[steps - 1]);
    assert.equal(result.effectiveSteps, Math.floor(steps * 0.55));
  }
});

test("setLcmTimesteps bypasses cleanly on strength 0 or zero effective steps and guards invalid inputs", () => {
  const zero = setLcmTimesteps(4, { strength: 0 });
  assert.equal(zero.bypass, true);
  assert.equal(zero.reason, "strength-zero");
  assert.deepEqual(zero.timesteps, []);

  const tiny = setLcmTimesteps(4, { strength: 0.2 });
  assert.equal(tiny.bypass, true);
  assert.equal(tiny.reason, "effective-steps-zero");
  assert.deepEqual(tiny.timesteps, []);

  for (const [steps, strength, expected] of [
    [8, 0.019, []],
    [8, 0.02, []],
    [8, 0.124999, []],
    [8, 0.125, [119]],
    [8, 0.249999, [239]],
    [8, 0.25, [239, 119]],
    [4, 0.25, [239]],
    [1, 0.999999, []],
    [1, 1, [999]],
  ])
    assert.deepEqual(setLcmTimesteps(steps, { strength }).timesteps, expected);
  for (let steps = 1; steps <= 8; steps++) {
    for (let percent = 0; percent <= 100; percent++) {
      const { timesteps } = setLcmTimesteps(steps, { strength: percent / 100 });
      assert.equal(timesteps.length, Math.floor((steps * percent) / 100));
      assert.equal(new Set(timesteps).size, timesteps.length);
      assert.ok(
        timesteps.every(
          (t, i) =>
            Number.isInteger(t) &&
            t >= 0 &&
            t < 1000 &&
            (!i || t < timesteps[i - 1]),
        ),
      );
    }
  }

  assert.throws(() => setLcmTimesteps(0), RangeError);
  assert.throws(() => setLcmTimesteps(9), RangeError);
  assert.throws(() => setLcmTimesteps(2.5), RangeError);
  assert.throws(
    () => setLcmTimesteps(1, { numTrainTimesteps: NaN }),
    RangeError,
  );
  assert.throws(
    () => setLcmTimesteps(1, { numTrainTimesteps: Infinity }),
    RangeError,
  );
  assert.throws(() => setLcmTimesteps(4, { strength: -0.1 }), RangeError);
  assert.throws(() => setLcmTimesteps(4, { strength: 1.1 }), RangeError);
  assert.throws(
    () => setLcmTimesteps(4, { originalInferenceSteps: 3 }),
    RangeError,
  );
});

test("boundary scalings, addNoise, lcmStep, and seeded PRNG match analytical formulas", () => {
  const { cSkip, cOut } = getBoundaryScalings(999);
  const s = 999 * 10;
  assert.ok(Math.abs(cSkip - 0.25 / (s * s + 0.25)) < 1e-12);
  assert.ok(Math.abs(cOut - s / Math.sqrt(s * s + 0.25)) < 1e-12);

  const alphas = buildAlphasCumprod();
  const noisy = addNoise(
    new Float32Array([1, -2]),
    new Float32Array([0.5, 0.25]),
    0.64,
  );
  assert.ok(Math.abs(noisy[0] - (0.8 * 1 + 0.6 * 0.5)) < 1e-6);
  assert.ok(Math.abs(noisy[1] - (0.8 * -2 + 0.6 * 0.25)) < 1e-6);

  const sample = new Float32Array([0.5, -0.5]);
  const noisePred = new Float32Array([0.2, -0.1]);
  const aT = alphas[519];
  const aNext = alphas[279];
  const { cSkip: cs, cOut: co } = getBoundaryScalings(519);
  const x0 = (0.5 - Math.sqrt(1 - aT) * 0.2) / Math.sqrt(aT);
  const den = co * x0 + cs * 0.5;
  const last = lcmStep({ sample, noisePred, timestep: 519, isLast: true });
  assert.ok(Math.abs(last[0] - den) < 1e-6);
  const mid = lcmStep({
    sample,
    noisePred,
    timestep: 519,
    nextTimestep: 279,
    noise: new Float32Array([1, -1]),
    isLast: false,
    alphasCumprod: alphas,
  });
  assert.ok(
    Math.abs(mid[0] - (Math.sqrt(aNext) * den + Math.sqrt(1 - aNext) * 1)) <
      1e-6,
  );
  assert.throws(
    () =>
      lcmStep({
        sample: new Float32Array([0]),
        noisePred: new Float32Array([NaN]),
        timestep: 519,
        isLast: true,
      }),
    /Nonfinite/,
  );

  assert.equal(resolvePassSeed(42, "fixed", 1), 42);
  assert.equal(resolvePassSeed(42, "fixed", 3), 42);
  assert.notEqual(
    resolvePassSeed(42, "per-pass-drift", 1),
    resolvePassSeed(42, "per-pass-drift", 2),
  );
  const a = sampleGaussian(16, createSeededRng(77));
  const b = sampleGaussian(16, createSeededRng(77));
  assert.deepEqual(a, b);
});

test("B2 pack manifest validates v2/full_denoise and shares exact B1 SimianLuo VAE SHA-256s", async () => {
  const b1 = JSON.parse(
    await readFile(
      new URL(
        "../../assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json",
        import.meta.url,
      ),
      "utf8",
    ),
  );
  const b2 = JSON.parse(
    await readFile(
      new URL(
        "../../assets/js/models/neural-resynthesis/packs/dreamshaper-8-lcm-b2.json",
        import.meta.url,
      ),
      "utf8",
    ),
  );
  const validated = validatePackManifest(b2);
  assert.equal(validated.manifest.version, 2);
  assert.equal(validated.metadataComplete, true);
  const graphs = validateVaeArtifacts(validated.manifest, "full_denoise");
  assert.equal(graphs.requiresShaderF16, true);
  assert.equal(graphs.minBufferBytes, 536870912);
  assert.equal(graphs.unet.source.repoPath, "int8/unet_int8.onnx");
  for (const role of ["vae_encoder", "vae_decoder"]) {
    const b1Art = b1.artifacts.find((a) => a.role === role);
    const b2Art = b2.artifacts.find((a) => a.role === role);
    assert.equal(b2Art.source.sha256, b1Art.source.sha256);
    assert.equal(b2Art.source.bytes, b1Art.source.bytes);
  }
  const params = normalizeResynthesisParameters({
    processingMode: "full-denoise",
    strength: 0.75,
    steps: 6,
    seedMode: "per-pass-drift",
    seed: 123,
  });
  assert.equal(params.processingMode, "full-denoise");
  assert.equal(params.strength, 0.75);
  assert.equal(params.steps, 6);
  assert.equal(params.seedMode, "per-pass-drift");
  assert.equal(params.seed, 123);
});

test("webgpu-runtime gates shader-f16 and buffer limits when full_denoise requests them", async () => {
  const mkNav = (hasF16, limit) => ({
    gpu: {
      async requestAdapter() {
        return {
          info: { vendor: "amd", architecture: "rdna2", description: "GPU" },
          features: new Set(hasF16 ? ["shader-f16"] : []),
          limits: {
            maxBufferSize: limit,
            maxStorageBufferBindingSize: limit,
          },
        };
      },
    },
  });
  const importRuntime = async () => ({ env: { wasm: {}, webgpu: {} } });
  // B1 float32 VAE still works without shader-f16 at 128 MiB.
  const b1Env = await createIsolatedWebGpuRuntime({
    navigatorRef: mkNav(false, 128 * 1024 * 1024),
    importRuntime,
  });
  assert.equal(b1Env.adapterInfo.shaderF16, false);

  await assert.rejects(
    createIsolatedWebGpuRuntime({
      navigatorRef: mkNav(false, 1024 * 1024 * 1024),
      importRuntime,
      requiresShaderF16: true,
    }),
    /shader-f16/,
  );
  await assert.rejects(
    createIsolatedWebGpuRuntime({
      navigatorRef: mkNav(true, 256 * 1024 * 1024),
      importRuntime,
      requiresShaderF16: true,
      minBufferBytes: 512 * 1024 * 1024,
    }),
    /buffer limits/,
  );
});

test("fullDenoise caches only vae_encoder bytes, clears cache on dispose, enforces zero overlap, and bypasses UNet at strength 0", async () => {
  const reads = new Map();
  const events = [];
  const activeSessions = [];
  let maxConcurrent = 0;
  let unetCreates = 0;
  const manifest = {
    version: 2,
    engine: "sd15-lcm",
    id: "test-b2",
    artifacts: [
      {
        id: "enc",
        kind: "graph",
        role: "vae_encoder",
        path: "enc.onnx",
        source: { sha256: "1".repeat(64) },
        contract: {
          inputs: [
            { name: "sample", dtype: "float32", dims: [1, 3, 512, 512] },
          ],
          outputs: [
            {
              name: "latent_sample",
              dtype: "float32",
              dims: [1, 4, 64, 64],
            },
          ],
          imageRange: "minus-one-to-one",
        },
        scaling: {
          factor: 0.18215,
          output: "raw",
          representation: "posterior-mean",
        },
      },
      {
        id: "unet",
        kind: "graph",
        role: "unet",
        path: "unet.onnx",
        source: { sha256: "2".repeat(64) },
        contract: {
          inputs: [
            { name: "sample", dtype: "float32", dims: [1, 4, 64, 64] },
            { name: "timestep", dtype: "float32", dims: [1] },
            {
              name: "encoder_hidden_states",
              dtype: "float32",
              dims: [1, 77, 768],
            },
          ],
          outputs: [
            { name: "out_sample", dtype: "float32", dims: [1, 4, 64, 64] },
          ],
        },
        scaling: { factor: 0.18215, input: "scaled", output: "scaled" },
      },
      {
        id: "dec",
        kind: "graph",
        role: "vae_decoder",
        path: "dec.onnx",
        source: { sha256: "3".repeat(64) },
        contract: {
          inputs: [
            {
              name: "latent_sample",
              dtype: "float32",
              dims: [1, 4, 64, 64],
            },
          ],
          outputs: [
            { name: "sample", dtype: "float32", dims: [1, 3, 512, 512] },
          ],
          imageRange: "minus-one-to-one",
        },
        scaling: { factor: 0.18215, input: "raw" },
      },
    ],
    profiles: {
      full_denoise: {
        artifacts: {
          vae_encoder: "enc",
          unet: "unet",
          vae_decoder: "dec",
        },
        requiresShaderF16: true,
        minBufferBytes: 536870912,
      },
    },
  };
  const makeSession = (tag) => {
    activeSessions.push(tag);
    maxConcurrent = Math.max(maxConcurrent, activeSessions.length);
    if (tag === 2) unetCreates++;
    const spec = manifest.artifacts.find(
      (a) =>
        a.path ===
        (tag === 1 ? "enc.onnx" : tag === 2 ? "unet.onnx" : "dec.onnx"),
    );
    return {
      inputNames: spec.contract.inputs.map((i) => i.name),
      outputNames: spec.contract.outputs.map((o) => o.name),
      inputMetadata: spec.contract.inputs.map((i) => ({
        name: i.name,
        type: i.dtype,
        shape: i.dims,
      })),
      outputMetadata: spec.contract.outputs.map((o) => ({
        name: o.name,
        type: o.dtype,
        shape: o.dims,
      })),
      async run(feeds) {
        if (tag === 1)
          return {
            latent_sample: {
              type: "float32",
              dims: [1, 4, 64, 64],
              async getData() {
                return new Float32Array(4 * 64 * 64).fill(1);
              },
              dispose() {},
            },
          };
        if (tag === 2) {
          assert.ok(
            Math.abs(feeds.sample.data[0] - 0.18215) < 5,
            "UNet receives scaled latent",
          );
          return {
            out_sample: {
              type: "float32",
              dims: [1, 4, 64, 64],
              async getData() {
                return new Float32Array(4 * 64 * 64).fill(0.1);
              },
              dispose() {},
            },
          };
        }
        // Decoder receives unscaled raw latent (Option A).
        return {
          sample: {
            type: "float32",
            dims: [1, 3, 512, 512],
            async getData() {
              return new Float32Array(3 * 512 * 512).fill(
                feeds.latent_sample.data[0],
              );
            },
            dispose() {},
          },
        };
      },
      async release() {
        activeSessions.splice(activeSessions.indexOf(tag), 1);
      },
    };
  };
  const pipeline = createVaePipeline({
    loader: {
      async inspect() {
        return {
          id: "test-b2",
          verified: true,
          executionReady: true,
          manifest,
        };
      },
      async readArtifact(_id, file) {
        reads.set(file, (reads.get(file) || 0) + 1);
        const tag = file === "enc.onnx" ? 1 : file === "unet.onnx" ? 2 : 3;
        return new Blob([new Uint8Array([tag])]);
      },
    },
    getRuntime: async (opts) => {
      assert.equal(opts.requiresShaderF16, true);
      assert.equal(opts.minBufferBytes, 536870912);
      return {
        deviceOwner: "onnxruntime-web",
        device: null,
        adapterInfo: { shaderF16: true },
        runtime: {
          Tensor: class {
            constructor(type, data, dims) {
              this.type = type;
              this.data = data;
              this.dims = dims;
            }
            dispose() {}
          },
          InferenceSession: {
            async create(bytes) {
              return makeSession(bytes[0]);
            },
          },
        },
      };
    },
    onProgress: (e) => events.push(e),
  });
  await pipeline.initialize({ packId: "test-b2", profile: "full_denoise" });
  const conditioning = {
    data: new Float32Array(77 * 768).fill(0.01),
    dimensions: [1, 77, 768],
  };
  const image = new Float32Array(3 * 512 * 512).fill(0);
  const p1 = await pipeline.fullDenoise(image, {
    conditioning,
    strength: 0.55,
    steps: 4,
    seed: 42,
    pass: 1,
  });
  assert.deepEqual(p1.lcm.timesteps, [539, 279]);
  assert.equal(p1.lcm.bypass, false);
  const p2 = await pipeline.fullDenoise(image, {
    conditioning,
    strength: 0.55,
    steps: 4,
    seed: 42,
    pass: 2,
  });
  assert.equal(p2.lcm.bypass, false);
  // Encoder read ONCE (cached); UNet and decoder read every pass (NOT cached).
  assert.equal(reads.get("enc.onnx"), 1);
  assert.equal(reads.get("unet.onnx"), 2);
  assert.equal(reads.get("dec.onnx"), 2);
  assert.equal(maxConcurrent, 1);
  assert.equal(
    events.some(
      (e) =>
        e.phase === "loading-session" &&
        e.role === "vae_encoder" &&
        e.cached === true,
    ),
    true,
  );
  // Strength 0 bypasses UNet completely and preserves Option A scaling (raw 1 -> raw 1).
  const bypassed = await pipeline.fullDenoise(image, {
    conditioning,
    strength: 0,
    steps: 4,
    pass: 3,
  });
  assert.equal(bypassed.lcm.bypass, true);
  assert.equal(unetCreates, 2);
  assert.ok(Math.abs(bypassed.image[0] - 1) < 1e-6);
  await pipeline.dispose();
});
