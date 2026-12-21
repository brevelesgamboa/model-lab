import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import {
  PackLoader,
  PACK_MANIFEST_NAME,
  validatePackManifest,
  normalizePackPath,
  createTargetPackTemplate,
  openPackStore,
  pickLocalFolder,
} from "../../assets/js/models/neural-resynthesis/pack-loader.js";
import { Sha256 } from "../../assets/js/models/neural-resynthesis/sha256.js";
import {
  createSessionPipeline,
  strictWebGpuSessionOptions,
} from "../../assets/js/models/neural-resynthesis/session-pipeline.js";
const digest = (value) => createHash("sha256").update(value).digest("hex");
const encode = (value) => new TextEncoder().encode(value);
function file(path, value) {
  const blob = new Blob([value]);
  Object.defineProperties(blob, {
    name: { value: path.split("/").at(-1) },
    webkitRelativePath: { value: path },
  });
  return blob;
}
function fixture({ verified = true, external = false } = {}) {
  const values = new Map([
    ["unet/model.onnx", encode("unet")],
    ["vae_encoder/model.onnx", encode("encoder")],
    ["vae_decoder/model.onnx", encode("decoder")],
  ]);
  const artifacts = [...values].map(([path, value]) => ({
    role: path.split("/")[0],
    path,
    ...(verified ? { bytes: value.length, sha256: digest(value) } : {}),
    externalData: [],
  }));
  if (external) {
    const data = encode("external weights");
    values.set("unet/model.onnx_data", data);
    artifacts[0].externalData.push({
      location: "model.onnx_data",
      bytes: data.length,
      sha256: digest(data),
    });
  }
  const manifest = {
    version: 1,
    engine: "sd15-lcm",
    id: "test-pack",
    revision: verified ? "fixture-v1" : null,
    artifacts,
  };
  return {
    manifest,
    values,
    files: () => [
      file(`fixture/${PACK_MANIFEST_NAME}`, JSON.stringify(manifest)),
      ...[...values].map(([path, value]) => file(`fixture/${path}`, value)),
    ],
  };
}
class MemoryStore {
  constructor() {
    this.kind = "memory-test";
    this.values = new Map();
  }
  async read(key) {
    return this.values.get(key) ?? null;
  }
  async write(key, chunks) {
    const result = [];
    for await (const chunk of chunks) {
      if (this.failWrite?.(key)) {
        const e = Error("quota");
        e.name = "QuotaExceededError";
        throw e;
      }
      result.push(chunk.slice());
    }
    this.values.set(key, new Blob(result));
  }
  async list(prefix = "") {
    return [...this.values.keys()].filter((key) => key.startsWith(prefix));
  }
  async remove(key) {
    this.values.delete(key);
  }
}
test("artifact checksum agrees with standard vectors and Node across chunk boundaries", () => {
  for (const value of [
    "",
    "abc",
    "x".repeat(55),
    "x".repeat(56),
    "x".repeat(64),
    "0123456789abcdef".repeat(10000),
  ]) {
    const h = new Sha256(),
      data = encode(value);
    for (let i = 0; i < data.length; i += 37)
      h.update(data.subarray(i, i + 37));
    assert.equal(h.digestHex(), digest(value));
    assert.equal(h.digestHex(), digest(value));
    assert.throws(() => h.update(encode("extra")), /finalized/);
  }
});
test("future pack template contains no invented revisions, integrity or compatibility claims", () => {
  const template = createTargetPackTemplate({ includeUpscaler: true }),
    v = validatePackManifest(template);
  assert.equal(v.metadataComplete, false);
  assert.equal(v.totalBytes, null);
  assert.equal(v.files.length, 4);
  assert.equal(
    template.artifacts[0].source.repository,
    "skillsafeai/dreamshaper-8-lcm-onnx-webgpu",
  );
  assert.equal(
    template.artifacts.at(-1).source.repository,
    "skillsafe-ai/adcsr-x4-onnx-webgpu",
  );
});
test("manifest rejects unsafe paths, duplicates, missing roles and bad sidecar resolution", () => {
  for (const path of [
    "/a",
    "../a",
    "a/../b",
    "a\\b",
    "a//b",
    "a/%2e%2e/b",
    "a?b",
    "C:/a",
  ])
    assert.throws(() => normalizePackPath(path), { code: "UNSAFE_PATH" });
  const a = fixture().manifest;
  a.artifacts[1].path = a.artifacts[0].path;
  assert.throws(() => validatePackManifest(a), { code: "DUPLICATE_PATH" });
  const b = fixture().manifest;
  b.artifacts[2].role = "upscaler";
  assert.throws(() => validatePackManifest(b), { code: "MISSING_ROLE" });
  const c = fixture({ external: true }).manifest;
  c.artifacts[0].externalData[0].path = "other/model.onnx_data";
  assert.throws(() => validatePackManifest(c), { code: "UNSAFE_PATH" });
});
test("local folder verifies complete artifacts/sidecars, reports bytes, and never enables execution", async () => {
  const store = new MemoryStore(),
    loader = new PackLoader({ store }),
    data = fixture({ external: true }),
    progress = [];
  const record = await loader.importFolder(data.files(), {
    onProgress: (p) => progress.push(p),
  });
  assert.equal(record.verified, true);
  assert.equal(record.executionReady, false);
  assert.equal(record.artifacts.length, 4);
  assert.equal(
    progress.at(-1).loadedBytes,
    [...data.values.values()].reduce((n, v) => n + v.length, 0),
  );
  assert.equal(
    await (await loader.readArtifact(record.id, "unet/model.onnx")).text(),
    "unet",
  );
  await assert.rejects(
    loader.importFolder(
      data.files().filter((f) => !f.webkitRelativePath.endsWith("onnx_data")),
    ),
    { code: "MISSING_FILE" },
  );
  const duplicate = data.files();
  duplicate.push(duplicate[1]);
  await assert.rejects(loader.importFolder(duplicate), {
    code: "DUPLICATE_PATH",
  });
});
test("unverified imports remain visibly unverified and a failed replacement preserves its prior commit", async () => {
  const store = new MemoryStore(),
    loader = new PackLoader({ store });
  const incomplete = await loader.importFolder(
    fixture({ verified: false }).files(),
  );
  assert.equal(incomplete.verified, false);
  assert.equal(incomplete.status, "unverified");
  const data = fixture(),
    previous = await loader.importFolder(data.files());
  data.manifest.artifacts[0].sha256 = "0".repeat(64);
  await assert.rejects(loader.importFolder(data.files()), {
    code: "HASH_MISMATCH",
  });
  assert.equal((await loader.inspect(previous.id)).token, previous.token);
  assert.equal((await store.list("data/")).length, 3);
});
test("cancel and quota errors remove staging, while replacement keeps one committed copy", async () => {
  const store = new MemoryStore(),
    loader = new PackLoader({ store }),
    controller = new AbortController(),
    data = fixture();
  await assert.rejects(
    loader.importFolder(data.files(), {
      signal: controller.signal,
      onProgress: () => controller.abort(),
    }),
    { name: "AbortError" },
  );
  assert.equal((await store.list("data/")).length, 0);
  assert.equal((await loader.list()).length, 0);
  store.failWrite = (key) => key.startsWith("data/");
  await assert.rejects(loader.importFolder(data.files()), {
    code: "QUOTA_EXCEEDED",
  });
  assert.equal((await store.list("data/")).length, 0);
  store.failWrite = null;
  await loader.importFolder(data.files());
  await loader.importFolder(data.files());
  assert.equal((await store.list("data/")).length, 3);
  await store.write("transactions/abandoned.json", [encode('{"createdAt":0}')]);
  await store.write("data/abandoned/partial", [encode("x")]);
  await loader.cleanupInterrupted({ olderThanMs: 0 });
  assert.equal(await store.read("data/abandoned/partial"), null);
  await loader.remove("test-pack");
  assert.equal((await store.list("data/")).length, 0);
});
test("public downloads require explicit permission and host validation before fetching", async () => {
  let calls = 0;
  const fetchImpl = async () => {
    calls++;
    throw Error("unexpected network");
  };
  const data = fixture();
  await assert.rejects(
    new PackLoader({ store: new MemoryStore(), fetchImpl }).download(
      data.manifest,
    ),
    { code: "NETWORK_DISABLED" },
  );
  for (const a of data.manifest.artifacts)
    a.url = `https://unapproved.example/${a.path}`;
  await assert.rejects(
    new PackLoader({
      store: new MemoryStore(),
      fetchImpl,
      allowNetwork: true,
      allowedDownloadHosts: ["weights.example"],
    }).download(data.manifest),
    { code: "HOST_NOT_ALLOWED" },
  );
  assert.equal(calls, 0);
});
test("OPFS is preferred; denied OPFS uses only Cache API", async () => {
  const root = {},
    events = [];
  const opfs = await openPackStore({
    navigatorRef: {
      storage: {
        getDirectory: async () => ({ getDirectoryHandle: async () => root }),
      },
    },
    cachesRef: {
      open() {
        throw Error("should not mirror");
      },
    },
  });
  assert.equal(opfs.kind, "opfs");
  const cache = await openPackStore({
    navigatorRef: {
      storage: {
        getDirectory() {
          throw Error("denied");
        },
      },
    },
    cachesRef: {
      async open() {
        events.push("cache");
        return {};
      },
    },
  });
  assert.equal(cache.kind, "cache-api");
  assert.deepEqual(events, ["cache"]);
});
test("native folder picker preserves nested paths and cancellation", async () => {
  const leaf = {
      kind: "file",
      async getFile() {
        return file("model.onnx", "graph");
      },
    },
    dir = {
      kind: "directory",
      async *entries() {
        yield ["model.onnx", leaf];
      },
    },
    root = {
      name: "pack",
      async *entries() {
        yield ["unet", dir];
      },
    };
  const picked = await pickLocalFolder({ picker: async () => root });
  assert.equal(picked[0].path, "pack/unet/model.onnx");
  await assert.rejects(
    pickLocalFolder({
      picker: async () => {
        throw new DOMException("cancel", "AbortError");
      },
    }),
    { name: "AbortError" },
  );
});
test("Milestone A cannot initialize neural sessions, and GPU policy never retries CPU", async () => {
  let calls = 0;
  const disabled = createSessionPipeline({
    getRuntime: async () => {
      calls++;
    },
  });
  await assert.rejects(disabled.initialize([]), { code: "NEURAL_UNAVAILABLE" });
  assert.equal(calls, 0);
  const policy = strictWebGpuSessionOptions();
  assert.deepEqual(policy.executionProviders, ["webgpu"]);
  assert.equal(policy.extra.session.disable_cpu_ep_fallback, "1");
  const pipeline = createSessionPipeline({
    enabled: true,
    getRuntime: async () => ({
      InferenceSession: {
        async create(_model, options) {
          calls++;
          assert.deepEqual(options, policy);
          throw Error("Unsupported GPU operator");
        },
      },
    }),
  });
  await assert.rejects(
    pipeline.initialize([{ role: "unet", model: new Uint8Array([1]) }]),
    /Unsupported GPU/,
  );
  assert.equal(calls, 1);
  await pipeline.dispose();
});
test("neural disposal waits for active inference and discards stale tensors before releasing sessions", async () => {
  let finish, started;
  const begin = new Promise((r) => {
      started = r;
    }),
    events = [];
  const pipeline = createSessionPipeline({
    enabled: true,
    getRuntime: async () => ({
      InferenceSession: {
        async create() {
          return {
            async run() {
              started();
              return new Promise((r) => {
                finish = r;
              });
            },
            async release() {
              events.push("release");
            },
          };
        },
      },
    }),
  });
  await pipeline.initialize([{ role: "unet", model: new Uint8Array([1]) }]);
  const run = pipeline.run("unet", {}),
    rejected = assert.rejects(run, { name: "AbortError" });
  await begin;
  const done = pipeline.dispose();
  assert.deepEqual(events, []);
  finish({
    result: {
      dispose() {
        events.push("tensor");
      },
    },
  });
  await rejected;
  await done;
  assert.deepEqual(events, ["tensor", "release"]);
});
test("late neural session creation is released exactly once after cancellation", async () => {
  let finish,
    started,
    releases = 0;
  const begin = new Promise((r) => {
    started = r;
  });
  const pipeline = createSessionPipeline({
    enabled: true,
    getRuntime: async () => ({
      InferenceSession: {
        create() {
          started();
          return new Promise((r) => {
            finish = r;
          });
        },
      },
    }),
  });
  const load = pipeline.initialize([
      { role: "unet", model: new Uint8Array([1]) },
    ]),
    rejected = assert.rejects(load, { name: "AbortError" });
  await begin;
  pipeline.cancel();
  finish({
    async release() {
      releases++;
    },
  });
  await rejected;
  await pipeline.dispose();
  assert.equal(releases, 1);
  assert.deepEqual(pipeline.status.roles, []);
});
