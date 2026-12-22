import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import {
  PackLoader,
  PACK_MANIFEST_NAME,
  validatePackManifest,
  pinnedArtifactURL,
} from "../../assets/js/models/neural-resynthesis/pack-loader.js";
const digest = (value) => createHash("sha256").update(value).digest("hex");
const encode = (value) => new TextEncoder().encode(value);
class MemoryStore {
  constructor(kind = "opfs") {
    this.kind = kind;
    this.values = new Map();
    this.writes = [];
  }
  async read(key) {
    return this.values.get(key) ?? null;
  }
  async list(prefix = "") {
    return [...this.values.keys()].filter((key) => key.startsWith(prefix));
  }
  async write(key, chunks) {
    const values = [];
    for await (const chunk of chunks) {
      values.push(chunk.slice());
      if (this.fail?.(key))
        throw new DOMException("full", "QuotaExceededError");
    }
    this.writes.push(key);
    this.values.set(key, new Blob(values));
  }
  async remove(key) {
    this.values.delete(key);
  }
}
function fixture({
  id = "vae-pair",
  full = false,
  resources = false,
  sidecar = false,
} = {}) {
  const values = new Map(),
    artifact = (id, kind, role, path, value) => {
      const bytes = encode(value);
      values.set(path, bytes);
      return {
        id,
        kind,
        ...(role ? { role } : {}),
        path,
        source: {
          repository: "fixture/sd15",
          commitSHA: "a".repeat(40),
          repoPath: `weights/${path}`,
          bytes: bytes.length,
          sha256: digest(bytes),
        },
      };
    };
  const artifacts = [
    artifact(
      "encoder",
      "graph",
      "vae_encoder",
      "encoder/model.onnx",
      "encoder",
    ),
    artifact(
      "decoder",
      "graph",
      "vae_decoder",
      "decoder/model.onnx",
      "decoder",
    ),
  ];
  artifacts[0].contract = { scaling_factor: 0.18215, output: "posterior_mean" };
  const profiles = {
    vae_roundtrip: {
      artifacts: { vae_encoder: "encoder", vae_decoder: "decoder" },
    },
  };
  if (full) {
    artifacts.push(
      artifact("unet", "graph", "unet", "unet/model.onnx", "unet"),
    );
    profiles.full_denoise = {
      artifacts: {
        vae_encoder: "encoder",
        vae_decoder: "decoder",
        unet: "unet",
      },
    };
  }
  if (resources) {
    artifacts.push(
      artifact("empty", "embedding", null, "embeddings/empty.f32", "embedding"),
      artifact("config", "config", null, "config.json", "{}"),
      artifact("notice", "notice", null, "LICENSE.txt", "notice"),
    );
    profiles.vae_roundtrip.resources = ["config", "notice"];
    if (full) profiles.full_denoise.resources = ["empty", "notice"];
  }
  if (sidecar) {
    const data = artifact(
      "encoder-data",
      "config",
      null,
      "encoder/weights.bin",
      "external",
    );
    artifacts[0].externalData = [
      { location: "weights.bin", path: data.path, source: data.source },
    ];
  }
  const manifest = {
    version: 2,
    engine: "sd15-lcm",
    id,
    label: "Fixture VAE",
    artifacts,
    profiles,
  };
  return {
    manifest,
    values,
    files() {
      return [
        file(PACK_MANIFEST_NAME, JSON.stringify(manifest)),
        ...[...values].map(([path, value]) => file(path, value)),
      ];
    },
  };
}
function file(path, value) {
  const blob = new Blob([value]);
  return { path, file: blob };
}
async function json(store, key, value) {
  await store.write(key, [encode(JSON.stringify(value))]);
}
function serializedLocks(events) {
  let tail = Promise.resolve();
  return {
    request(name, options, operation) {
      const run = tail.then(async () => {
        events.push(["acquire", name, options.mode]);
        try {
          return await operation();
        } finally {
          events.push(["release", name]);
        }
      });
      tail = run.catch(() => {});
      return run;
    },
  };
}
test("v2 profiles reference shared VAE graphs and accept typed resources and complete sidecars", () => {
  const data = fixture({ full: true, resources: true, sidecar: true }),
    validated = validatePackManifest(data.manifest);
  assert.equal(validated.files.length, 7);
  assert.equal(validated.metadataComplete, true);
  assert.equal(
    validated.manifest.artifacts[0].contract.scaling_factor,
    0.18215,
  );
  assert.equal(
    validated.manifest.profiles.full_denoise.artifacts.vae_encoder,
    "encoder",
  );
  assert.equal(validated.files.at(1).kind, "external-data");
  assert.match(
    validated.files[0].url,
    /\/resolve\/a{40}\/weights\/encoder\/model.onnx$/,
  );
});
test("v2 rejects missing source pins, incomplete sidecars, nonimmutable URLs, and invalid profile roles", () => {
  for (const field of [
    "repository",
    "commitSHA",
    "repoPath",
    "bytes",
    "sha256",
  ]) {
    const data = fixture();
    delete data.manifest.artifacts[0].source[field];
    assert.throws(
      () => validatePackManifest(data.manifest),
      field === "repoPath"
        ? { code: "UNSAFE_PATH" }
        : { code: "INVALID_PROVENANCE" },
    );
  }
  for (const commitSHA of ["main", "a".repeat(7), "z".repeat(40)]) {
    const data = fixture();
    data.manifest.artifacts[0].source.commitSHA = commitSHA;
    assert.throws(() => validatePackManifest(data.manifest), {
      code: "INVALID_PROVENANCE",
    });
  }
  const sidecar = fixture({ sidecar: true });
  delete sidecar.manifest.artifacts[0].externalData[0].source;
  assert.throws(() => validatePackManifest(sidecar.manifest), {
    code: "INVALID_PROVENANCE",
  });
  const url = fixture();
  url.manifest.artifacts[0].url =
    "https://huggingface.co/fixture/sd15/resolve/main/model.onnx";
  assert.throws(() => validatePackManifest(url.manifest), {
    code: "INVALID_PROVENANCE",
  });
  const profile = fixture();
  profile.manifest.profiles.vae_roundtrip.artifacts.vae_decoder = "encoder";
  assert.throws(() => validatePackManifest(profile.manifest), {
    code: "INVALID_PROFILE",
  });
});
test("content addressing reuses artifacts between profiles, packs and replacement imports", async () => {
  const store = new MemoryStore(),
    loader = new PackLoader({ store }),
    first = fixture({ full: true, resources: true });
  const record = await loader.importFolder(first.files());
  assert.equal(record.executionReady, true);
  assert.deepEqual(record.profiles, ["vae_roundtrip", "full_denoise"]);
  assert.equal((await store.list("blobs/")).length, 6);
  assert.equal(
    await (await loader.readArtifact(record.id, "encoder")).text(),
    "encoder",
  );
  const second = fixture({ id: "second" });
  await loader.importFolder(second.files());
  assert.equal((await store.list("blobs/")).length, 6);
  const writes = store.writes.filter((key) => key.startsWith("blobs/")).length;
  await loader.importFolder(first.files());
  assert.equal(
    store.writes.filter((key) => key.startsWith("blobs/")).length,
    writes,
  );
  await loader.remove(first.manifest.id);
  assert.equal((await store.list("blobs/")).length, 2);
  assert.equal(
    await (await loader.readArtifact("second", "decoder")).text(),
    "decoder",
  );
  await loader.remove("second");
  assert.equal((await store.list("blobs/")).length, 0);
});
test("failed replacement retains previous metadata and reused artifacts without leaking new blobs", async () => {
  const store = new MemoryStore(),
    loader = new PackLoader({ store }),
    data = fixture();
  const previous = await loader.importFolder(data.files());
  const updated = fixture({ full: true });
  updated.manifest.artifacts.at(-1).source.sha256 = "0".repeat(64);
  await assert.rejects(loader.importFolder(updated.files()), {
    code: "HASH_MISMATCH",
  });
  assert.equal((await loader.inspect(previous.id)).token, previous.token);
  assert.equal((await store.list("blobs/")).length, 2);
  assert.equal((await store.list("transactions/")).length, 0);
});
test("v2 download follows verified HTTPS redirects and checks delivered bytes and hash", async () => {
  const data = fixture(),
    calls = [],
    loader = new PackLoader({
      store: new MemoryStore(),
      allowNetwork: true,
      async fetchImpl(url, options) {
        calls.push({ url, options });
        const path = decodeURIComponent(
          new URL(url).pathname.split("/weights/")[1],
        );
        const response = new Response(data.values.get(path));
        Object.defineProperties(response, {
          url: { value: "https://cas-bridge.xethub.hf.co/download?token=test" },
          redirected: { value: true },
        });
        return response;
      },
    });
  await loader.download(data.manifest);
  assert.equal(calls.length, 2);
  assert.equal(calls[0].options.redirect, "follow");
  assert.equal(calls[0].options.credentials, "omit");
  assert.equal(calls[0].options.cache, "no-store");
  assert.equal(
    calls[0].url,
    pinnedArtifactURL(data.manifest.artifacts[0].source),
  );
});
test("v2 rejects unapproved final hosts and altered download bodies", async () => {
  const data = fixture();
  const redirected = new PackLoader({
    store: new MemoryStore(),
    allowNetwork: true,
    fetchImpl: async () => {
      const response = new Response("encoder");
      Object.defineProperty(response, "url", {
        value: "https://evil.example/weights",
      });
      return response;
    },
  });
  await assert.rejects(redirected.download(data.manifest), {
    code: "HOST_NOT_ALLOWED",
  });
  const changed = new PackLoader({
    store: new MemoryStore(),
    allowNetwork: true,
    fetchImpl: async () => new Response("altered"),
  });
  await assert.rejects(changed.download(data.manifest), {
    code: "HASH_MISMATCH",
  });
});
test("replacement headroom is checked before fetching and counts only missing shared bytes", async () => {
  const store = new MemoryStore(),
    data = fixture(),
    loader = new PackLoader({ store });
  await loader.importFolder(data.files());
  let calls = 0;
  const checked = new PackLoader({
    store,
    allowNetwork: true,
    headroomBytes: 0,
    navigatorRef: {
      storage: { estimate: async () => ({ usage: 90, quota: 90 }) },
    },
    fetchImpl() {
      calls++;
      throw Error("network should not occur");
    },
  });
  await checked.download(data.manifest);
  assert.equal(calls, 0);
  const larger = fixture({ full: true });
  await assert.rejects(checked.download(larger.manifest), {
    code: "INSUFFICIENT_HEADROOM",
  });
  assert.equal(calls, 0);
  assert.equal(
    (await checked.inspect(data.manifest.id)).manifest.artifacts.length,
    2,
  );
});
test("all mutating APIs acquire the same cross-tab inventory lock", async () => {
  const events = [],
    store = new MemoryStore(),
    navigatorRef = { locks: serializedLocks(events) },
    loader = new PackLoader({ store, navigatorRef });
  await loader.importFolder(fixture().files());
  await loader.cleanupInterrupted();
  await loader.remove("vae-pair");
  await loader.clear();
  const acquired = events.filter((event) => event[0] === "acquire");
  assert.equal(acquired.length, 4);
  assert.equal(new Set(acquired.map((event) => event[1])).size, 1);
  assert.ok(acquired.every((event) => event[2] === "exclusive"));
});
test("a second loader clear waits for active import rather than deleting in-flight data", async () => {
  let resume, began;
  const started = new Promise((resolve) => {
      began = resolve;
    }),
    events = [],
    store = new MemoryStore(),
    locks = serializedLocks(events),
    data = fixture();
  const importer = new PackLoader({
    store,
    navigatorRef: { locks },
    allowNetwork: true,
    async fetchImpl(url) {
      if (!resume) {
        began();
        await new Promise((resolve) => {
          resume = resolve;
        });
      }
      return new Response(
        data.values.get(new URL(url).pathname.split("/weights/")[1]),
      );
    },
  });
  const removing = new PackLoader({ store, navigatorRef: { locks } });
  const imported = importer.download(data.manifest);
  await started;
  let cleared = false;
  const clearing = removing.clear().then(() => {
    cleared = true;
  });
  await Promise.resolve();
  assert.equal(cleared, false);
  resume();
  await imported;
  await clearing;
  assert.equal((await importer.list()).length, 0);
  assert.equal((await store.list("blobs/")).length, 0);
});
test("backend inventory discovers Cache API packs after OPFS becomes available and retains ownership", async () => {
  const cache = new MemoryStore("cache-api"),
    opfs = new MemoryStore("opfs"),
    data = fixture();
  const cached = await new PackLoader({ store: cache }).importFolder(
    data.files(),
  );
  const loader = new PackLoader({ stores: [opfs, cache] });
  assert.equal((await loader.inspect(cached.id)).storage, "cache-api");
  assert.equal(
    await (await loader.readArtifact(cached.id, "encoder")).text(),
    "encoder",
  );
  const replacement = await loader.importFolder(data.files());
  assert.equal(replacement.storage, "cache-api");
  assert.equal((await opfs.list()).length, 0);
  await loader.clear();
  assert.equal((await cache.list()).length, 0);
});
test("crash cleanup removes abandoned staging and partial blobs while preserving committed shared content", async () => {
  const store = new MemoryStore(),
    loader = new PackLoader({ store }),
    record = await loader.importFolder(fixture().files()),
    retained = record.artifacts[0].key,
    partial = `blobs/${"0".repeat(64)}`;
  await json(store, "transactions/crashed.json", {
    createdAt: 0,
    newKeys: [retained, partial],
  });
  await store.write(partial, [encode("partial")]);
  await store.write("staging/crashed/partial", [encode("partial")]);
  await store.write("staging/no-marker/partial", [encode("partial")]);
  await loader.cleanupInterrupted({ olderThanMs: 0 });
  assert.equal(await store.read(partial), null);
  assert.ok(await store.read(retained));
  assert.equal((await store.list("staging/")).length, 0);
  assert.equal((await loader.inspect(record.id)).token, record.token);
});
test("cancellation rolls back v2 new blobs without committing an execution profile", async () => {
  const store = new MemoryStore(),
    loader = new PackLoader({ store }),
    controller = new AbortController();
  await assert.rejects(
    loader.importFolder(fixture().files(), {
      signal: controller.signal,
      onProgress(event) {
        if (event.phase === "storing") controller.abort();
      },
    }),
    { name: "AbortError" },
  );
  assert.equal((await store.list("blobs/")).length, 0);
  assert.equal((await loader.list()).length, 0);
});
test("a new OPFS pack reuses Cache API artifacts without duplicating bytes across backends", async () => {
  const cache = new MemoryStore("cache-api"),
    opfs = new MemoryStore("opfs"),
    original = fixture({ id: "cached" });
  await new PackLoader({ store: cache }).importFolder(original.files());
  const loader = new PackLoader({ stores: [opfs, cache] }),
    second = fixture({ id: "new-pack", full: true });
  const record = await loader.importFolder(second.files());
  assert.equal(record.storage, "opfs");
  assert.equal(
    record.artifacts.find((artifact) => artifact.role === "vae_encoder")
      .storage,
    "cache-api",
  );
  assert.equal((await opfs.list("blobs/")).length, 1);
  assert.equal((await cache.list("blobs/")).length, 2);
  await loader.remove("cached");
  assert.equal(
    await (await loader.readArtifact("new-pack", "encoder")).text(),
    "encoder",
  );
  assert.equal((await cache.list("blobs/")).length, 2);
  await loader.remove("new-pack");
  assert.equal((await opfs.list("blobs/")).length, 0);
  assert.equal((await cache.list("blobs/")).length, 0);
});
test("an uncommitted crash blob with the correct length is not trusted as verified content", async () => {
  const store = new MemoryStore(),
    loader = new PackLoader({ store }),
    data = fixture(),
    source = data.manifest.artifacts[0].source,
    key = `blobs/${source.sha256}`;
  await store.write(key, [encode("invalid")]);
  await json(store, "transactions/crashed.json", {
    createdAt: Date.now(),
    newKeys: [key],
  });
  const record = await loader.importFolder(data.files());
  assert.equal(
    await (await loader.readArtifact(record.id, "encoder")).text(),
    "encoder",
  );
  await loader.cleanupInterrupted({ olderThanMs: 0 });
  assert.equal(
    await (await loader.readArtifact(record.id, "encoder")).text(),
    "encoder",
  );
});
test("production remove and clear fail closed without cross-tab Web Locks before touching storage", async () => {
  let storageReads = 0;
  const loader = new PackLoader({
    navigatorRef: {
      storage: {
        getDirectory() {
          storageReads++;
          throw new Error("must not open storage");
        },
      },
    },
    cachesRef: {
      open() {
        storageReads++;
        throw new Error("must not open storage");
      },
    },
  });
  await assert.rejects(loader.remove("vae-pair"), {
    code: "WEB_LOCKS_UNAVAILABLE",
  });
  await assert.rejects(loader.clear(), { code: "WEB_LOCKS_UNAVAILABLE" });
  assert.equal(storageReads, 0);
});
test("explicit injected stores retain deterministic realm-local mutation serialization without Web Locks", async () => {
  const store = new MemoryStore(),
    first = new PackLoader({ store, navigatorRef: {} }),
    second = new PackLoader({ stores: [store], navigatorRef: {} });
  const importPromise = first.importFolder(fixture().files());
  await importPromise;
  const clearPromise = second.clear();
  await clearPromise;
  assert.equal((await first.list()).length, 0);
  assert.equal((await store.list("blobs/")).length, 0);
});
