import { Sha256 } from "./sha256.js";
export const PACK_VERSION = 2;
export const PACK_MANIFEST_NAME = "resynthesis-pack.json";
export const PACK_CACHE_NAME = "model-lab-neural-resynthesis-v1";
export const REQUIRED_ROLES = Object.freeze([
  "unet",
  "vae_encoder",
  "vae_decoder",
]);
const ROLES = new Set([...REQUIRED_ROLES, "upscaler"]);
const encode = (value) => new TextEncoder().encode(JSON.stringify(value));
const object = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
export class PackLoaderError extends Error {
  constructor(code, message, cause) {
    super(message, { cause });
    this.name = "PackLoaderError";
    this.code = code;
  }
}
function fail(code, message) {
  throw new PackLoaderError(code, message);
}
function abort(signal) {
  signal?.throwIfAborted();
}
function packId(id) {
  if (typeof id !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$/.test(id))
    fail("INVALID_MANIFEST", "Invalid pack ID.");
  return id;
}
export function normalizePackPath(path) {
  if (
    typeof path !== "string" ||
    !path ||
    path.length > 1024 ||
    /[\\:%?#\u0000-\u001f\u007f]/.test(path) ||
    path.startsWith("/") ||
    path.split("/").some((p) => !p || p === "." || p === "..")
  )
    fail("UNSAFE_PATH", `Unsafe relative pack path: ${String(path)}`);
  return path;
}
function validateLegacyManifest(raw, { availablePaths } = {}) {
  if (!object(raw) || raw.version !== 1 || raw.engine !== "sd15-lcm")
    fail("INVALID_MANIFEST", 'Expected pack version 1 and engine "sd15-lcm".');
  const id = packId(raw.id),
    warnings = [],
    files = [],
    paths = new Set(),
    roles = new Set();
  if (
    raw.revision != null &&
    (typeof raw.revision !== "string" ||
      !raw.revision.trim() ||
      raw.revision.length > 200)
  )
    fail("INVALID_MANIFEST", "Invalid pack revision.");
  if (!raw.revision) warnings.push("Missing immutable pack revision.");
  function add(entry, path) {
    path = normalizePackPath(path);
    if (paths.has(path)) fail("DUPLICATE_PATH", `Duplicate artifact: ${path}`);
    paths.add(path);
    if (availablePaths && !availablePaths.has(path))
      fail("MISSING_FILE", `Missing declared artifact: ${path}`);
    if (entry.sha256 != null && typeof entry.sha256 !== "string")
      fail("INVALID_MANIFEST", `Invalid SHA-256: ${path}`);
    const bytes = entry.bytes ?? null,
      sha256 = entry.sha256?.toLowerCase() ?? null;
    if (bytes !== null && (!Number.isSafeInteger(bytes) || bytes <= 0))
      fail("INVALID_MANIFEST", `Invalid byte size: ${path}`);
    if (sha256 !== null && !/^[a-f0-9]{64}$/.test(sha256))
      fail("INVALID_MANIFEST", `Invalid SHA-256: ${path}`);
    if (bytes === null) warnings.push(`Missing byte size: ${path}`);
    if (sha256 === null) warnings.push(`Missing SHA-256: ${path}`);
    let url = null;
    if (entry.url) {
      try {
        const u = new URL(entry.url);
        if (u.protocol !== "https:" || u.username || u.password || u.hash)
          throw Error();
        url = u.href;
      } catch {
        fail("INVALID_MANIFEST", `Invalid HTTPS artifact URL: ${path}`);
      }
    }
    const file = { path, bytes, sha256, url };
    files.push(file);
    return file;
  }
  if (
    !Array.isArray(raw.artifacts) ||
    raw.artifacts.length < 3 ||
    raw.artifacts.length > 4
  )
    fail(
      "INVALID_MANIFEST",
      "Provide three core graphs and, optionally, one upscaler.",
    );
  const artifacts = raw.artifacts.map((entry) => {
    if (!object(entry) || !ROLES.has(entry.role) || roles.has(entry.role))
      fail("INVALID_MANIFEST", "Unknown or duplicate graph role.");
    roles.add(entry.role);
    const path = normalizePackPath(entry.path);
    if (!/\.onnx$/i.test(path))
      fail("INVALID_MANIFEST", `Expected ONNX graph: ${path}`);
    const graph = add(entry, path);
    graph.role = entry.role;
    graph.kind = "graph";
    if (entry.externalData !== undefined && !Array.isArray(entry.externalData))
      fail("INVALID_MANIFEST", "Invalid external-data list.");
    const dir = path.includes("/")
      ? path.slice(0, path.lastIndexOf("/") + 1)
      : "";
    const externalData = (entry.externalData || []).map((sidecar) => {
      if (!object(sidecar))
        fail("INVALID_MANIFEST", "Invalid external-data declaration.");
      const location = normalizePackPath(sidecar.location),
        expected = dir + location;
      if ((sidecar.path ?? expected) !== expected)
        fail("UNSAFE_PATH", `External data must resolve relative to ${path}.`);
      const descriptor = add(sidecar, expected);
      Object.assign(descriptor, {
        role: entry.role,
        kind: "external-data",
        location,
        graphPath: path,
      });
      return { ...descriptor };
    });
    return {
      ...graph,
      externalData,
      source: object(entry.source) ? { ...entry.source } : null,
    };
  });
  for (const role of REQUIRED_ROLES)
    if (!roles.has(role)) fail("MISSING_ROLE", `Missing graph role: ${role}`);
  const totalBytes = files.every((f) => f.bytes !== null)
    ? files.reduce((s, f) => s + f.bytes, 0)
    : null;
  if (totalBytes !== null && !Number.isSafeInteger(totalBytes))
    fail("INVALID_MANIFEST", "Pack exceeds supported byte range.");
  return {
    manifest: {
      version: 1,
      engine: "sd15-lcm",
      id,
      label: typeof raw.label === "string" ? raw.label.slice(0, 200) : id,
      revision: raw.revision ?? null,
      artifacts,
    },
    files,
    warnings,
    metadataComplete:
      Boolean(raw.revision) &&
      files.every((f) => f.bytes !== null && f.sha256 !== null),
    totalBytes,
  };
}
const SOURCE_REPOSITORY =
  /^[a-zA-Z0-9][a-zA-Z0-9._-]*\/[a-zA-Z0-9][a-zA-Z0-9._-]*$/;
const RESOURCE_KINDS = new Set(["graph", "embedding", "config", "notice"]);
const PROFILE_ROLES = {
  vae_roundtrip: ["vae_encoder", "vae_decoder"],
  full_denoise: ["vae_encoder", "vae_decoder", "unet"],
};
const DEFAULT_DOWNLOAD_HOSTS = ["huggingface.co"];
const DEFAULT_REDIRECT_HOSTS = [
  "huggingface.co",
  "cdn-lfs.huggingface.co",
  "cdn-lfs-us-1.huggingface.co",
  "cdn-lfs-eu-1.huggingface.co",
  "cas-bridge.xethub.hf.co",
  "us.aws.cdn.hf.co",
  "eu.aws.cdn.hf.co",
];
function sourceBinding(source, path) {
  if (
    !object(source) ||
    !SOURCE_REPOSITORY.test(source.repository) ||
    typeof source.commitSHA !== "string" ||
    !/^[a-fA-F0-9]{40}$/.test(source.commitSHA) ||
    !Number.isSafeInteger(source.bytes) ||
    source.bytes <= 0 ||
    typeof source.sha256 !== "string" ||
    !/^[a-fA-F0-9]{64}$/.test(source.sha256)
  )
    fail(
      "INVALID_PROVENANCE",
      `Every v2 artifact needs repository, 40-character commitSHA, repoPath, bytes and SHA-256: ${path}`,
    );
  return {
    repository: source.repository,
    commitSHA: source.commitSHA.toLowerCase(),
    repoPath: normalizePackPath(source.repoPath),
    bytes: source.bytes,
    sha256: source.sha256.toLowerCase(),
  };
}
export function pinnedArtifactURL(source) {
  return `https://huggingface.co/${source.repository}/resolve/${source.commitSHA}/${source.repoPath.split("/").map(encodeURIComponent).join("/")}`;
}
function validateV2Manifest(raw, { availablePaths } = {}) {
  if (raw.engine !== "sd15-lcm")
    fail("INVALID_MANIFEST", 'Expected engine "sd15-lcm".');
  const id = packId(raw.id),
    files = [],
    paths = new Set(),
    ids = new Set();
  if (
    !Array.isArray(raw.artifacts) ||
    !raw.artifacts.length ||
    raw.artifacts.length > 128
  )
    fail("INVALID_MANIFEST", "Provide one to 128 typed artifacts.");
  function add(entry, path, kind, artifactId) {
    path = normalizePackPath(path);
    if (paths.has(path)) fail("DUPLICATE_PATH", `Duplicate artifact: ${path}`);
    paths.add(path);
    if (availablePaths && !availablePaths.has(path))
      fail("MISSING_FILE", `Missing declared artifact: ${path}`);
    const source = sourceBinding(entry.source, path),
      url = pinnedArtifactURL(source);
    if (entry.url && entry.url !== url)
      fail(
        "INVALID_PROVENANCE",
        `URL must match immutable source binding: ${path}`,
      );
    const descriptor = {
      path,
      kind,
      artifactId,
      role: entry.role ?? null,
      source,
      bytes: source.bytes,
      sha256: source.sha256,
      url,
    };
    files.push(descriptor);
    return descriptor;
  }
  const artifacts = raw.artifacts.map((entry) => {
    if (!object(entry) || !RESOURCE_KINDS.has(entry.kind))
      fail("INVALID_MANIFEST", "Unknown artifact kind.");
    const artifactId = packId(entry.id);
    if (ids.has(artifactId))
      fail("DUPLICATE_ARTIFACT", `Duplicate artifact ID: ${artifactId}`);
    ids.add(artifactId);
    if (
      entry.kind === "graph" &&
      (!ROLES.has(entry.role) || !/\.onnx$/i.test(entry.path))
    )
      fail("INVALID_MANIFEST", "Graphs need an ONNX path and a known role.");
    const graph = add(entry, entry.path, entry.kind, artifactId),
      dir = graph.path.includes("/")
        ? graph.path.slice(0, graph.path.lastIndexOf("/") + 1)
        : "";
    if (
      entry.externalData !== undefined &&
      (!Array.isArray(entry.externalData) || entry.kind !== "graph")
    )
      fail(
        "INVALID_MANIFEST",
        "Only graph artifacts may declare external data.",
      );
    const externalData = (entry.externalData ?? []).map((sidecar) => {
      if (!object(sidecar))
        fail("INVALID_MANIFEST", "Invalid external-data declaration.");
      const location = normalizePackPath(sidecar.location),
        path = dir + location;
      if (sidecar.path !== undefined && sidecar.path !== path)
        fail(
          "UNSAFE_PATH",
          `External data must resolve relative to ${graph.path}.`,
        );
      return {
        ...add(sidecar, path, "external-data", artifactId),
        role: graph.role,
        location,
        graphPath: graph.path,
      };
    });
    return { ...entry, ...graph, id: artifactId, externalData };
  });
  if (!object(raw.profiles) || !Object.keys(raw.profiles).length)
    fail("INVALID_PROFILE", "Provide at least one execution profile.");
  const profiles = {};
  for (const [name, profile] of Object.entries(raw.profiles)) {
    if (!PROFILE_ROLES[name] || !object(profile) || !object(profile.artifacts))
      fail("INVALID_PROFILE", `Unknown or invalid profile: ${name}`);
    for (const role of PROFILE_ROLES[name]) {
      const artifact = artifacts.find((a) => a.id === profile.artifacts[role]);
      if (!artifact || artifact.kind !== "graph" || artifact.role !== role)
        fail("INVALID_PROFILE", `Profile ${name} needs ${role}.`);
    }
    if (
      Object.keys(profile.artifacts).some(
        (role) => !PROFILE_ROLES[name].includes(role),
      )
    )
      fail("INVALID_PROFILE", `Unknown graph role in ${name}.`);
    if (
      profile.resources !== undefined &&
      (!Array.isArray(profile.resources) ||
        profile.resources.some(
          (resource) =>
            !artifacts.some((a) => a.id === resource && a.kind !== "graph"),
        ))
    )
      fail("INVALID_PROFILE", `Invalid profile resources: ${name}`);
    profiles[name] = {
      ...profile,
      artifacts: { ...profile.artifacts },
      resources: [...new Set(profile.resources ?? [])],
    };
  }
  const distinct = new Map();
  for (const file of files) {
    const previous = distinct.get(file.sha256);
    if (previous && previous.bytes !== file.bytes)
      fail(
        "INVALID_MANIFEST",
        "Identical checksums cannot declare different sizes.",
      );
    distinct.set(file.sha256, file);
  }
  const totalBytes = [...distinct.values()].reduce(
    (n, file) => n + file.bytes,
    0,
  );
  if (!Number.isSafeInteger(totalBytes))
    fail("INVALID_MANIFEST", "Pack exceeds supported byte range.");
  return {
    manifest: {
      ...raw,
      id,
      version: 2,
      label: typeof raw.label === "string" ? raw.label.slice(0, 200) : id,
      artifacts,
      profiles,
    },
    files,
    warnings: [],
    metadataComplete: true,
    totalBytes,
  };
}
export function validatePackManifest(raw, options = {}) {
  if (!object(raw)) fail("INVALID_MANIFEST", "Expected a pack manifest.");
  if (raw.version === 2) return validateV2Manifest(raw, options);
  if (raw.version === 1) return validateLegacyManifest(raw, options);
  fail(
    "INVALID_MANIFEST",
    'Expected pack version 1 or 2 and engine "sd15-lcm".',
  );
}

// A schema template, never a claim of verified checkpoint compatibility.
export function createTargetPackTemplate({ includeUpscaler = false } = {}) {
  const artifact = (role, repository) => ({
    role,
    path: `${role}/model.onnx`,
    bytes: null,
    sha256: null,
    url: null,
    externalData: [],
    source: { repository, revision: null },
  });
  return {
    version: 1,
    engine: "sd15-lcm",
    id: "dreamshaper-8-lcm-sd15",
    label: "DreamShaper 8 LCM + compatible SD 1.5 VAE",
    revision: null,
    artifacts: [
      artifact("unet", "skillsafeai/dreamshaper-8-lcm-onnx-webgpu"),
      artifact("vae_encoder", null),
      artifact("vae_decoder", "skillsafeai/dreamshaper-8-lcm-onnx-webgpu"),
      ...(includeUpscaler
        ? [artifact("upscaler", "skillsafe-ai/adcsr-x4-onnx-webgpu")]
        : []),
    ],
  };
}
async function* chunksOf(source, signal) {
  abort(signal);
  const stream =
    typeof source?.stream === "function" ? source.stream() : source;
  if (stream?.getReader) {
    const reader = stream.getReader(),
      stop = () => {
        void reader.cancel().catch(() => {});
      };
    signal?.addEventListener("abort", stop, { once: true });
    try {
      for (;;) {
        abort(signal);
        const next = await reader.read();
        abort(signal);
        if (next.done) break;
        yield next.value;
      }
    } finally {
      signal?.removeEventListener("abort", stop);
      reader.releaseLock();
    }
  } else if (stream?.[Symbol.asyncIterator] || stream?.[Symbol.iterator]) {
    for await (const chunk of stream) {
      abort(signal);
      yield chunk;
    }
  } else fail("INVALID_SOURCE", "Artifact source is not readable.");
}
async function opfsStore(root) {
  async function parent(key, create) {
    const parts = normalizePackPath(key).split("/"),
      name = parts.pop();
    let directory = root;
    for (const p of parts)
      directory = await directory.getDirectoryHandle(p, { create });
    return { directory, name };
  }
  async function list(directory, prefix, result) {
    for await (const [name, h] of directory.entries()) {
      if (h.kind === "directory") await list(h, prefix + name + "/", result);
      else result.push(prefix + name);
    }
  }
  return {
    kind: "opfs",
    async read(key) {
      try {
        const { directory, name } = await parent(key, false);
        return await (await directory.getFileHandle(name)).getFile();
      } catch (e) {
        if (e.name === "NotFoundError") return null;
        throw e;
      }
    },
    async write(key, chunks) {
      const { directory, name } = await parent(key, true),
        file = await directory.getFileHandle(name, { create: true }),
        writer = await file.createWritable();
      try {
        for await (const chunk of chunks) await writer.write(chunk);
        await writer.close();
      } catch (e) {
        await writer.abort().catch(() => {});
        throw e;
      }
    },
    async remove(key) {
      try {
        const { directory, name } = await parent(key, false);
        await directory.removeEntry(name);
      } catch (e) {
        if (e.name !== "NotFoundError") throw e;
      }
    },
    async list(prefix = "") {
      const result = [];
      await list(root, "", result);
      return result.filter((k) => k.startsWith(prefix));
    },
    async removeTree(key) {
      try {
        const { directory, name } = await parent(key, false);
        await directory.removeEntry(name, { recursive: true });
      } catch (error) {
        if (error.name !== "NotFoundError") throw error;
      }
    },
    async listDirectories(key) {
      try {
        const { directory, name } = await parent(key, false),
          child = await directory.getDirectoryHandle(name),
          result = [];
        for await (const [entry, handle] of child.entries())
          if (handle.kind === "directory") result.push(`${key}/${entry}/`);
        return result;
      } catch (error) {
        if (error.name === "NotFoundError") return [];
        throw error;
      }
    },
  };
}
function cacheStore(cache) {
  const url = (key) =>
    "https://neural-resynthesis.invalid/" +
    normalizePackPath(key).split("/").map(encodeURIComponent).join("/");
  return {
    kind: "cache-api",
    async read(key) {
      const r = await cache.match(url(key));
      return r ? r.blob() : null;
    },
    async write(key, chunks) {
      const it = chunks[Symbol.asyncIterator]?.() ?? chunks[Symbol.iterator]();
      const body = new ReadableStream({
        async pull(c) {
          try {
            const n = await it.next();
            if (n.done) c.close();
            else c.enqueue(n.value);
          } catch (e) {
            c.error(e);
          }
        },
        async cancel() {
          await it.return?.();
        },
      });
      try {
        await cache.put(
          url(key),
          new Response(body, {
            headers: { "Content-Type": "application/octet-stream" },
          }),
        );
      } catch (e) {
        await it.return?.();
        throw e;
      }
    },
    async remove(key) {
      await cache.delete(url(key));
    },
    async list(prefix = "") {
      return (await cache.keys())
        .map((r) =>
          new URL(r.url).pathname
            .slice(1)
            .split("/")
            .map(decodeURIComponent)
            .join("/"),
        )
        .filter((k) => k.startsWith(prefix));
    },
  };
}
export async function openPackStore({
  navigatorRef = globalThis.navigator,
  cachesRef = globalThis.caches,
} = {}) {
  if (navigatorRef?.storage?.getDirectory)
    try {
      const root = await navigatorRef.storage.getDirectory();
      return await opfsStore(
        await root.getDirectoryHandle(PACK_CACHE_NAME, { create: true }),
      );
    } catch {
      /* Cache API is the alternative storage backend; never mirror writes. */
    }
  if (cachesRef?.open)
    try {
      return cacheStore(await cachesRef.open(PACK_CACHE_NAME));
    } catch {
      /* Surface storage unavailable below. */
    }
  fail("STORAGE_UNAVAILABLE", "OPFS and Cache API storage are unavailable.");
}
async function writeJSON(store, key, value) {
  await store.write(key, [encode(value)]);
}
async function readJSON(store, key) {
  const blob = await store.read(key);
  if (!blob) return null;
  if (blob.size > 1024 * 1024)
    fail("INVALID_CACHE", "Cached metadata is too large.");
  return JSON.parse(await blob.text());
}
const tokenValid = (token) =>
  typeof token === "string" && /^[a-zA-Z0-9-]{1,100}$/.test(token);
function collectFiles(input) {
  const entries = Array.from(input ?? []).map((e) => ({
    file: e.file ?? e,
    path: normalizePackPath(
      e.path || (e.file ?? e).webkitRelativePath || (e.file ?? e).name,
    ),
  }));
  if (!entries.length || entries.length > 2048)
    fail("INVALID_FOLDER", "Choose a nonempty folder of at most 2048 files.");
  const root = entries[0].path.split("/")[0],
    strip = entries.every(
      (e) => e.path.includes("/") && e.path.split("/")[0] === root,
    ),
    result = new Map();
  for (const e of entries) {
    const path = normalizePackPath(
      strip ? e.path.slice(root.length + 1) : e.path,
    );
    if (result.has(path))
      fail("DUPLICATE_PATH", `Duplicate selected file: ${path}`);
    result.set(path, e.file);
  }
  return result;
}
// One inventory lock protects commit pointers and shared content-addressed blobs.
// Only explicit injected stores may use realm-local serialization in tests.
// Production mutations require cross-tab exclusion through Web Locks.
let localInventoryTail = Promise.resolve();
export class PackLoader {
  constructor(options = {}) {
    this.options = options;
    this.busy = new Set();
    this.activeTokens = new Set();
  }
  store() {
    return (this.storePromise ??= Promise.resolve(
      this.options.store ??
        this.options.stores?.[0] ??
        openPackStore(this.options),
    ));
  }
  async stores() {
    if (this.storesPromise) return this.storesPromise;
    return (this.storesPromise = (async () => {
      if (this.options.stores) return this.options.stores;
      const primary = await this.store(),
        result = [primary];
      // Discover existing alternative-backend packs without mirroring artifacts.
      if (!this.options.store && primary.kind === "opfs") {
        const cachesRef = this.options.cachesRef ?? globalThis.caches;
        if (cachesRef?.open)
          try {
            result.push(cacheStore(await cachesRef.open(PACK_CACHE_NAME)));
          } catch {
            /* Existing OPFS remains usable. */
          }
      }
      return result;
    })());
  }
  async withLock(operation, signal) {
    const navigatorRef =
      "navigatorRef" in this.options
        ? this.options.navigatorRef
        : globalThis.navigator;
    const locks = navigatorRef?.locks;
    if (locks?.request)
      return locks.request(
        `${PACK_CACHE_NAME}:inventory`,
        { mode: "exclusive", ...(signal ? { signal } : {}) },
        () => {
          abort(signal);
          return operation();
        },
      );
    if (!this.options.store && !this.options.stores)
      fail(
        "WEB_LOCKS_UNAVAILABLE",
        "Weight storage changes require Web Locks to protect packs shared across tabs. Use a current browser on HTTPS or localhost.",
      );
    const before = localInventoryTail;
    let release;
    localInventoryTail = new Promise((resolve) => {
      release = resolve;
    });
    await before;
    try {
      abort(signal);
      return await operation();
    } finally {
      release();
    }
  }
  async records() {
    const result = [];
    for (const store of await this.stores())
      for (const key of await store.list("packs/"))
        try {
          const record = await readJSON(store, key);
          if (
            record &&
            tokenValid(record.token) &&
            record.manifest &&
            record.id &&
            Array.isArray(record.artifacts)
          )
            result.push({ record: { ...record, storage: store.kind }, store });
        } catch {
          /* Damaged metadata never becomes executable. */
        }
    return result.sort((a, b) => b.record.updatedAt - a.record.updatedAt);
  }
  async list() {
    const result = [],
      seen = new Set();
    for (const { record } of await this.records())
      if (!seen.has(record.id)) {
        result.push(record);
        seen.add(record.id);
      }
    return result;
  }
  async inspect(id) {
    if (id) packId(id);
    return (
      (await this.records()).find((entry) => !id || entry.record.id === id)
        ?.record ?? null
    );
  }
  async readArtifact(id, path) {
    const entry = (await this.records()).find(
      (value) => value.record.id === id,
    );
    path = normalizePackPath(path);
    const artifact = entry?.record.artifacts.find(
      (a) =>
        a.path === path ||
        a.id === path ||
        (a.artifactId === path && a.kind !== "external-data"),
    );
    if (!artifact)
      fail("MISSING_FILE", "Artifact is not in the committed pack.");
    const owner =
      (await this.stores()).find((store) => store.kind === artifact.storage) ??
      entry.store;
    const data = await owner.read(
      artifact.key ?? `data/${entry.record.token}/${artifact.path}`,
    );
    if (!data || data.size !== artifact.bytes)
      fail("MISSING_FILE", `Missing or damaged cached artifact: ${path}`);
    return data;
  }
  async removeTransaction(store, token) {
    if (!tokenValid(token)) return;
    for (const prefix of [`data/${token}/`, `staging/${token}/`]) {
      if (store.removeTree) await store.removeTree(prefix.slice(0, -1));
      else for (const key of await store.list(prefix)) await store.remove(key);
    }
    await store.remove(`transactions/${token}.json`);
  }
  async garbageCollect(store) {
    const keep = new Set();
    for (const { record, store: owner } of await this.records())
      for (const artifact of record.artifacts)
        if (
          (artifact.storage ?? owner.kind) === store.kind &&
          artifact.key?.startsWith("blobs/")
        )
          keep.add(artifact.key);
    for (const key of await store.list("blobs/"))
      if (!keep.has(key)) await store.remove(key);
  }
  async remove(id) {
    packId(id);
    return this.withLock(async () => {
      let removed = false;
      for (const { record, store } of await this.records())
        if (record.id === id) {
          await store.remove(`packs/${id}.json`);
          await this.removeTransaction(store, record.token);
          removed = true;
        }
      for (const store of await this.stores()) await this.garbageCollect(store);
      return removed;
    });
  }
  async clear() {
    return this.withLock(async () => {
      for (const store of await this.stores())
        for (const prefix of [
          "packs/",
          "data/",
          "staging/",
          "blobs/",
          "transactions/",
        ])
          for (const key of await store.list(prefix)) await store.remove(key);
    });
  }
  async cleanupUnlocked({ olderThanMs = 86_400_000 } = {}) {
    const entries = await this.records(),
      keep = new Set(entries.map((entry) => entry.record.token));
    for (const store of await this.stores()) {
      for (const key of await store.list("transactions/")) {
        const token = key.slice(13).replace(/\.json$/, "");
        if (
          !tokenValid(token) ||
          keep.has(token) ||
          this.activeTokens.has(token)
        )
          continue;
        let marker;
        try {
          marker = await readJSON(store, key);
        } catch {
          marker = null;
        }
        if (Date.now() - (marker?.createdAt ?? 0) >= Math.max(0, olderThanMs)) {
          await this.removeTransaction(store, token);
          // A failed v2 writer may have left a partial, uncommitted blob.
          for (const blob of marker?.newKeys ?? [])
            if (
              typeof blob === "string" &&
              /^blobs\/[a-f0-9]{64}$/.test(blob) &&
              !entries.some((entry) =>
                entry.record.artifacts.some(
                  (a) =>
                    a.key === blob &&
                    (a.storage ?? entry.store.kind) === store.kind,
                ),
              )
            )
              await store.remove(blob);
        }
      }
      // Legacy staging folders had no content-addressed keys. Detect orphaned
      // directories even if the marker write was interrupted.
      const tokens = new Set(
        [
          ...(await store.list("staging/")),
          ...((await store.listDirectories?.("staging")) ?? []),
        ].map((key) => key.split("/")[1]),
      );
      for (const token of tokens)
        if (
          tokenValid(token) &&
          !keep.has(token) &&
          !this.activeTokens.has(token) &&
          !(await store.read(`transactions/${token}.json`))
        )
          await this.removeTransaction(store, token);
    }
  }
  async cleanupInterrupted(options) {
    return this.withLock(() => this.cleanupUnlocked(options));
  }
  async importFolder(input, { signal, onProgress } = {}) {
    abort(signal);
    const local = collectFiles(input),
      manifestFile = local.get(PACK_MANIFEST_NAME);
    if (!manifestFile)
      fail("MISSING_MANIFEST", `Folder must contain ${PACK_MANIFEST_NAME}.`);
    if (manifestFile.size > 256 * 1024)
      fail("INVALID_MANIFEST", "Manifest exceeds 256 KiB.");
    let raw;
    try {
      raw = JSON.parse(await manifestFile.text());
    } catch {
      fail("INVALID_MANIFEST", "Pack manifest is not valid JSON.");
    }
    abort(signal);
    const validation = validatePackManifest(raw, {
      availablePaths: new Set(local.keys()),
    });
    for (const a of validation.files)
      if (a.bytes !== null && local.get(a.path).size !== a.bytes)
        fail("SIZE_MISMATCH", `Byte size does not match: ${a.path}`);
    const known = new Set([
        PACK_MANIFEST_NAME,
        ...validation.files.map((f) => f.path),
      ]),
      ignored = [...local.keys()].filter((path) => !known.has(path));
    if (ignored.length)
      validation.warnings.push(`Ignored ${ignored.length} unlisted files.`);
    const sizes = new Map(
        validation.files.map((file) => [
          file.sha256 ?? file.path,
          local.get(file.path).size,
        ]),
      ),
      totalBytes = [...sizes.values()].reduce((n, size) => n + size, 0);
    return this.persist(validation, (a) => local.get(a.path), {
      signal,
      onProgress,
      totalBytes,
      source: "local-folder",
    });
  }
  async download(raw, { signal, onProgress } = {}) {
    abort(signal);
    if (this.options.allowNetwork !== true)
      fail(
        "NETWORK_DISABLED",
        "Weight downloads require an explicit user action.",
      );
    const validation = validatePackManifest(raw),
      allowed = new Set(
        this.options.allowedDownloadHosts ?? DEFAULT_DOWNLOAD_HOSTS,
      );
    if (!validation.metadataComplete)
      fail(
        "UNVERIFIED_PACK",
        "Public downloads require immutable revisions, sizes, and checksums.",
      );
    for (const file of validation.files)
      if (!file.url || !allowed.has(new URL(file.url).host))
        fail(
          "HOST_NOT_ALLOWED",
          `Explicit allowlisted HTTPS URL required: ${file.path}`,
        );
    const fetcher = this.options.fetchImpl ?? globalThis.fetch;
    const finalHosts = new Set([
      ...DEFAULT_REDIRECT_HOSTS,
      ...allowed,
      ...(this.options.allowedRedirectHosts ?? []),
    ]);
    return this.persist(
      validation,
      async (artifact) => {
        const response = await fetcher(artifact.url, {
          signal,
          mode: "cors",
          credentials: "omit",
          redirect: "follow",
          cache: "no-store",
        });
        let final;
        try {
          final = new URL(
            response.url || (response.redirected ? "" : artifact.url),
          );
        } catch {
          fail("HOST_NOT_ALLOWED", "Download has no verifiable final URL.");
        }
        if (
          final.protocol !== "https:" ||
          final.username ||
          final.password ||
          !finalHosts.has(final.host)
        )
          fail(
            "HOST_NOT_ALLOWED",
            `Unapproved final download host: ${final.host}`,
          );
        if (!response.ok || !response.body)
          fail(
            "FETCH_FAILED",
            `Weight request failed (${response.status}): ${artifact.path}`,
          );
        const bytes = response.headers?.get("content-length");
        if (
          bytes !== null &&
          bytes !== undefined &&
          /^\d+$/.test(bytes) &&
          artifact.bytes !== null &&
          Number(bytes) !== artifact.bytes
        )
          fail(
            "SIZE_MISMATCH",
            `Server byte size does not match: ${artifact.path}`,
          );
        return response.body;
      },
      {
        signal,
        onProgress,
        totalBytes: validation.totalBytes,
        source: "public-host",
      },
    );
  }
  async persist(validation, sourceFor, options) {
    const id = validation.manifest.id;
    if (this.busy.has(id))
      fail("PACK_BUSY", "This pack is already being imported.");
    this.busy.add(id);
    try {
      return await this.withLock(
        () => this.transaction(validation, sourceFor, options),
        options.signal,
      );
    } finally {
      this.busy.delete(id);
    }
  }
  async committedBlobs() {
    const stores = await this.stores(),
      result = new Map();
    for (const { record, store } of await this.records())
      for (const artifact of record.artifacts) {
        if (
          !artifact.verified ||
          !artifact.key ||
          artifact.key !== `blobs/${artifact.sha256}`
        )
          continue;
        const owner = stores.find(
          (candidate) => candidate.kind === (artifact.storage ?? store.kind),
        );
        if (owner && !result.has(artifact.sha256)) {
          const blob = await owner.read(artifact.key);
          if (blob?.size === artifact.bytes)
            result.set(artifact.sha256, {
              store: owner,
              bytes: artifact.bytes,
            });
        }
      }
    return result;
  }
  async checkHeadroom(available, validation, totalBytes) {
    const navigatorRef =
      "navigatorRef" in this.options
        ? this.options.navigatorRef
        : globalThis.navigator;
    const estimate = navigatorRef?.storage?.estimate?.bind(
      navigatorRef.storage,
    );
    if (!estimate) return;
    let bytes = totalBytes;
    if (validation.manifest.version === 2) {
      bytes = 0;
      for (const descriptor of new Map(
        validation.files.map((file) => [file.sha256, file]),
      ).values())
        if (!available.has(descriptor.sha256)) bytes += descriptor.bytes;
    }
    const { quota, usage } = await estimate();
    const required = bytes + (this.options.headroomBytes ?? 65536);
    if (
      Number.isFinite(quota) &&
      Number.isFinite(usage) &&
      quota - usage < required
    )
      fail(
        "INSUFFICIENT_HEADROOM",
        `Replacement needs ${required} additional bytes while retaining the previous pack; ${Math.max(0, quota - usage)} available.`,
      );
  }
  async transaction(
    validation,
    sourceFor,
    { signal, onProgress, totalBytes, source },
  ) {
    await this.cleanupUnlocked();
    abort(signal);
    const id = validation.manifest.id,
      previousEntry = (await this.records()).find(
        (entry) => entry.record.id === id,
      ),
      previous = previousEntry?.record,
      store = previousEntry?.store ?? (await this.store());
    const available = await this.committedBlobs();
    await this.checkHeadroom(available, validation, totalBytes);
    const token =
        globalThis.crypto?.randomUUID?.() ??
        `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`,
      createdAt = Date.now(),
      marker = { id, createdAt, newKeys: [] };
    this.activeTokens.add(token);
    let committed = false,
      loadedBytes = 0,
      completedArtifacts = 0;
    const artifacts = [],
      isV2 = validation.manifest.version === 2;
    const report = (event) => {
      try {
        onProgress?.({
          loadedBytes,
          totalBytes,
          completedArtifacts,
          totalArtifacts: validation.files.length,
          storage: store.kind,
          ...event,
        });
      } catch {
        /* Observers cannot break commits. */
      }
    };
    try {
      await writeJSON(store, `transactions/${token}.json`, marker);
      for (const descriptor of validation.files) {
        abort(signal);
        const key = isV2
          ? `blobs/${descriptor.sha256}`
          : `data/${token}/${descriptor.path}`;
        const existing = isV2 ? available.get(descriptor.sha256) : null;
        const blobOwner = existing?.store ?? store;
        let artifactLoadedBytes = 0,
          sha256 = descriptor.sha256;
        if (existing) {
          if (existing.bytes !== descriptor.bytes)
            fail(
              "INVALID_CACHE",
              `Cached artifact has an invalid size: ${descriptor.path}`,
            );
          report({
            phase: "reusing",
            artifact: descriptor.path,
            artifactLoadedBytes: 0,
            artifactTotalBytes: descriptor.bytes,
          });
        } else {
          if (isV2) {
            marker.newKeys.push(key);
            await writeJSON(store, `transactions/${token}.json`, marker);
          }
          const input = await sourceFor(descriptor),
            hash = new Sha256();
          let yieldBytes = 0;
          async function* observed() {
            for await (const chunk of chunksOf(input, signal)) {
              artifactLoadedBytes += chunk.byteLength;
              loadedBytes += chunk.byteLength;
              if (
                descriptor.bytes !== null &&
                artifactLoadedBytes > descriptor.bytes
              )
                fail(
                  "SIZE_MISMATCH",
                  `Artifact exceeds declared size: ${descriptor.path}`,
                );
              hash.update(chunk);
              report({
                phase: "storing",
                artifact: descriptor.path,
                artifactLoadedBytes,
                artifactTotalBytes: descriptor.bytes,
              });
              yield chunk;
              yieldBytes += chunk.byteLength;
              if (yieldBytes >= 4 * 1024 * 1024) {
                yieldBytes = 0;
                await new Promise((resolve) => setTimeout(resolve, 0));
              }
            }
          }
          await store.write(key, observed());
          abort(signal);
          if (
            descriptor.bytes !== null &&
            artifactLoadedBytes !== descriptor.bytes
          )
            fail(
              "SIZE_MISMATCH",
              `Byte size does not match: ${descriptor.path}`,
            );
          sha256 = hash.digestHex();
          if (descriptor.sha256 !== null && sha256 !== descriptor.sha256)
            fail("HASH_MISMATCH", `SHA-256 does not match: ${descriptor.path}`);
          if (isV2)
            available.set(sha256, { store, bytes: artifactLoadedBytes });
        }
        artifacts.push({
          id: descriptor.artifactId,
          artifactId: descriptor.artifactId,
          path: descriptor.path,
          role: descriptor.role,
          kind: descriptor.kind,
          bytes: descriptor.bytes ?? artifactLoadedBytes,
          sha256,
          verified: descriptor.bytes !== null && descriptor.sha256 !== null,
          ...(isV2
            ? { key, source: descriptor.source, storage: blobOwner.kind }
            : {}),
        });
        completedArtifacts++;
      }
      abort(signal);
      const record = {
        version: validation.manifest.version,
        id,
        token,
        manifest: validation.manifest,
        artifacts,
        verified: validation.metadataComplete,
        status: isV2
          ? "integrity-verified"
          : validation.metadataComplete
            ? "legacy-integrity-verified"
            : "unverified",
        executionReady: isV2 && validation.metadataComplete,
        contractValidated: false,
        profiles: isV2 ? Object.keys(validation.manifest.profiles) : [],
        storage: store.kind,
        source,
        bytes: [
          ...new Map(artifacts.map((a) => [a.key ?? a.path, a.bytes])).values(),
        ].reduce((n, size) => n + size, 0),
        createdAt: previous?.createdAt ?? createdAt,
        updatedAt: Date.now(),
        warnings: [
          ...validation.warnings,
          ...(!isV2
            ? [
                "Legacy v1 imports require v2 provenance and contract revalidation before neural execution.",
              ]
            : []),
        ],
      };
      await writeJSON(store, `packs/${id}.json`, record);
      committed = true;
      await store.remove(`transactions/${token}.json`);
      if (previous?.token && previous.token !== token)
        await this.removeTransaction(store, previous.token).catch(() => {});
      for (const backend of await this.stores())
        await this.garbageCollect(backend).catch(() => {});
      report({ phase: "complete" });
      return record;
    } catch (error) {
      if (!committed) {
        await this.removeTransaction(store, token).catch(() => {});
        for (const key of marker.newKeys)
          await store.remove(key).catch(() => {});
      }
      if (error.name === "QuotaExceededError")
        throw new PackLoaderError(
          "QUOTA_EXCEEDED",
          "Not enough local storage. Free space and retry.",
          error,
        );
      throw error;
    } finally {
      this.activeTokens.delete(token);
    }
  }
}
export async function pickLocalFolder({
  input,
  picker = globalThis.showDirectoryPicker?.bind(globalThis),
} = {}) {
  if (picker)
    try {
      const root = await picker({ mode: "read" }),
        files = [];
      async function visit(dir, prefix) {
        for await (const [name, h] of dir.entries()) {
          const path = prefix + name;
          if (h.kind === "directory") await visit(h, path + "/");
          else files.push({ path, file: await h.getFile() });
          if (files.length > 2048)
            fail("INVALID_FOLDER", "Folder has too many files.");
        }
      }
      await visit(root, root.name + "/");
      return files;
    } catch (e) {
      if (e.name === "AbortError" || !input) throw e;
    }
  if (!input?.click)
    fail("PICKER_UNAVAILABLE", "Use a browser supporting folder upload.");
  input.value = "";
  input.multiple = true;
  input.setAttribute("webkitdirectory", "");
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      input.removeEventListener("change", change);
      input.removeEventListener("cancel", cancel);
    };
    const change = () => {
      cleanup();
      resolve(Array.from(input.files ?? []));
    };
    const cancel = () => {
      cleanup();
      reject(new DOMException("Folder selection cancelled.", "AbortError"));
    };
    input.addEventListener("change", change, { once: true });
    input.addEventListener("cancel", cancel, { once: true });
    input.click();
  });
}
