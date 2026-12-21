import { Sha256 } from "./sha256.js";
export const PACK_VERSION = 1;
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
export function validatePackManifest(raw, { availablePaths } = {}) {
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
export class PackLoader {
  constructor(options = {}) {
    this.options = options;
    this.busy = new Set();
    this.activeTokens = new Set();
  }
  store() {
    return (this.storePromise ??= Promise.resolve(
      this.options.store ?? openPackStore(this.options),
    ));
  }
  async list() {
    const store = await this.store(),
      result = [];
    for (const key of await store.list("packs/"))
      try {
        const r = await readJSON(store, key);
        if (r && tokenValid(r.token) && r.manifest && r.id) result.push(r);
      } catch {
        /* Invalid metadata is never exposed as a pack. */
      }
    return result.sort((a, b) => b.updatedAt - a.updatedAt);
  }
  async inspect(id) {
    if (!id) return (await this.list())[0] ?? null;
    const r = await readJSON(await this.store(), `packs/${packId(id)}.json`);
    return r && tokenValid(r.token) ? r : null;
  }
  async readArtifact(id, path) {
    const r = await this.inspect(id);
    path = normalizePackPath(path);
    if (!r || !r.artifacts.some((a) => a.path === path))
      fail("MISSING_FILE", "Artifact is not in the committed pack.");
    const data = await (await this.store()).read(`data/${r.token}/${path}`);
    if (!data) fail("MISSING_FILE", `Missing cached artifact: ${path}`);
    return data;
  }
  async removeTransaction(store, token) {
    if (!tokenValid(token)) return;
    for (const key of await store.list(`data/${token}/`))
      await store.remove(key);
    await store.remove(`transactions/${token}.json`);
  }
  async remove(id) {
    if (this.busy.has(id)) fail("PACK_BUSY", "A pack import is active.");
    const store = await this.store(),
      record = await this.inspect(id);
    if (!record) return false;
    await store.remove(`packs/${packId(id)}.json`);
    await this.removeTransaction(store, record.token);
    return true;
  }
  async cleanupInterrupted({ olderThanMs = 86_400_000 } = {}) {
    const store = await this.store(),
      keep = new Set((await this.list()).map((r) => r.token));
    for (const key of await store.list("transactions/")) {
      const token = key.slice(13).replace(/\.json$/, "");
      if (!tokenValid(token) || keep.has(token) || this.activeTokens.has(token))
        continue;
      let marker;
      try {
        marker = await readJSON(store, key);
      } catch {
        marker = null;
      }
      if (Date.now() - (marker?.createdAt ?? 0) >= Math.max(0, olderThanMs))
        await this.removeTransaction(store, token);
    }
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
      ignored = [...local.keys()].filter((p) => !known.has(p));
    if (ignored.length)
      validation.warnings.push(`Ignored ${ignored.length} unlisted files.`);
    const totalBytes = validation.files.reduce(
      (s, f) => s + local.get(f.path).size,
      0,
    );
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
        "Weight downloads are disabled in this milestone.",
      );
    const validation = validatePackManifest(raw),
      allowed = new Set(this.options.allowedDownloadHosts ?? []);
    if (!validation.metadataComplete)
      fail(
        "UNVERIFIED_PACK",
        "Public downloads require immutable revisions, sizes, and checksums.",
      );
    for (const f of validation.files)
      if (!f.url || !allowed.has(new URL(f.url).host))
        fail(
          "HOST_NOT_ALLOWED",
          `Explicit allowlisted HTTPS URL required: ${f.path}`,
        );
    const fetcher = this.options.fetchImpl ?? globalThis.fetch;
    return this.persist(
      validation,
      async (a) => {
        const r = await fetcher(a.url, {
          signal,
          mode: "cors",
          credentials: "omit",
          redirect: "error",
          cache: "no-store",
        });
        if (!r.ok || !r.body)
          fail(
            "FETCH_FAILED",
            `Weight request failed (${r.status}): ${a.path}`,
          );
        return r.body;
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
      const locks =
        this.options.navigatorRef?.locks ?? globalThis.navigator?.locks;
      return locks?.request
        ? await locks.request(
            `${PACK_CACHE_NAME}:${id}`,
            {
              mode: "exclusive",
              ...(options.signal ? { signal: options.signal } : {}),
            },
            () => this.transaction(validation, sourceFor, options),
          )
        : await this.transaction(validation, sourceFor, options);
    } finally {
      this.busy.delete(id);
    }
  }
  async transaction(
    validation,
    sourceFor,
    { signal, onProgress, totalBytes, source },
  ) {
    const store = await this.store();
    await this.cleanupInterrupted();
    abort(signal);
    const id = validation.manifest.id,
      previous = await this.inspect(id),
      token =
        globalThis.crypto?.randomUUID?.() ??
        `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    this.activeTokens.add(token);
    let committed = false,
      loadedBytes = 0,
      completedArtifacts = 0;
    const artifacts = [],
      createdAt = Date.now();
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
      await writeJSON(store, `transactions/${token}.json`, { id, createdAt });
      for (const descriptor of validation.files) {
        abort(signal);
        const input = await sourceFor(descriptor),
          hash = new Sha256();
        let artifactLoadedBytes = 0,
          yieldBytes = 0;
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
              await new Promise((r) => setTimeout(r, 0));
            }
          }
        }
        await store.write(`data/${token}/${descriptor.path}`, observed());
        abort(signal);
        if (
          descriptor.bytes !== null &&
          artifactLoadedBytes !== descriptor.bytes
        )
          fail("SIZE_MISMATCH", `Byte size does not match: ${descriptor.path}`);
        const sha256 = hash.digestHex();
        if (descriptor.sha256 !== null && sha256 !== descriptor.sha256)
          fail("HASH_MISMATCH", `SHA-256 does not match: ${descriptor.path}`);
        artifacts.push({
          path: descriptor.path,
          role: descriptor.role,
          kind: descriptor.kind,
          bytes: artifactLoadedBytes,
          sha256,
          verified: descriptor.bytes !== null && descriptor.sha256 !== null,
        });
        completedArtifacts++;
      }
      abort(signal);
      const record = {
        version: 1,
        id,
        token,
        manifest: validation.manifest,
        artifacts,
        verified: validation.metadataComplete,
        status: validation.metadataComplete
          ? "integrity-verified"
          : "unverified",
        executionReady: false,
        storage: store.kind,
        source,
        bytes: loadedBytes,
        createdAt: previous?.createdAt ?? createdAt,
        updatedAt: Date.now(),
        warnings: validation.warnings,
      };
      await writeJSON(store, `packs/${id}.json`, record);
      committed = true;
      if (previous?.token && previous.token !== token)
        await this.removeTransaction(store, previous.token).catch(() => {});
      report({ phase: "complete" });
      return record;
    } catch (error) {
      if (!committed)
        await this.removeTransaction(store, token).catch(() => {});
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
