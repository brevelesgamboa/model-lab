import {
  PROFILE,
  validateCheckpoint,
} from "../models/neural-growth/reference.js";
import { deepClone } from "./utils.js";

export const NCA_TRAINER_DB_NAME = "latent-field-nca-trainer-v1";
export const NCA_TRAINER_STORE_NAME = "checkpoints";
const DB_VERSION = 1;
const MAX_IMPORT_BYTES = 2 * 1024 * 1024;

function imageDataUrl(value) {
  return typeof value === "string" && value.startsWith("data:image/")
    ? value
    : "";
}

function serializeCheckpoint(input) {
  const validated = validateCheckpoint(input);
  const serialized = {
    format: PROFILE,
    id: validated.id,
    name: validated.name,
    startup: {
      seedState: validated.startup.seedState,
      noiseStd: validated.startup.noiseStd,
      seed: validated.startup.seed,
      gridSize: validated.startup.gridSize,
      previewSteps: validated.startup.previewSteps,
    },
    layers: validated.layers.map((layer) => ({
      shape: [...layer.shape],
      scale: layer.scale,
      weights: Array.from(layer.weights),
    })),
  };
  if (
    input?.source &&
    typeof input.source === "object" &&
    !Array.isArray(input.source)
  ) {
    serialized.source = deepClone(input.source);
  }
  return serialized;
}

function normalizeRecord(input) {
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    throw new Error("Checkpoint record must be an object.");
  }
  const rawCheckpoint =
    input.checkpoint && typeof input.checkpoint === "object"
      ? input.checkpoint
      : input;
  const checkpoint = serializeCheckpoint(rawCheckpoint);
  const id = String(input.id || checkpoint.id).trim();
  if (!/^[a-z0-9_-]{1,64}$/.test(id)) {
    throw new Error("Invalid checkpoint storage identifier.");
  }
  const name = String(input.name || checkpoint.name).trim();
  if (!name || name.length > 80) {
    throw new Error("Invalid checkpoint name.");
  }
  checkpoint.name = name;
  const now = new Date().toISOString();
  const gridSize = Number(input.gridSize);
  const step = Number(input.step);
  const loss = Number(input.loss);
  return {
    id,
    name,
    createdAt:
      typeof input.createdAt === "string" && input.createdAt
        ? input.createdAt
        : now,
    updatedAt: now,
    previewThumbnailDataUrl: imageDataUrl(input.previewThumbnailDataUrl),
    thumbnailDataUrl:
      imageDataUrl(input.thumbnailDataUrl) || imageDataUrl(input.thumbnail),
    // Retain the original reference-thumbnail field for existing consumers.
    thumbnail:
      imageDataUrl(input.thumbnailDataUrl) || imageDataUrl(input.thumbnail),
    engine:
      typeof input.engine === "string" && input.engine.trim()
        ? input.engine.trim().slice(0, 64)
        : "imported",
    gridSize:
      Number.isInteger(gridSize) && gridSize > 0
        ? gridSize
        : checkpoint.startup.gridSize,
    step: Number.isInteger(step) && step >= 0 ? step : null,
    loss: Number.isFinite(loss) ? loss : null,
    checkpoint,
  };
}

function sortRecords(records) {
  return [...records].sort((a, b) =>
    String(b.updatedAt || b.createdAt || "").localeCompare(
      String(a.updatedAt || a.createdAt || ""),
    ),
  );
}

/**
 * Parses and strictly validates a Texture NCA checkpoint JSON string against
 * the `latent-field-texture-nca-v1` schema and `[49, 96]` / `[97, 12]` layers.
 */
export function importCheckpointJson(text) {
  if (typeof text !== "string" || !text.trim()) {
    throw new Error("Checkpoint JSON is empty.");
  }
  if (text.length > MAX_IMPORT_BYTES) {
    throw new Error("Checkpoint JSON exceeds the 2 MB import limit.");
  }
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    throw new Error(
      `Invalid checkpoint JSON: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Checkpoint JSON must contain an object.");
  }
  return serializeCheckpoint(parsed);
}

/**
 * Serializes a checkpoint record or checkpoint object into canonical
 * `latent-field-texture-nca-v1` JSON.
 */
export function exportCheckpointJson(record) {
  const raw =
    record && typeof record === "object" && record.checkpoint
      ? { ...record.checkpoint, name: record.name || record.checkpoint.name }
      : record;
  return JSON.stringify(serializeCheckpoint(raw));
}

/**
 * Creates an IndexedDB-backed Texture NCA checkpoint store with automatic
 * in-memory fallback when IndexedDB is unavailable or restricted.
 */
export function createNcaTrainerStore({
  dbName = NCA_TRAINER_DB_NAME,
  storeName = NCA_TRAINER_STORE_NAME,
  indexedDB: indexedDbOverride,
} = {}) {
  const memory = new Map();
  let forceMemory = false;

  function resolveIndexedDb() {
    if (forceMemory) return null;
    if (indexedDbOverride !== undefined) return indexedDbOverride;
    return globalThis.indexedDB || null;
  }

  function openDatabase() {
    const idb = resolveIndexedDb();
    if (!idb) return Promise.reject(new Error("IndexedDB is unavailable."));
    return new Promise((resolve, reject) => {
      let request;
      try {
        request = idb.open(dbName, DB_VERSION);
      } catch (error) {
        reject(error);
        return;
      }
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(storeName)) {
          db.createObjectStore(storeName, { keyPath: "id" });
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () =>
        reject(request.error || new Error("Could not open checkpoint store."));
      request.onblocked = () =>
        reject(new Error("Checkpoint store is blocked in another tab."));
    });
  }

  async function withStore(mode, operation, fallback) {
    let database;
    try {
      database = await openDatabase();
    } catch {
      forceMemory = true;
      return fallback();
    }
    try {
      return await new Promise((resolve, reject) => {
        const transaction = database.transaction(storeName, mode);
        const store = transaction.objectStore(storeName);
        let result;
        let hasCustomResult = false;
        const request = operation(store, (value) => {
          result = value;
          hasCustomResult = true;
        });
        transaction.oncomplete = () =>
          resolve(hasCustomResult ? result : request?.result);
        transaction.onerror = transaction.onabort = () =>
          reject(
            transaction.error ||
              request?.error ||
              new Error("Checkpoint store transaction failed."),
          );
      });
    } catch {
      forceMemory = true;
      return fallback();
    } finally {
      database.close();
    }
  }

  async function listCheckpoints() {
    const raw = await withStore(
      "readonly",
      (store) => store.getAll(),
      () => Array.from(memory.values()),
    );
    const valid = [];
    for (const entry of Array.isArray(raw) ? raw : []) {
      try {
        valid.push(normalizeRecord(entry));
      } catch {
        // Skip corrupt stored records rather than failing the full listing.
      }
    }
    return sortRecords(valid);
  }

  async function saveCheckpoint(record) {
    const normalized = normalizeRecord(record);
    memory.set(normalized.id, deepClone(normalized));
    await withStore(
      "readwrite",
      (store) => store.put(deepClone(normalized)),
      () => normalized,
    );
    return deepClone(normalized);
  }

  async function getCheckpoint(id) {
    const key = String(id || "");
    if (!key) return null;
    const raw = await withStore(
      "readonly",
      (store) => store.get(key),
      () => memory.get(key) || null,
    );
    if (!raw) return null;
    try {
      return normalizeRecord(raw);
    } catch {
      return null;
    }
  }

  async function deleteCheckpoint(id) {
    const key = String(id || "");
    if (!key) return false;
    const existedInMemory = memory.delete(key);
    return withStore(
      "readwrite",
      (store, setResult) => {
        const check = store.get(key);
        check.onsuccess = () => {
          const found = Boolean(check.result);
          if (found) store.delete(key);
          setResult(found);
        };
        return check;
      },
      () => existedInMemory,
    );
  }

  async function clearCheckpoints() {
    memory.clear();
    await withStore(
      "readwrite",
      (store) => store.clear(),
      () => undefined,
    );
  }

  return Object.freeze({
    listCheckpoints,
    saveCheckpoint,
    getCheckpoint,
    deleteCheckpoint,
    clearCheckpoints,
    exportCheckpointJson,
    importCheckpointJson,
    isUsingMemoryFallback: () => forceMemory || !resolveIndexedDb(),
  });
}

export const NcaTrainerStore = createNcaTrainerStore();

export const listCheckpoints = () => NcaTrainerStore.listCheckpoints();
export const saveCheckpoint = (record) =>
  NcaTrainerStore.saveCheckpoint(record);
export const getCheckpoint = (id) => NcaTrainerStore.getCheckpoint(id);
export const deleteCheckpoint = (id) => NcaTrainerStore.deleteCheckpoint(id);
export const clearCheckpoints = () => NcaTrainerStore.clearCheckpoints();
