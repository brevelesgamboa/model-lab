import test from "node:test";
import assert from "node:assert/strict";
import {
  NCA_TRAINER_DB_NAME,
  NCA_TRAINER_STORE_NAME,
  createNcaTrainerStore,
  exportCheckpointJson,
  importCheckpointJson,
} from "../../assets/js/core/nca-trainer-store.js";

function validCheckpoint(overrides = {}) {
  return {
    format: "latent-field-texture-nca-v1",
    id: "custom-moss-01",
    name: "Custom Moss",
    startup: {
      seedState: "zeros",
      noiseStd: 0,
      seed: 7,
      gridSize: 64,
      previewSteps: 96,
    },
    layers: [
      {
        shape: [49, 96],
        scale: 1.5,
        weights: Array.from({ length: 49 * 96 }, (_, i) => (i * 7) % 256),
      },
      {
        shape: [97, 12],
        scale: 2.0,
        weights: Array.from({ length: 97 * 12 }, (_, i) => (i * 11) % 256),
      },
    ],
    ...overrides,
  };
}

function createFakeIndexedDb(seedRecords = []) {
  const databases = new Map();
  let openedName = null;
  let openedStore = null;

  function makeRequest(executor) {
    const request = {
      result: undefined,
      error: null,
      onupgradeneeded: null,
      onsuccess: null,
      onerror: null,
      onblocked: null,
    };
    queueMicrotask(() => executor(request));
    return request;
  }

  const fakeIndexedDB = {
    open(name) {
      openedName = name;
      return makeRequest((request) => {
        let storeMap = databases.get(name);
        const isNew = !storeMap;
        if (!storeMap) {
          storeMap = new Map(seedRecords.map((entry) => [entry.id, structuredClone(entry)]));
          databases.set(name, storeMap);
        }
        const db = {
          objectStoreNames: {
            contains: (storeName) => !isNew && storeName === openedStore,
          },
          createObjectStore(storeName) {
            openedStore = storeName;
            return {};
          },
          close() {},
          transaction(storeName) {
            openedStore = storeName;
            const tx = {
              error: null,
              oncomplete: null,
              onerror: null,
              onabort: null,
              objectStore() {
                return {
                  getAll() {
                    return makeRequest((req) => {
                      req.result = Array.from(storeMap.values());
                      req.onsuccess?.();
                      tx.oncomplete?.();
                    });
                  },
                  get(key) {
                    return makeRequest((req) => {
                      req.result = storeMap.get(key) ?? undefined;
                      req.onsuccess?.();
                      queueMicrotask(() => tx.oncomplete?.());
                    });
                  },
                  put(value) {
                    return makeRequest((req) => {
                      storeMap.set(value.id, structuredClone(value));
                      req.result = value.id;
                      req.onsuccess?.();
                      tx.oncomplete?.();
                    });
                  },
                  delete(key) {
                    return makeRequest((req) => {
                      storeMap.delete(key);
                      req.result = undefined;
                      req.onsuccess?.();
                    });
                  },
                  clear() {
                    return makeRequest((req) => {
                      storeMap.clear();
                      req.result = undefined;
                      req.onsuccess?.();
                      tx.oncomplete?.();
                    });
                  },
                };
              },
            };
            return tx;
          },
        };
        request.result = db;
        if (isNew) request.onupgradeneeded?.();
        request.onsuccess?.();
      });
    },
  };

  return {
    fakeIndexedDB,
    getOpenedName: () => openedName,
    getOpenedStore: () => openedStore,
  };
}

test("NCA trainer store supports CRUD with in-memory fallback when IndexedDB is unavailable", async () => {
  const store = createNcaTrainerStore({ indexedDB: null });
  assert.equal(store.isUsingMemoryFallback(), true);
  assert.deepEqual(await store.listCheckpoints(), []);

  const first = await store.saveCheckpoint({
    id: "moss-a",
    name: "Moss A",
    thumbnail: "data:image/png;base64,AA==",
    engine: "pyramid-patch-ot",
    gridSize: 64,
    checkpoint: validCheckpoint({ id: "moss-a", name: "Moss A" }),
  });
  await new Promise((resolve) => setTimeout(resolve, 4));
  const second = await store.saveCheckpoint({
    id: "brick-b",
    name: "Brick B",
    engine: "fast-random-gram",
    gridSize: 48,
    checkpoint: validCheckpoint({ id: "brick-b", name: "Brick B" }),
  });

  const listed = await store.listCheckpoints();
  assert.equal(listed.length, 2);
  assert.equal(listed[0].id, second.id);
  assert.equal(listed[1].id, first.id);

  const fetched = await store.getCheckpoint("moss-a");
  assert.equal(fetched.name, "Moss A");
  assert.equal(fetched.thumbnail, "data:image/png;base64,AA==");
  assert.deepEqual(fetched.checkpoint.layers[0].shape, [49, 96]);
  assert.deepEqual(fetched.checkpoint.layers[1].shape, [97, 12]);
  assert.equal(await store.getCheckpoint("missing"), null);

  assert.equal(await store.deleteCheckpoint("moss-a"), true);
  assert.equal(await store.deleteCheckpoint("moss-a"), false);
  const remaining = await store.listCheckpoints();
  assert.deepEqual(
    remaining.map((entry) => entry.id),
    ["brick-b"],
  );
});

test("NCA trainer store persists to IndexedDB database and falls back cleanly on open error", async () => {
  const { fakeIndexedDB, getOpenedName, getOpenedStore } = createFakeIndexedDb();
  const idbStore = createNcaTrainerStore({ indexedDB: fakeIndexedDB });
  assert.equal(idbStore.isUsingMemoryFallback(), false);

  await idbStore.saveCheckpoint(validCheckpoint());
  assert.equal(getOpenedName(), NCA_TRAINER_DB_NAME);
  assert.equal(getOpenedStore(), NCA_TRAINER_STORE_NAME);

  const items = await idbStore.listCheckpoints();
  assert.equal(items.length, 1);
  assert.equal(items[0].id, "custom-moss-01");
  assert.equal(await idbStore.deleteCheckpoint("custom-moss-01"), true);
  assert.deepEqual(await idbStore.listCheckpoints(), []);

  const failingStore = createNcaTrainerStore({
    indexedDB: {
      open() {
        throw new Error("SecurityError: IndexedDB denied");
      },
    },
  });
  await failingStore.saveCheckpoint(validCheckpoint({ id: "fallback-1" }));
  assert.equal(failingStore.isUsingMemoryFallback(), true);
  assert.equal((await failingStore.listCheckpoints()).length, 1);
});

test("exportCheckpointJson and importCheckpointJson round-trip valid checkpoints", () => {
  const checkpoint = validCheckpoint();
  const json = exportCheckpointJson({
    id: checkpoint.id,
    name: "Renamed Moss",
    checkpoint,
  });
  const imported = importCheckpointJson(json);
  assert.equal(imported.format, "latent-field-texture-nca-v1");
  assert.equal(imported.id, "custom-moss-01");
  assert.equal(imported.name, "Renamed Moss");
  assert.deepEqual(imported.layers[0].shape, [49, 96]);
  assert.deepEqual(imported.layers[1].shape, [97, 12]);
  assert.equal(imported.layers[0].weights.length, 49 * 96);
  assert.equal(imported.layers[1].weights.length, 97 * 12);
});

test("importCheckpointJson rejects corrupt JSON, wrong format, and mismatched layer shapes", () => {
  assert.throws(() => importCheckpointJson(""), /empty/);
  assert.throws(() => importCheckpointJson("{not valid json"), /Invalid checkpoint JSON/);
  assert.throws(() => importCheckpointJson("[]"), /object/);

  const wrongFormat = validCheckpoint({ format: "latent-field-custom-pca-v1" });
  assert.throws(
    () => importCheckpointJson(JSON.stringify(wrongFormat)),
    /Unsupported Texture NCA profile/,
  );

  const wrongShape0 = validCheckpoint();
  wrongShape0.layers[0].shape = [48, 96];
  assert.throws(
    () => importCheckpointJson(JSON.stringify(wrongShape0)),
    /architecture/,
  );

  const wrongShape1 = validCheckpoint();
  wrongShape1.layers[1].shape = [97, 16];
  assert.throws(
    () => importCheckpointJson(JSON.stringify(wrongShape1)),
    /architecture/,
  );

  const badWeightValue = validCheckpoint();
  badWeightValue.layers[0].weights[0] = 256;
  assert.throws(
    () => importCheckpointJson(JSON.stringify(badWeightValue)),
    /unsigned bytes/,
  );

  const badScale = validCheckpoint();
  badScale.layers[1].scale = 0;
  assert.throws(
    () => importCheckpointJson(JSON.stringify(badScale)),
    /Invalid weight scale/,
  );
});

test("store persists actual preview and reference thumbnails across IndexedDB sessions", async () => {
  const { fakeIndexedDB } = createFakeIndexedDb();
  const store = createNcaTrainerStore({ indexedDB: fakeIndexedDB });
  const previewThumbnailDataUrl = "data:image/png;base64,cHJldmlldw==";
  const thumbnailDataUrl = "data:image/png;base64,cmVmZXJlbmNl";
  await store.saveCheckpoint({ checkpoint: validCheckpoint(), previewThumbnailDataUrl, thumbnailDataUrl });
  const reopened = createNcaTrainerStore({ indexedDB: fakeIndexedDB });
  const record = await reopened.getCheckpoint("custom-moss-01");
  assert.equal(record.previewThumbnailDataUrl, previewThumbnailDataUrl);
  assert.equal(record.thumbnailDataUrl, thumbnailDataUrl);
  assert.equal((await reopened.listCheckpoints())[0].previewThumbnailDataUrl, previewThumbnailDataUrl);
});

test("store reads old thumbnailDataUrl and thumbnail records without a database migration", async () => {
  for (const field of ["thumbnailDataUrl", "thumbnail"]) {
    const thumbnail = "data:image/png;base64,b2xk";
    const { fakeIndexedDB } = createFakeIndexedDb([{
      id: "custom-moss-01", checkpoint: validCheckpoint(), [field]: thumbnail,
    }]);
    const store = createNcaTrainerStore({ indexedDB: fakeIndexedDB });
    const record = await store.getCheckpoint("custom-moss-01");
    assert.equal(record.previewThumbnailDataUrl, "");
    assert.equal(record.thumbnailDataUrl, thumbnail);
    assert.equal(record.thumbnail, thumbnail);
  }
  const store = createNcaTrainerStore({ indexedDB: null });
  const record = await store.saveCheckpoint({
    checkpoint: validCheckpoint(), previewThumbnailDataUrl: "https://example.com/preview.png",
    thumbnailDataUrl: "javascript:alert(1)",
  });
  assert.equal(record.previewThumbnailDataUrl, "");
  assert.equal(record.thumbnailDataUrl, "");
});
