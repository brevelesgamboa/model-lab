import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  createNcaTrainerController,
  loadTrainerInitialCheckpoint,
  TRAINER_STARTING_WEIGHTS,
} from "../../assets/js/studio/nca-trainer-controller.js";
import { createNcaTrainerStore } from "../../assets/js/core/nca-trainer-store.js";

function checkpoint(id = "trained-texture") {
  return {
    format: "latent-field-texture-nca-v1",
    id,
    name: "Test Texture",
    startup: {
      seedState: "zeros",
      noiseStd: 0,
      seed: 7,
      gridSize: 128,
      previewSteps: 96,
    },
    layers: [
      { shape: [49, 96], scale: 4, weights: Array(49 * 96).fill(127) },
      { shape: [97, 12], scale: 2, weights: Array(97 * 12).fill(127) },
    ],
  };
}

class Element {
  constructor(tag = "div") {
    this.tagName = tag;
    this.children = [];
    this.dataset = {};
    this.listeners = new Map();
    this.classList = { add() {}, remove() {}, toggle() {} };
    this.width = 128;
    this.height = 128;
    this.value = "";
    this.style = { setProperty() {} };
  }
  append(...items) {
    this.children.push(...items);
  }
  replaceChildren(...items) {
    this.children = items;
  }
  querySelector() {
    return null;
  }
  addEventListener(event, callback) {
    this.listeners.set(event, callback);
  }
  async emit(event) {
    return this.listeners.get(event)?.();
  }
  toDataURL() {
    return `data:image/png;base64,${Buffer.from(`${this.frame || "target"}:${this.width}x${this.height}`).toString("base64")}`;
  }
  getContext() {
    return {
      fillRect() {},
      strokeRect() {},
      clearRect() {},
      beginPath() {},
      moveTo() {},
      lineTo() {},
      stroke() {},
      fillText() {},
      drawImage: (source) => {
        this.frame = source.frame || "target";
      },
      getImageData: (_x, _y, width, height) => ({
        width,
        height,
        data: new Uint8ClampedArray(width * height * 4).fill(128),
      }),
    };
  }
}

function setup(t, options = {}) {
  const previousDocument = Object.getOwnPropertyDescriptor(
    globalThis,
    "document",
  );
  const previousBitmap = Object.getOwnPropertyDescriptor(
    globalThis,
    "createImageBitmap",
  );
  globalThis.document = {
    createElement: (tag) => new Element(tag),
    getElementById: () => null,
  };
  globalThis.createImageBitmap = async () => ({
    width: 128,
    height: 96,
    close() {},
  });
  t.after(() => {
    for (const [key, descriptor] of [
      ["document", previousDocument],
      ["createImageBitmap", previousBitmap],
    ]) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
  const elements = Object.fromEntries(
    [
      "trainerImageUpload",
      "trainerGridSize",
      "trainerStartingWeights",
      "trainerStatus",
      "trainerStepBudget",
      "trainerContinue",
      "trainerStart",
      "trainerPause",
      "trainerStop",
      "trainerImportJson",
      "trainerOpenLab",
      "trainerExportJson",
      "trainerOfflineCli",
      "trainerDownloadScript",
      "trainerCopyCli",
      "trainerPatchPreview",
      "trainerLivePreview",
      "trainerCheckpointList",
      "trainerStatStep",
      "trainerStatTensors",
    ].map((name) => [name, new Element()]),
  );
  const store = createNcaTrainerStore({ indexedDB: null });
  const runtimes = [];
  const controller = createNcaTrainerController({
    elements,
    store,
    setStatus() {},
    loadInitialCheckpoint: async () => checkpoint("membrane-field"),
    runtimeFactory: ({ size }) => {
      const runtime = {
        size,
        steps: 0,
        disposed: false,
        step(count) {
          this.steps += count;
        },
        draw(canvas) {
          canvas.frame = `runtime:${this.steps}`;
        },
        dispose() {
          this.disposed = true;
        },
      };
      runtimes.push(runtime);
      return runtime;
    },
    ...options,
  });
  t.after(() => controller.dispose());
  return { controller, elements, store, runtimes };
}

function findByClass(element, className) {
  return element.children.flatMap((child) => [
    ...(child.className?.split(" ").includes(className) ? [child] : []),
    ...findByClass(child, className),
  ]);
}

test("controller saves runtime thumbnails for imports and renders legacy thumbnail fallbacks", async (t) => {
  const { controller, elements, store, runtimes } = setup(t);
  const saved = await controller.importCheckpointText(
    JSON.stringify(checkpoint()),
  );
  assert.match(saved.previewThumbnailDataUrl, /^data:image\/png;base64,/);
  assert.equal(saved.thumbnailDataUrl, "");
  assert.deepEqual(
    runtimes.map(({ size, steps, disposed }) => ({ size, steps, disposed })),
    [{ size: 128, steps: 96, disposed: true }],
  );
  let images = findByClass(
    elements.trainerCheckpointList,
    "trainer-checkpoint-thumb",
  );
  assert.equal(images[0].src, saved.previewThumbnailDataUrl);
  assert.match(images[0].alt, /Lab preview/);
  await store.saveCheckpoint({
    checkpoint: checkpoint("legacy"),
    thumbnailDataUrl: "data:image/png;base64,bGVnYWN5",
  });
  await controller.refreshPanels();
  images = findByClass(
    elements.trainerCheckpointList,
    "trainer-checkpoint-thumb",
  );
  assert.ok(images.some((img) => img.src === "data:image/png;base64,bGVnYWN5"));
});

test("Continue button forwards exact weights and pool, adds 200 steps, and updates the same checkpoint", async (t) => {
  const calls = [];
  const weights = [new Float32Array([0.1234]), new Float32Array([0.9876])];
  const pool = [new Float32Array([0.5678])];
  let released = false;
  let tensors = 94;
  const trainingState = {
    trainer: { getTensorCount: () => tensors },
    dispose() {
      released = true;
      tensors = 7;
    },
  };
  const { controller, elements, store } = setup(t, {
    trainingEngineFactory: async (options) => {
      calls.push(options);
      const step =
        (options.resumeState?.iteration || 0) +
        (options.extraSteps || options.maxIterations);
      const result = checkpoint();
      const preview = await options.renderPreview(result, { final: true });
      options.onProgress({ stage: "train", step, loss: 0.1 });
      return {
        checkpoint: result,
        previewDataUrl: preview.dataUrl,
        step,
        loss: 0.1,
        validation: { kind: "ema", iteration: step - 1, loss: 0.09 },
        trainingState,
        resumeState: {
          id: result.id,
          name: result.name,
          engine: options.engine,
          size: options.gridSize,
          iteration: step,
          weights,
          pool,
        },
      };
    },
  });
  controller.initialize();
  await controller.refreshPanels();
  assert.equal(elements.trainerContinue.disabled, true);
  elements.trainerImageUpload.files = [
    { type: "image/png", name: "target.png", size: 32 },
  ];
  await elements.trainerImageUpload.emit("change");
  elements.trainerStepBudget.value = "250";
  await elements.trainerStart.emit("click");
  assert.equal(calls[0].gridSize, 32);
  assert.equal(calls[0].maxIterations, 250);
  assert.equal(calls[0].initialCheckpoint.id, "membrane-field");
  assert.equal(calls[0].retainTrainer, true);
  assert.equal(calls[0].patch.width, 128);
  assert.equal(calls[0].patch.height, 128);
  assert.equal(elements.trainerStatStep.textContent, "250");
  assert.equal(elements.trainerContinue.disabled, false);
  assert.match(elements.trainerStatus.textContent, /validated best EMA checkpoint from step 249/);
  assert.equal(elements.trainerStatTensors.textContent, "94");
  const before = await store.getCheckpoint("trained-texture");
  assert.notEqual(before.previewThumbnailDataUrl, before.thumbnailDataUrl);
  assert.equal(
    findByClass(elements.trainerCheckpointList, "trainer-checkpoint-thumb")[0]
      .src,
    before.previewThumbnailDataUrl,
  );
  assert.equal(
    findByClass(
      elements.trainerCheckpointList,
      "trainer-checkpoint-reference",
    )[0].src,
    before.thumbnailDataUrl,
  );
  await elements.trainerContinue.emit("click");
  assert.equal(calls[1].extraSteps, 200);
  assert.equal(calls[1].trainingState, trainingState);
  assert.equal(calls[1].initialCheckpoint, null);
  assert.equal(released, false);
  assert.equal(calls[1].resumeState.iteration, 250);
  assert.equal(calls[1].resumeState.weights, weights);
  assert.equal(calls[1].resumeState.pool, pool);
  assert.equal(calls[1].patch, calls[0].patch);
  assert.equal(elements.trainerStatStep.textContent, "450");
  assert.equal((await store.listCheckpoints()).length, 1);
  assert.equal((await store.getCheckpoint("trained-texture")).step, 450);
  elements.trainerGridSize.value = "48";
  await elements.trainerGridSize.emit("change");
  assert.equal(elements.trainerContinue.disabled, true);
  assert.equal(await controller.continueTraining(), false);
  assert.equal(released, true);
  assert.equal(elements.trainerStatTensors.textContent, "7", "config changes refresh disposed continuation telemetry immediately");
});

test("Offline GPU card copies CLI with AMD guidance and updates confirmation label", async (t) => {
  const copied = [];
  const { controller, elements } = setup(t, {
    clipboardWrite: async (text) => {
      copied.push(text);
    },
  });
  elements.trainerOfflineCli.textContent =
    "pip install torch torchvision pillow numpy\npython train_texture_nca.py --target texture.png --out custom.json";
  elements.trainerCopyCli.textContent = "Copy command";
  controller.initialize();
  await elements.trainerCopyCli.emit("click");
  assert.equal(copied.length, 1);
  assert.ok(copied[0].startsWith(elements.trainerOfflineCli.textContent));
  assert.match(copied[0], /# AMD Linux: install ROCm PyTorch wheels/);
  assert.match(copied[0], /--device rocm/);
  assert.match(copied[0], /--amd-gfx-override 10\.3\.0/);
  assert.equal(elements.trainerCopyCli.textContent, "Copied!");
});

test("starting weights resolve all shipped paths, skip fetch for scratch, and report failures", async () => {
  for (const [id, path] of Object.entries(TRAINER_STARTING_WEIGHTS)) {
    const checkpoint = await loadTrainerInitialCheckpoint(id, {
      fetchImpl: async (url) => {
        assert.equal(url, path);
        return {
          ok: true,
          json: async () =>
            JSON.parse(
              await readFile(new URL(`../../${path}`, import.meta.url), "utf8"),
            ),
        };
      },
    });
    assert.equal(checkpoint.id, id);
  }
  assert.equal(
    await loadTrainerInitialCheckpoint("scratch", {
      fetchImpl() {
        assert.fail("scratch should not fetch");
      },
    }),
    null,
  );
  await assert.rejects(
    loadTrainerInitialCheckpoint("missing"),
    /Unknown starting weights/,
  );
  await assert.rejects(
    loadTrainerInitialCheckpoint("membrane-field", {
      fetchImpl: async () => ({ ok: false, status: 404 }),
    }),
    /starting weights.*404/,
  );
  await assert.rejects(
    loadTrainerInitialCheckpoint("membrane-field", {
      fetchImpl: async () => ({ ok: true, json: async () => ({}) }),
    }),
    /Unsupported Texture NCA/,
  );
});

test("controller reports a warm-start load failure without starting training", async (t) => {
  const { controller, elements } = setup(t, {
    loadInitialCheckpoint: async () => {
      throw new Error("Starting checkpoint unavailable");
    },
    trainingEngineFactory: () =>
      assert.fail("must not train without selected weights"),
  });
  controller.initialize();
  elements.trainerImageUpload.files = [
    { type: "image/png", name: "target.png", size: 32 },
  ];
  await elements.trainerImageUpload.emit("change");
  assert.equal(await controller.startTraining(), false);
  assert.match(
    elements.trainerStatus.textContent,
    /Starting checkpoint unavailable/,
  );
  assert.equal(elements.trainerStart.disabled, false);
});
