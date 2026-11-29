import test from "node:test";
import assert from "node:assert/strict";
import { createNcaTrainerController } from "../../assets/js/studio/nca-trainer-controller.js";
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
      "trainerStepBudget",
      "trainerContinue",
      "trainerStart",
      "trainerPause",
      "trainerStop",
      "trainerImportJson",
      "trainerOpenLab",
      "trainerExportJson",
      "trainerPatchPreview",
      "trainerLivePreview",
      "trainerCheckpointList",
      "trainerStatStep",
    ].map((name) => [name, new Element()]),
  );
  const store = createNcaTrainerStore({ indexedDB: null });
  const runtimes = [];
  const controller = createNcaTrainerController({
    elements,
    store,
    setStatus() {},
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

test("Continue button forwards exact weights and pool, adds 400 steps, and updates the same checkpoint", async (t) => {
  const calls = [];
  const weights = [new Float32Array([0.1234]), new Float32Array([0.9876])];
  const pool = [new Float32Array([0.5678])];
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
  elements.trainerStepBudget.value = "400";
  await elements.trainerStart.emit("click");
  assert.equal(calls[0].gridSize, 48);
  assert.equal(calls[0].maxIterations, 400);
  assert.equal(elements.trainerStatStep.textContent, "400");
  assert.equal(elements.trainerContinue.disabled, false);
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
  assert.equal(calls[1].extraSteps, 400);
  assert.equal(calls[1].resumeState.iteration, 400);
  assert.equal(calls[1].resumeState.weights, weights);
  assert.equal(calls[1].resumeState.pool, pool);
  assert.equal(calls[1].patch, calls[0].patch);
  assert.equal(elements.trainerStatStep.textContent, "800");
  assert.equal((await store.listCheckpoints()).length, 1);
  assert.equal((await store.getCheckpoint("trained-texture")).step, 800);
  elements.trainerGridSize.value = "32";
  await elements.trainerGridSize.emit("change");
  assert.equal(elements.trainerContinue.disabled, true);
  assert.equal(await controller.continueTraining(), false);
});
