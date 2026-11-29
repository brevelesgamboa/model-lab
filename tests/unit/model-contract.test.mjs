import test from "node:test";
import assert from "node:assert/strict";
import {
  sanitizeParameters,
  supportsModulation,
  validateModelDefinition,
} from "../../assets/js/core/model-contract.js";
import { resolveView } from "../../assets/js/app/navigation-controller.js";
import { ModelRegistry } from "../../assets/js/core/model-registry.js";
import { NeuralGrowthModel } from "../../assets/js/models/neural-growth.js";

const model = {
  id: "fixture",
  name: "Fixture",
  render() {},
  controls: [
    { key: "strength", type: "range", min: 0, max: 1, step: 0.1, default: 0.5 },
    {
      key: "levels",
      type: "select",
      options: [{ value: 3 }, { value: 5 }],
      default: 3,
    },
  ],
};

test("parameter restoration validates options and discards nonexistent preset keys", () => {
  assert.deepEqual(
    sanitizeParameters(model, { strength: 8, levels: "5", bloom: 1 }),
    { strength: 1, levels: 5 },
  );
  assert.deepEqual(
    sanitizeParameters(model, { strength: "invalid", levels: 7 }),
    { strength: 0.5, levels: 3 },
  );
});

test("expensive internal-clock engines cannot acquire generic modulation controls", () => {
  assert.equal(supportsModulation(model, model.controls[0]), true);
  assert.equal(
    supportsModulation(
      { ...model, usesInternalClock: true },
      model.controls[0],
    ),
    false,
  );
  assert.equal(
    supportsModulation(model, { ...model.controls[0], modulation: false }),
    false,
  );
});

test("registration catches duplicate controls and missing generation methods", () => {
  validateModelDefinition(model);
  assert.throws(
    () => validateModelDefinition({ ...model, render: undefined }),
    /render/,
  );
  assert.throws(
    () =>
      validateModelDefinition({
        ...model,
        controls: [model.controls[0], model.controls[0]],
      }),
    /schema/,
  );
});

test("previous navigation links resolve to consolidated destinations", () => {
  assert.equal(resolveView("datasets"), "experiments");
  assert.equal(resolveView("studio"), "experiments");
  assert.equal(resolveView("method"), "about");
  assert.equal(resolveView("missing"), "lab");
});

test("retired PCA and local neural models are absent from registry and degrade safely", (context) => {
  const previousDocument = globalThis.document;
  const previousOffscreen = globalThis.OffscreenCanvas;
  const ctx2d = {
    createLinearGradient: () => ({ addColorStop() {} }),
    fillRect() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    closePath() {},
    fill() {},
    drawImage() {},
    save() {},
    restore() {},
    translate() {},
    scale() {},
    putImageData() {},
    getImageData: (_x, _y, w, h) => ({
      data: new Uint8ClampedArray((w || 16) * (h || 16) * 4),
    }),
  };
  const fakeCanvas = (width = 16, height = 16) => ({
    width,
    height,
    getContext: (kind) => (kind === "2d" ? ctx2d : null),
    addEventListener() {},
    removeEventListener() {},
  });
  globalThis.document = { createElement: () => fakeCanvas() };
  globalThis.OffscreenCanvas = function (width, height) {
    return fakeCanvas(width, height);
  };
  context.after(() => {
    globalThis.document = previousDocument;
    globalThis.OffscreenCanvas = previousOffscreen;
  });
  const registry = new ModelRegistry();
  assert.equal(registry.get("custom-pca"), null);
  assert.equal(registry.get("local-neural"), null);
  assert.equal(registry.get("latent-field-custom-pca-v1"), null);
  assert.equal("refreshCustom" in registry, false);
  assert.equal("refreshNeural" in registry, false);
  assert.ok(registry.getDefault());
  registry.dispose();
});

test("NeuralGrowthModel registers and removes custom checkpoints without mutating built-in catalog", () => {
  const growth = new NeuralGrowthModel();
  const custom = {
    id: "custom-brick",
    name: "Custom Brick",
    engine: "pyramid-patch-ot",
    checkpoint: {
      format: "latent-field-texture-nca-v1",
      id: "custom-brick",
      name: "Custom Brick",
      layers: [
        { shape: [49, 96], scale: 1, weights: Array(49 * 96).fill(127) },
        { shape: [97, 12], scale: 1, weights: Array(97 * 12).fill(127) },
      ],
    },
  };
  const patternId = growth.registerCustomCheckpoint(custom);
  assert.equal(patternId, "custom:custom-brick");
  const options = growth.controls
    .find((control) => control.key === "pattern")
    .options.map((option) => option.value);
  assert.ok(options.includes(patternId));
  assert.equal(sanitizeParameters(growth, { pattern: patternId }).pattern, patternId);

  growth.removeCustomCheckpoint("custom-brick");
  const optionsAfter = growth.controls
    .find((control) => control.key === "pattern")
    .options.map((option) => option.value);
  assert.equal(optionsAfter.includes(patternId), false);
  growth.dispose();
});
