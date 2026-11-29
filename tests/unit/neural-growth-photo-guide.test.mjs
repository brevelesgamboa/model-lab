import test from "node:test";
import assert from "node:assert/strict";
import {
  blendPhotoAnchor,
  photoAnchorBlend,
  contourFromTensor,
  photoContourAt,
  drawPhotoCover,
} from "../../assets/js/models/neural-growth/photo-guide.js";
import { NeuralGrowthModel } from "../../assets/js/models/neural-growth.js";
import { TextureNcaRuntime } from "../../assets/js/models/neural-growth/runtime.js";
import { sanitizeParameters } from "../../assets/js/core/model-contract.js";

const near = (actual, expected, epsilon = 1e-8) =>
  assert.ok(Math.abs(actual - expected) < epsilon, `${actual} ≈ ${expected}`);

test("structure tensors yield edge tangents and coherent thin lines without signed-gradient cancellation", () => {
  for (const [sample, tangent] of [
    [(x) => (x >= 0 ? 1 : 0), Math.PI / 2],
    [(_x, y) => (y >= 0 ? 1 : 0), Math.PI],
    [(x) => (x === 0 ? 1 : 0), Math.PI / 2],
    [(_x, y) => (y === 0 ? 1 : 0), Math.PI],
  ]) {
    const contour = photoContourAt(sample, 0, 0, 0.65);
    near(Math.abs(Math.cos(contour.angle - tangent)), 1);
    near(contour.coherence, 1);
    near(contour.weight, 0.65);
  }
  for (const value of [0, 0.5, 1])
    assert.deepEqual(
      photoContourAt(() => value, 0, 0),
      { angle: 0, coherence: 0, weight: 0 },
    );
  for (const tensor of [
    [0, 0, 0],
    [1e-9, 1e-9, 0],
    [NaN, 0, 0],
  ]) {
    assert.deepEqual(contourFromTensor(...tensor), {
      angle: 0,
      coherence: 0,
      weight: 0,
    });
  }
  assert.equal(
    contourFromTensor(1, 1, 0).weight,
    0,
    "Isotropic regions have no preferred direction",
  );
});

test("anchor blending clamps input, stays gentle, and separates shading from RGB color", () => {
  for (const value of [-1, NaN, Infinity, "bad", undefined])
    assert.equal(photoAnchorBlend(value), 0);
  near(photoAnchorBlend(100), 0.16);
  near(photoAnchorBlend(1), 0.16);
  near(photoAnchorBlend(0.5), 0.08);
  assert.ok(photoAnchorBlend(0.24) > 0 && photoAnchorBlend(0.24) < 0.04);
  const rgb = [0.25, 0.4, 0.6],
    guide = [0.55, 0.5, 0.3];
  assert.deepEqual(blendPhotoAnchor(rgb, guide, 0), rgb);
  const color = blendPhotoAnchor(rgb, guide, 1);
  color.forEach((value, c) => near(value, rgb[c] + (guide[c] - rgb[c]) * 0.16));
  const shading = blendPhotoAnchor(rgb, guide, 1, "luminance");
  near(shading[0] - rgb[0], shading[1] - rgb[1]);
  near(shading[1] - rgb[1], shading[2] - rgb[2]);
  assert.notDeepEqual(shading, color);
});

test("photo parameters sanitize bounds and modes while raw images never enter saved parameters", () => {
  const model = new NeuralGrowthModel({ capabilities: {} });
  const defaults = sanitizeParameters(model);
  assert.equal(defaults.photoAnchor, 0);
  assert.equal(defaults.photoContourStrength, 0.65);
  assert.equal(defaults.photoAnchorMode, "color");
  const sanitized = sanitizeParameters(model, {
    photoAnchor: 100,
    photoContourStrength: -3,
    photoAnchorMode: "luminance",
    photo: { data: new Uint8Array(1000) },
    guidePhoto: "data:image/png;base64,large",
    _guidePhoto: {},
    photoBlob: {},
    guideTexture: {},
  });
  assert.equal(sanitized.photoAnchor, 1);
  assert.equal(sanitized.photoContourStrength, 0);
  assert.equal(sanitized.photoAnchorMode, "luminance");
  assert.deepEqual(
    Object.keys(sanitized).filter((key) => /photo|guide/i.test(key)),
    ["photoAnchor", "photoAnchorMode", "photoContourStrength"],
  );
  assert.ok(!JSON.stringify(sanitized).includes("data:image"));
  const invalid = sanitizeParameters(model, {
    photoAnchor: NaN,
    photoContourStrength: Infinity,
    photoAnchorMode: "invalid",
  });
  assert.equal(invalid.photoAnchor, 0);
  assert.equal(invalid.photoContourStrength, 0.65);
  assert.equal(invalid.photoAnchorMode, "color");
  model.dispose();
});

test("cover fit crops the center of wide and tall sources without stretching", () => {
  const draws = [];
  const canvas = {
    width: 128,
    height: 128,
    getContext: () => ({
      fillRect() {},
      drawImage: (...args) => draws.push(args),
    }),
  };
  const wide = { width: 400, height: 200 },
    tall = { width: 200, height: 400 };
  drawPhotoCover(canvas, wide);
  drawPhotoCover(canvas, tall);
  assert.deepEqual(draws[0], [wide, 100, 0, 200, 200, 0, 0, 128, 128]);
  assert.deepEqual(draws[1], [tall, 0, 100, 200, 200, 0, 0, 128, 128]);
});

test("model owns a bounded session image, reapplies contours, and clears anchor and watchdog history", (t) => {
  const previous = globalThis.document;
  globalThis.document = {
    createElement: () => ({
      width: 0,
      height: 0,
      getContext: () => ({ drawImage() {} }),
    }),
  };
  t.after(() => {
    globalThis.document = previous;
  });
  const model = new NeuralGrowthModel({ capabilities: {} });
  t.after(() => model.dispose());
  const calls = [];
  model._runtime = {
    seedFromPhoto: (...args) => calls.push(["seed", ...args]),
    applyPhotoContours: (value) => calls.push(["contours", value]),
    clearGuidePhoto: () => calls.push(["clear"]),
    dispose() {},
  };
  model._vitalityWatchdog.baselines.set("previous", {});
  model.setGuidePhoto({ width: 4096, height: 2048 });
  assert.deepEqual(model.guidePhotoInfo, { width: 4096, height: 2048 });
  assert.equal(model.guidePhoto.width, 2048);
  assert.equal(model.guidePhoto.height, 1024);
  assert.equal(model.parameters.photoAnchor, 0.24);
  assert.equal(model._vitalityWatchdog.baselines.size, 0);
  model.onParameterChange("photoContourStrength", 0.3);
  assert.deepEqual(calls.at(-1), ["contours", 0.3]);
  assert.equal(model.seedGuidePhoto(), true);
  assert.equal(calls.at(-2)[1], model.guidePhoto);
  model.onParameterChange("photoAnchor", 0.8);
  model.seedGuidePhoto();
  assert.equal(model.parameters.photoAnchor, 0.8, "re-seeding retains the user's anchor");
  const replaced = model.guidePhoto;
  model.setGuidePhoto({ width: 640, height: 480 });
  assert.equal(model.parameters.photoAnchor, 0.24, "a new upload starts at 24%");
  assert.equal(replaced.width, 1, "replacing a photo releases its session canvas");
  assert.deepEqual(model.guidePhotoInfo, { width: 640, height: 480 });
  assert.deepEqual(
    Object.keys(sanitizeParameters(model, model.parameters)).filter((key) => /photo|guide/i.test(key)),
    ["photoAnchor", "photoAnchorMode", "photoContourStrength"],
    "saved parameters contain only photo controls, never the session image",
  );
  const source = model.guidePhoto;
  model.clearGuidePhoto();
  assert.equal(model.guidePhoto, null);
  assert.equal(model.guidePhotoInfo, null);
  assert.equal(model.parameters.photoAnchor, 0);
  assert.equal(source.width, 1);
  assert.equal(model.seedGuidePhoto(), false);
});

test("runtime composes photo contours with manual grooming and restores manual textures on clear", () => {
  const manual = { name: "manual" },
    scratch = { name: "scratch" },
    effective = { name: "effective" };
  const released = [],
    passes = [];
  const runtime = Object.assign(Object.create(TextureNcaRuntime.prototype), {
    assertActive() {},
    _photoProgram() {},
    invalidateVitality() {},
    orientation: manual,
    nextOrientation: scratch,
    guideTexture: { name: "guide" },
    size: 128,
    allocate: () => effective,
    releaseTarget: (target) => released.push(target),
    run: (name, output, inputs, uniforms) =>
      passes.push({ name, output, inputs, uniforms }),
  });
  runtime.applyPhotoContours(0.65);
  assert.equal(passes[0].inputs.u_manualOrientation, manual);
  assert.equal(runtime._manualOrientation, manual);
  assert.equal(runtime.orientation, scratch);
  runtime._editOrientation({ u_orientMode: 1 });
  assert.equal(passes[1].inputs.u_orientation, manual);
  assert.equal(passes[2].inputs.u_manualOrientation, effective);
  const editedManual = runtime._manualOrientation;
  runtime.clearGuidePhoto();
  assert.equal(runtime.orientation, editedManual);
  assert.equal(runtime._manualOrientation, null);
  assert.equal(runtime.guideTexture, null);
  assert.equal(runtime.photoAnchor, 0);
  assert.equal(released.length, 2);
  assert.ok(!released.includes(editedManual));
});
