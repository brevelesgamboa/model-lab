import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { TextureNcaRuntime, rewindHistoryDepth } from "../../assets/js/models/neural-growth/runtime.js";
import { NeuralGrowthModel } from "../../assets/js/models/neural-growth.js";
import { RecoveryIntentMask } from "../../assets/js/models/neural-growth/vitality-watchdog.js";
import { BRUSH_PATTERNS, brushCoverage, hasPatternScale, shouldSeedDormantBrush } from "../../assets/js/models/neural-growth/brush-patterns.js";
import { sanitizeParameters } from "../../assets/js/core/model-contract.js";
import { GROWTH_BRUSH_KEYS } from "../../assets/js/ui/growth-control-sections.js";

function runtime(depth = 8) {
  const calls = [];
  const gl = Object.fromEntries(["bindFramebuffer", "bindTexture", "copyTexSubImage3D", "clearColor", "clear", "texSubImage2D", "texImage2D", "texParameteri", "texStorage3D", "pixelStorei", "deleteTexture"].map((name) => [name, (...args) => calls.push([name, ...args])]));
  Object.assign(gl, {
    TEXTURE_2D: 1, TEXTURE_2D_ARRAY: 2, RGBA8: 3, READ_FRAMEBUFFER: 4,
    getParameter: () => 16384, createTexture: () => ({}),
  });
  const target = () => ({ texture: {}, framebuffer: {}, width: 384, height: 128 });
  const r = Object.assign(Object.create(TextureNcaRuntime.prototype), {
    gl, size: 128, seed: 1, steps: 0, state: target(), nextState: target(),
    barrier: target(), nextBarrier: target(), orientation: target(), nextOrientation: target(),
    shuffleTexture: target(), inverseTexture: target(),
    weights: [target(), target()],
    history: { texture: {}, depth, target: gl.TEXTURE_2D_ARRAY },
    model: { startup: { seedState: "zeros" }, layers: [{ scale: 1 }, { scale: 1 }] },
    textures: [], framebuffers: [], textureBytes: 0,
    assertActive() {}, run: (...args) => calls.push(["run", ...args]),
  });
  r.restart();
  return { r, calls };
}

test("brush roster replaces Ripple and Prune with Rewind and never seeds dormant rewinds", async () => {
  const model = new NeuralGrowthModel();
  const roster = model.controls.find(({ key }) => key === "disturbanceMode").options.map(({ value }) => value);
  assert.deepEqual(roster, ["erase", "noise", "dye", "invert", "rewind", "infuse", "freeze", "thaw", "groom"]);
  assert.equal(shouldSeedDormantBrush("rewind"), false);
  assert.equal(shouldSeedDormantBrush("erase"), false);
  assert.equal(shouldSeedDormantBrush("noise"), true);
  const html = await readFile(new URL("../../index.html", import.meta.url), "utf8");
  assert.match(html, /data-brush="rewind"/);
  assert.doesNotMatch(html, /data-brush="(?:shockwave|prune)"/);
  const controller = await readFile(new URL("../../assets/js/app/growth-controller.js", import.meta.url), "utf8");
  assert.equal(controller.match(/shouldSeedDormantBrush\(mode\)/g).length, 2);
  model.dispose();
});

test("history depth and exact texel allocation respect grid budgets and layer caps", () => {
  for (const [size, depth, mib] of [[128, 64, 12], [256, 64, 48], [512, 24, 72], [1024, 12, 144]]) {
    assert.equal(rewindHistoryDepth(size, 256), depth);
    assert.equal(rewindHistoryDepth(size, 5), 5);
    assert.equal(rewindHistoryDepth(size, 1), 1);
    assert.equal(12 * size * size * depth / 1048576, mib);
    const { r, calls } = runtime();
    const target = r.allocate(3 * size, size, false, null, { target: r.gl.TEXTURE_2D_ARRAY, depth });
    assert.equal(r.textureBytes, mib * 1048576);
    assert.deepEqual(calls.at(-1), ["texStorage3D", r.gl.TEXTURE_2D_ARRAY, 1, r.gl.RGBA8, 3 * size, size, depth]);
    r.releaseTarget(target);
    assert.equal(r.textureBytes, 0);
    assert.equal(r.textures.length, 0);
  }
});

test("history warms quickly then samples alternate steps; pinning and elapsed lookback ignore dab count", () => {
  const { r, calls } = runtime();
  assert.equal(r.validSnapshots, 1);
  const state = r.state;
  assert.equal(r.disturb(64, 64, 16, "rewind"), false);
  assert.equal(r.state, state);
  r.step(7);
  assert.equal(r.validSnapshots, 6); // initial, 1, 2, 3, 4, 6
  r.beginRewind(1000);
  const writes = calls.filter(([name]) => name === "copyTexSubImage3D").length;
  r.step(8);
  assert.equal(r.validSnapshots, 6);
  assert.equal(calls.filter(([name]) => name === "copyTexSubImage3D").length, writes);
  const sample = r.rewindSelection(1100);
  assert.equal(r.rewindLookback, 2.2);
  for (let i = 0; i < 33; i++) assert.deepEqual(r.rewindSelection(1100), sample);
  r.rewindSelection(99999);
  assert.equal(r.rewindLookback, 5);
  r.endRewind();
  for (let i = 0; i < 20; i++) r.recordHistory();
  assert.equal(r.validSnapshots, 8);
  assert.ok(r.historyWriteIndex >= 0 && r.historyWriteIndex < 8);
});

test("history epochs reset only on state replacement; barriers, vitality and viewports preserve them", () => {
  const { r } = runtime();
  r.step(4);
  const epoch = r.historyEpoch;
  r.clearBarrier();
  r.invalidateVitality();
  r.canvas = { width: 2000, height: 1000 };
  assert.equal(r.historyEpoch, epoch);
  assert.equal(r.validSnapshots, 5);
  r.writeState(new Uint8Array(128 * 128 * 12));
  assert.equal(r.historyEpoch, epoch + 1);
  assert.equal(r.validSnapshots, 1);
  r.restart(2);
  assert.equal(r.historyEpoch, epoch + 2);
  r.clearGuidePhoto();
  assert.equal(r.historyEpoch, epoch + 3);
  r.beginRewind();
  r.handleContextLoss();
  assert.equal(r.historyEpoch, epoch + 4);
  assert.equal(r.validSnapshots, 0);
  assert.equal(r.historyPinned, false);
});

test("photo seeding and reference replacement discard prior snapshots without depending on vitality generation", (t) => {
  const previous = globalThis.document;
  globalThis.document = { createElement: () => ({ getContext: () => ({ fillRect() {}, drawImage() {} }) }) };
  t.after(() => { globalThis.document = previous; });
  const { r } = runtime();
  r._photoProgram = () => {};
  r.step(4);
  const epoch = r.historyEpoch;
  r.seedFromPhoto({ width: 640, height: 480 });
  assert.equal(r.historyEpoch, epoch + 1);
  assert.equal(r.validSnapshots, 1);
  r.step(4);
  r.seedFromPhoto({ width: 200, height: 300 });
  assert.equal(r.historyEpoch, epoch + 2);
  assert.equal(r.validSnapshots, 1);
  r.invalidateVitality();
  assert.equal(r.historyEpoch, epoch + 2);
});

test("pattern parameters sanitize, scale visibility is conditional, and queued strokes keep their pattern", () => {
  const model = new NeuralGrowthModel();
  assert.deepEqual(BRUSH_PATTERNS.map(({ value }) => value), ["soft", "solid", "ring", "ripples", "dots", "hatch"]);
  for (const { value } of BRUSH_PATTERNS) assert.equal(hasPatternScale(value), ["ripples", "dots", "hatch"].includes(value));
  assert.ok(GROWTH_BRUSH_KEYS.includes("brushPattern"));
  assert.ok(GROWTH_BRUSH_KEYS.includes("patternScale"));
  assert.equal(sanitizeParameters(model).brushPattern, "soft");
  assert.equal(sanitizeParameters(model, { brushPattern: "bad", patternScale: 99 }).patternScale, 12);
  const calls = [];
  model._runtime = { size: 128, disturb: (...args) => calls.push(args), setProtectionMask() {}, dispose() {} };
  model.onParameterChange("brushPattern", "ring");
  model.onParameterChange("patternScale", 7);
  model.queueDisturbanceStroke(60, 64, 68, 64, 16, "dye", { timestamp: 100 });
  model.onParameterChange("brushPattern", "dots");
  model.onParameterChange("patternScale", 2);
  model._drainDisturbances();
  assert.ok(calls.length > 1);
  for (const call of calls) {
    assert.equal(call[4].brushPattern, "ring");
    assert.equal(call[4].patternScale, 7);
    assert.equal(call[4].timestamp, 100);
  }
  model._recoveryIntent.cells.fill(255);
  model.queueDisturbance(64, 64, 16, "rewind");
  assert.ok(model._recoveryIntent.cells.every((value) => value === 255), "rewind retains recovery intent");
  model.dispose();
});

test("recovery coverage follows ring holes, repeated patterns, and toroidal seams", () => {
  const mask = new RecoveryIntentMask();
  mask.edit(64, 64, 32, 128, true, { brushPattern: "ring" });
  assert.equal(mask.allows(0.5, 0.5), true, "ring leaves center alone");
  assert.equal(mask.allows(0.68, 0.5), false);
  const before = mask.cells.slice();
  mask.edit(64, 64, 32, 128, false, { brushPattern: "dots", patternScale: 4 });
  assert.ok(mask.cells.some(Boolean), "dot gaps retain protection");
  for (let tile = 0; tile < before.length; tile++) {
    if (!before[tile] || mask.cells[tile]) continue;
    for (let py = Math.floor(tile / 32) * 4; py < (Math.floor(tile / 32) + 1) * 4; py++)
      for (let px = tile % 32 * 4; px < (tile % 32 + 1) * 4; px++)
        assert.ok(brushCoverage(px, py, 64, 64, 32, 128, "dots", 4) >= 0.001, "only fully painted tiles release intent");
  }
  mask.edit(64, 64, 40, 128, false, { brushPattern: "solid" });
  assert.ok(mask.cells.every((value) => value === 0));
  for (const pattern of ["soft", "solid", "ring", "ripples", "dots", "hatch"]) {
    for (let y = 0; y < 128; y += 3) for (let x = 0; x < 128; x += 3) {
      const coverage = brushCoverage(x, y, 0, 0, 32, 128, pattern, 4);
      assert.equal(coverage, brushCoverage(x + 128, y + 128, 0, 0, 32, 128, pattern, 4));
      assert.ok(coverage >= 0 && coverage <= 1);
    }
  }
  for (const pattern of ["dots", "hatch"])
    for (const scale of [4, 8, 12]) {
      let touched = false;
      for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++)
        touched ||= brushCoverage(x, y, 0, 0, 4, 128, pattern, scale) >= 0.001;
      assert.equal(touched, true, "fine world patterns cannot alias away at minimum radius");
    }
});
