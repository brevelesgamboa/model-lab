import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { NeuralGrowthModel } from "../../assets/js/models/neural-growth.js";
import {
  PATTERNS,
  DEFAULT_PATTERN,
  getPattern,
} from "../../assets/js/models/neural-growth/patterns.js";
import {
  captureCapabilities,
  defaultParameters,
  sanitizeParameters,
  validateModelDefinition,
} from "../../assets/js/core/model-contract.js";
import {
  ResonanceConfig,
  RESONANCE_PRESETS,
} from "../../assets/js/models/neural-growth/resonance-config.js";
import {
  PATTERN_PROFILES,
  UNCLASSIFIED_PROFILE,
  getPatternProfile,
} from "../../assets/js/models/neural-growth/pattern-profiles.js";
import { evaluatePatternHints } from "../../assets/js/models/neural-growth/pattern-hints.js";
import {
  computeStateMetrics,
  classifyPatternTraits,
  mergePatternProfiles,
} from "../../tools/probe-pattern-profiles.mjs";

const checkpoint = JSON.parse(
  await readFile(
    new URL("../../models/neural-growth/checkpoint.json", import.meta.url),
    "utf8",
  ),
);

function setup(context, { load = async () => checkpoint, failSize = 0, initialSize = 128 } = {}) {
  const previousDocument = globalThis.document;
  globalThis.document = { createElement: () => ({ width: 0, height: 0 }) };
  context.after(() => {
    globalThis.document = previousDocument;
  });
  const runtimes = [];
  const model = new NeuralGrowthModel({
    load,
    createRuntime: ({ size, seed }) => {
      if (size === failSize) throw new Error("Allocation failed");
      const runtime = {
        size,
        seed,
        steps: 0,
        generation: 1,
        setProtectionMask(cells) { this.protection = Uint8Array.from(cells); this.generation++; },
        restarts: 0,
        draws: 0,
        disturbances: [],
        disposed: false,
        step(count, options) {
          this.steps += count;
          this.lastStepOptions = options;
        },
        draw(canvas, options) {
          this.draws += 1;
          this.lastDrawOptions = options;
          canvas.paintedBy = this;
        },
        restart(value) {
          this.seed = value;
          this.steps = 0;
          this.restarts += 1;
          this.generation++;
        },
        disturb(...values) {
          this.disturbances.push(values);
        },
        clearBarrier() {
          this.barrierCleared = true;
        },
        dispose() {
          this.disposed = true;
        },
        getStats() {
          return {
            size: this.size,
            seed: this.seed,
            steps: this.steps,
            resources: { bytes: 123 },
          };
        },
      };
      runtimes.push(runtime);
      return runtime;
    },
  });
  const params = { ...defaultParameters(model), simulationSize: initialSize };
  const canvas = { width: 128, height: 128 };
  context.after(() => model.dispose());
  return { model, params, canvas, runtimes };
}

test("Growth declares explicit capture and modulation capabilities", () => {
  const model = new NeuralGrowthModel();
  validateModelDefinition(model);
  assert.equal(model.supportsModulation, true);
  assert.deepEqual(captureCapabilities(model), {
    png: true,
    gif: false,
    highResolution: true,
    savedRun: true,
  });
  assert.deepEqual(captureCapabilities({}), {
    png: true,
    gif: true,
    highResolution: true,
    savedRun: true,
  });
  assert.deepEqual(captureCapabilities({ usesInternalClock: true }), {
    png: true,
    gif: false,
    highResolution: true,
    savedRun: false,
  });
  assert.throws(
    () =>
      validateModelDefinition({
        ...model,
        controls: [],
        render() {},
        captureCapabilities: { gif: "false" },
      }),
    /Invalid capture/,
  );
});

test("redraws, palette, speed, rotation, topology, zoom, viewport and snapshots do not reset or advance state", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  model.step();
  model.disturb(12, 34);
  model.setClockRunning(true);
  await model.render(
    canvas,
    {
      ...params,
      palette: "spectral",
      displayFilter: "crisp",
      coordinateTransform: "spiral",
      twist: 45,
      growthSpeed: 60,
      rotation: 180,
      topology: "hexagonal",
      zoom: 2,
    },
    100,
  );
  canvas.width = 512;
  await model.render(canvas, params, 200);
  model.renderSnapshot({});
  assert.equal(runtimes.length, 1);
  assert.equal(runtimes[0].steps, 1);
  assert.equal(runtimes[0].restarts, 0);
  assert.deepEqual(runtimes[0].disturbances.map((call) => call.slice(0, 3)), [[12, 34, 8]]);
});

test("snapshots inherit the active viewport and preserve echo history", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, { ...params, zoom: 4 }, 0);
  Object.defineProperty(model, "effectivePan", { value: [0.2, -0.15] });
  model.renderSnapshot({});
  assert.equal(runtimes[0].lastDrawOptions.zoom, 4);
  assert.deepEqual(runtimes[0].lastDrawOptions.pan, [0.2, -0.15]);
  assert.equal(runtimes[0].lastDrawOptions.preserveEchoHistory, true);
  model.renderSnapshot({}, { zoom: 2, pan: [-0.1, 0.3] });
  assert.equal(runtimes[0].lastDrawOptions.zoom, 2);
  assert.deepEqual(runtimes[0].lastDrawOptions.pan, [-0.1, 0.3]);
});

test("resonance slider bounds match stored limits and the default pattern resets its seed", () => {
  const model = new NeuralGrowthModel();
  for (const key of [
    "stateInertia",
    "phaseSwirl",
    "angleWave",
    "perceptionDrift",
    "harmonicWarp",
    "coherentNoise",
  ]) {
    const definition = model.controls.find((control) => control.key === key);
    assert.equal(definition.min, model.normalizeStoredParameter(key, -100));
    assert.equal(definition.max, model.normalizeStoredParameter(key, 100));
    const steps = (definition.max - definition.min) / definition.step;
    assert.ok(Math.abs(steps - Math.round(steps)) < 1e-10);
    const sanitized = sanitizeParameters(model, { [key]: definition.max });
    assert.equal(sanitized[key], definition.max);
  }
  assert.equal(getPattern(DEFAULT_PATTERN).startup.seed, defaultParameters(model).seed);
  assert.deepEqual(model.parameterDefaultsForChange("pattern", DEFAULT_PATTERN), { seed: 1 });
});

test("default simulation size is 256 and pattern switching preserves simulation size", async () => {
  const model = new NeuralGrowthModel();
  const defaults = defaultParameters(model);
  assert.equal(defaults.simulationSize, 256);
  assert.equal(defaults.displayFilter, "smooth");
  assert.equal(defaults.coordinateTransform, "cartesian");
  assert.equal(defaults.twist, 0);
  assert.equal(defaults.disturbanceMode, "erase");
  assert.equal(defaults.dyeColor, "#00f0ff");
  assert.equal(defaults.barrierLock, "mask");

  // Pattern change should only default seed, NOT override simulationSize
  const patternDefaults = model.parameterDefaultsForChange("pattern", "bumpy-surface");
  assert.ok(patternDefaults);
  assert.equal(patternDefaults.simulationSize, undefined);
  assert.equal(typeof patternDefaults.seed, "number");
  assert.equal(patternDefaults.seed, 42);
});

test("coordinateTransform suggests smart defaults and forwards to runtime steps", async (context) => {
  const model = new NeuralGrowthModel();
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "spiral"), { twist: 35 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "vortex"), { twist: 0 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "wave"), { twist: 0 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "saddle"), { twist: 0 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "kaleidoscope"), { twist: 0 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "vortex_pair"), { twist: 0 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "voronoi"), { twist: 0 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "julia"), { twist: 0 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "dipole"), { twist: 0 });
  assert.deepEqual(model.parameterDefaultsForChange("coordinateTransform", "cartesian"), { twist: 0 });

  // Normalization
  assert.equal(model.normalizeStoredParameter("coordinateTransform", "wave"), "wave");
  assert.equal(model.normalizeStoredParameter("coordinateTransform", "saddle"), "saddle");
  assert.equal(model.normalizeStoredParameter("coordinateTransform", "kaleidoscope"), "kaleidoscope");
  assert.equal(model.normalizeStoredParameter("coordinateTransform", "vortex_pair"), "vortex_pair");
  assert.equal(model.normalizeStoredParameter("coordinateTransform", "voronoi"), "voronoi");
  assert.equal(model.normalizeStoredParameter("coordinateTransform", "unknown"), "cartesian");

  // Twist guidance for wave, saddle, kaleidoscope, vortex_pair, and voronoi
  const twistCtrl = model.controls.find((c) => c.key === "twist");
  assert.equal(twistCtrl.getGuidance(0, { coordinateTransform: "wave" }).tag, "horizontal");
  assert.equal(twistCtrl.getGuidance(25, { coordinateTransform: "wave" }).tag, "skewed wave");
  assert.equal(twistCtrl.getGuidance(0, { coordinateTransform: "saddle" }).tag, "orthogonal");
  assert.equal(twistCtrl.getGuidance(30, { coordinateTransform: "saddle" }).tag, "spiral saddle");
  assert.equal(twistCtrl.getGuidance(0, { coordinateTransform: "kaleidoscope" }).tag, "petal rotation");
  assert.equal(twistCtrl.getGuidance(45, { coordinateTransform: "kaleidoscope" }).tag, "petal rotation");
  assert.equal(twistCtrl.getGuidance(0, { coordinateTransform: "vortex_pair" }).tag, "balanced pair");
  assert.equal(twistCtrl.getGuidance(20, { coordinateTransform: "vortex_pair" }).tag, "co-rotating");
  assert.equal(twistCtrl.getGuidance(-20, { coordinateTransform: "vortex_pair" }).tag, "counter-spin");
  assert.equal(twistCtrl.getGuidance(0, { coordinateTransform: "voronoi" }).tag, "cellular eddies");
  assert.equal(twistCtrl.getGuidance(20, { coordinateTransform: "voronoi" }).tag, "island nodules");
  assert.equal(twistCtrl.getGuidance(-20, { coordinateTransform: "voronoi" }).tag, "capillary maze");

  // Softness guidance for voronoi and vortex_pair
  const softnessCtrl = model.controls.find((c) => c.key === "geometrySoftness");
  assert.equal(softnessCtrl.getGuidance(0.1, { coordinateTransform: "voronoi" }).tag, "macro islands");
  assert.equal(softnessCtrl.getGuidance(0.4, { coordinateTransform: "voronoi" }).tag, "organic cells");
  assert.equal(softnessCtrl.getGuidance(0.8, { coordinateTransform: "voronoi" }).tag, "micro cells");
  assert.equal(softnessCtrl.getGuidance(0.1, { coordinateTransform: "vortex_pair" }).tag, "tight poles");
  assert.equal(softnessCtrl.getGuidance(0.4, { coordinateTransform: "vortex_pair" }).tag, "split pair");
  assert.equal(softnessCtrl.getGuidance(0.8, { coordinateTransform: "vortex_pair" }).tag, "wide poles");

  // Pattern guidance across catalog categories
  const patternCtrl = model.controls.find((c) => c.key === "pattern");
  assert.equal(patternCtrl.getGuidance("mixed4c-439").tag, "inception");
  assert.equal(patternCtrl.getGuidance("membrane-field").tag, "organic");
  assert.equal(patternCtrl.getGuidance("bubbly-0101").tag, "vgg texture");

  assert.equal(model.onParameterChange("coordinateTransform", "spiral"), true);

  const { model: runModel, params, canvas, runtimes } = setup(context);
  await runModel.render(
    canvas,
    {
      ...params,
      coordinateTransform: "julia",
      twist: 30,
      rotation: 90,
      geometryStrength: 0.8,
      geometryCenterX: 0.25,
      geometryCenterY: -0.15,
      geometrySoftness: 0.4,
    },
    0,
  );
  runModel.step();
  assert.equal(runtimes[0].steps, 1);
  assert.equal(runtimes[0].lastStepOptions.coordinateTransform, "julia");
  assert.ok(Math.abs(runtimes[0].lastStepOptions.twist - (30 * Math.PI) / 180) < 1e-6);
  assert.ok(Math.abs(runtimes[0].lastStepOptions.rotation - (90 * Math.PI) / 180) < 1e-6);
  assert.equal(runtimes[0].lastStepOptions.geometryStrength, 0.8);
  assert.equal(runtimes[0].lastStepOptions.geometryCenterX, 0.25);
  assert.equal(runtimes[0].lastStepOptions.geometryCenterY, -0.15);
  assert.equal(runtimes[0].lastStepOptions.geometrySoftness, 0.4);
});

test("queueDisturbance and queueDisturbanceStroke bound queue depth and interpolate continuous strokes", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);

  model.queueDisturbance(10, 20, 6);
  assert.equal(runtimes[0].disturbances.length, 0);

  await model.render(canvas, params, 1);
  assert.equal(runtimes[0].disturbances.length, 1);
  assert.deepEqual(runtimes[0].disturbances[0], [10, 20, 6, "erase", { brushPattern: "soft", patternScale: 4 }]);

  runtimes[0].disturbances.length = 0;
  model.queueDisturbanceStroke(10, 10, 10, 30, 4);
  assert.equal(runtimes[0].disturbances.length, 0);
  await model.render(canvas, params, 2);
  assert.ok(runtimes[0].disturbances.length >= 5);
  assert.deepEqual(runtimes[0].disturbances[0].slice(0, 3), [10, 10, 4]);
  assert.deepEqual(
    runtimes[0].disturbances[runtimes[0].disturbances.length - 1].slice(0, 3),
    [10, 30, 4],
  );

  runtimes[0].disturbances.length = 0;
  for (let i = 0; i < 100; i += 1) {
    model.queueDisturbance(i, i, 4);
  }
  await model.render(canvas, params, 3);
  assert.equal(runtimes[0].disturbances.length, 64);
  assert.deepEqual(runtimes[0].disturbances[63].slice(0, 3), [99, 99, 4]);
});

test("brush strokes across a panned torus seam stay near the cursor", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  model.queueDisturbanceStroke(126, 64, 2, 64, 2);
  await model.render(canvas, params, 1);
  assert.deepEqual(runtimes[0].disturbances.map((call) => call.slice(0, 3)), [
    [126, 64, 2], [127, 64, 2], [0, 64, 2], [1, 64, 2], [2, 64, 2],
  ]);
  runtimes[0].disturbances.length = 0;
  model.queueDisturbanceStroke(64, 2, 64, 126, 2);
  await model.render(canvas, params, 2);
  assert.deepEqual(runtimes[0].disturbances.map((call) => call.slice(0, 3)), [
    [64, 2, 2], [64, 1, 2], [64, 0, 2], [64, 127, 2], [64, 126, 2],
  ]);
});

test("interactive brushes dispatch chromophore, shockwave, stasis freeze/thaw and flow grooming", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, { ...params, disturbanceMode: "dye", dyeColor: "#ff00a0" }, 0);
  model.queueDisturbance(15, 25, 8, "dye", { dyeColor: "#ff00a0" });
  await model.render(canvas, { ...params, disturbanceMode: "dye", dyeColor: "#ff00a0" }, 1);
  assert.equal(runtimes[0].disturbances.length, 1);
  assert.equal(runtimes[0].disturbances[0][0], 15);
  assert.equal(runtimes[0].disturbances[0][1], 25);
  assert.equal(runtimes[0].disturbances[0][2], 8);
  assert.equal(runtimes[0].disturbances[0][3], "dye");
  const { timestamp, ...brushOptions } = runtimes[0].disturbances[0][4];
  assert.ok(Number.isFinite(timestamp));
  assert.deepEqual(brushOptions, { dyeColor: [1, 0, 160 / 255], strokeAngle: 0, lockBarrier: true, brushPattern: "soft", patternScale: 4 });

  runtimes[0].disturbances.length = 0;
  await model.render(canvas, { ...params, disturbanceMode: "dye", dyeColor: "#ff00a0", barrierLock: "draw" }, 2);
  model.queueDisturbance(15, 25, 8, "dye", { dyeColor: "#ff00a0" });
  await model.render(canvas, { ...params, disturbanceMode: "dye", dyeColor: "#ff00a0", barrierLock: "draw" }, 3);
  assert.equal(runtimes[0].disturbances.length, 1);
  assert.equal(runtimes[0].disturbances[0][4].lockBarrier, false);

  runtimes[0].disturbances.length = 0;
  await model.render(canvas, { ...params, disturbanceMode: "shockwave" }, 4);
  model.queueDisturbance(30, 40, 12, "shockwave");
  await model.render(canvas, { ...params, disturbanceMode: "shockwave" }, 5);
  assert.equal(runtimes[0].disturbances.length, 1);
  assert.equal(runtimes[0].disturbances[0][3], "shockwave");

  runtimes[0].disturbances.length = 0;
  await model.render(canvas, { ...params, disturbanceMode: "freeze" }, 6);
  model.queueDisturbance(50, 50, 6, "freeze");
  await model.render(canvas, { ...params, disturbanceMode: "freeze" }, 7);
  assert.equal(runtimes[0].disturbances.length, 1);
  assert.equal(runtimes[0].disturbances[0][3], "freeze");

  runtimes[0].disturbances.length = 0;
  await model.render(canvas, { ...params, disturbanceMode: "thaw" }, 8);
  model.queueDisturbance(50, 50, 6, "thaw");
  await model.render(canvas, { ...params, disturbanceMode: "thaw" }, 9);
  assert.equal(runtimes[0].disturbances.length, 1);
  assert.equal(runtimes[0].disturbances[0][3], "thaw");

  runtimes[0].disturbances.length = 0;
  await model.render(canvas, { ...params, disturbanceMode: "groom" }, 10);
  model.queueDisturbanceStroke(10, 10, 20, 10, 4, "groom");
  await model.render(canvas, { ...params, disturbanceMode: "groom" }, 11);
  assert.ok(runtimes[0].disturbances.length > 0);
  assert.equal(runtimes[0].disturbances[0][3], "groom");
  assert.equal(runtimes[0].disturbances[0][4].strokeAngle, 0);

  model.clearBarrier();
  assert.equal(runtimes[0].barrierCleared, true);
});

test("seed resets once, grid replacement disposes once, and model switching retains state", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  model.step();
  const seeded = { ...params, seed: 42 };
  await model.render(canvas, seeded, 0);
  await model.render(canvas, seeded, 0);
  assert.equal(runtimes[0].restarts, 1);
  const larger = { ...seeded, simulationSize: 256 };
  await model.render(canvas, larger, 0);
  await model.render(canvas, larger, 0);
  assert.equal(runtimes.length, 2);
  assert.equal(runtimes[0].disposed, true);
  model.step();
  model.cancel();
  await model.render(canvas, larger, 0);
  assert.equal(runtimes[1].steps, 1);
  assert.equal(runtimes[1].restarts, 0);
});

test("only live ticks advance, pause rebases, and catch-up is bounded", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  const live = { advanceSimulation: true };
  await model.render(canvas, params, 0);
  model.setClockRunning(true);
  await model.render(canvas, params, 0, live);
  await model.render(canvas, params, 1 / 30, live);
  assert.equal(runtimes[0].steps, 1);
  await model.render(canvas, params, 20, live);
  assert.ok(runtimes[0].steps <= 4);
  const before = runtimes[0].steps;
  model.setClockRunning(false);
  await model.render(canvas, params, 50, live);
  model.setClockRunning(true);
  await model.render(canvas, params, 100, live);
  assert.equal(runtimes[0].steps, before);
  await model.render(canvas, params, 100 + 1 / 30, live);
  assert.equal(runtimes[0].steps, before + 1);
});

test("simulation clock preserves real-time rate down to 10 FPS and bounds catch-up below 10 FPS", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  const live = { advanceSimulation: true };
  const testParams = { ...params, growthSpeed: 30 };
  await model.render(canvas, testParams, 0);
  model.setClockRunning(true);
  await model.render(canvas, testParams, 0, live);

  // 10 FPS: 10 frames of 0.1s each -> exactly 1.0 second elapsed -> 30 steps
  for (let i = 1; i <= 10; i += 1) {
    await model.render(canvas, testParams, i * 0.1, live);
  }
  assert.equal(runtimes[0].steps, 30);

  // Pause and rebase
  model.setClockRunning(false);
  model.setClockRunning(true);
  await model.render(canvas, testParams, 10, live);
  const stepsAt10 = runtimes[0].steps;

  // 5 FPS: 5 frames of 0.2s each -> 1.0 second elapsed. Bounded to 3 steps/frame -> 15 steps
  for (let i = 1; i <= 5; i += 1) {
    await model.render(canvas, testParams, 10 + i * 0.2, live);
  }
  assert.equal(runtimes[0].steps - stepsAt10, 15);
});

test("simulation clock preserves fractional remainder across irregular frames and hitches", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  const live = { advanceSimulation: true };
  const testParams = { ...params, growthSpeed: 30 };
  await model.render(canvas, testParams, 0);
  model.setClockRunning(true);
  await model.render(canvas, testParams, 0, live);

  // Irregular frames:
  // Frame 1: 0.040s -> 0.040 * 30 = 1.2 steps. Executes 1 step, leaves 0.2 remainder.
  await model.render(canvas, testParams, 0.040, live);
  assert.equal(runtimes[0].steps, 1);

  // Frame 2: 0.060s later (t = 0.100s) -> 0.060 * 30 = 1.8 steps + 0.2 = 2.0 steps. Executes 2 steps.
  await model.render(canvas, testParams, 0.100, live);
  assert.equal(runtimes[0].steps, 3);

  // Long hitch: 1.05s later (t = 1.150s) -> 1.05 * 30 = 31.5 steps.
  // Executes max 3 steps (runtimes[0].steps becomes 6).
  // Discards 28 excess whole steps, preserves 0.5 fractional remainder.
  await model.render(canvas, testParams, 1.150, live);
  assert.equal(runtimes[0].steps, 6);

  // Next frame: 1/60s later (t = 1.150 + 0.0166667s) -> 0.5 steps + 0.5 remainder = 1.0 step! Executes 1 step.
  await model.render(canvas, testParams, 1.150 + 1 / 60, live);
  assert.equal(runtimes[0].steps, 7);
});



test("failed initialization is latched until explicit retry; stale loads cannot paint", async (context) => {
  let loads = 0;
  const { model, params, canvas } = setup(context, {
    load: async () => {
      loads += 1;
      if (loads === 1) throw new Error("Download failed");
      return checkpoint;
    },
  });
  await model.render(canvas, params, 0);
  await model.render(canvas, params, 1);
  assert.equal(loads, 1);
  assert.equal(canvas.paintedBy, undefined);
  assert.equal(model.isDynamic(params), false);
  model.restart();
  await model.render(canvas, params, 2);
  assert.equal(model.ready, true);
  assert.equal(loads, 2);
});

test("cancel during asynchronous loading cannot allocate or overwrite another route", async (context) => {
  let finish;
  const { model, params, canvas, runtimes } = setup(context, {
    load: () =>
      new Promise((resolve) => {
        finish = resolve;
      }),
  });
  const pending = model.render(canvas, params, 0);
  model.cancel();
  canvas.otherRoute = true;
  finish(checkpoint);
  assert.equal(await pending, null);
  assert.equal(runtimes.length, 0);
  assert.equal(canvas.paintedBy, undefined);
});

test("failed grid allocation retains the old state and does not loop", async (context) => {
  const { model, params, canvas, runtimes } = setup(context, { failSize: 256 });
  await model.render(canvas, params, 0);
  model.step();
  const larger = { ...params, simulationSize: 256 };
  await model.render(canvas, larger, 0);
  await model.render(canvas, larger, 0);
  assert.equal(runtimes.length, 1);
  assert.equal(runtimes[0].disposed, false);
  assert.equal(runtimes[0].steps, 1);
  assert.equal(canvas.paintedBy, runtimes[0]);
  assert.equal(model.lastError, "Allocation failed");
});

test("explicit retry replaces a failed runtime, including lost contexts", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  runtimes[0].draw = () => {
    throw new Error("Context lost");
  };
  runtimes[0].getStats = () => ({
    size: 128,
    steps: 0,
    contextLost: true,
    resources: { bytes: 123 },
  });
  await model.render(canvas, params, 1);
  assert.equal(model.lastError, "Context lost");
  model.restart();
  await model.render(canvas, params, 2);
  assert.equal(model.ready, true);
  assert.equal(runtimes.length, 2);
  assert.equal(runtimes[0].disposed, true);
});

// Adapter-only fixture. Actual release files are independently read and
// fingerprinted in neural-growth.test.mjs; these weights are never distributed.
const originalFixture = () => ({
  ...checkpoint,
  id: "membrane-field",
  name: "Membrane Field",
});

test("pattern catalog binds distinct validated files and rejects unknown IDs", () => {
  const model = new NeuralGrowthModel();
  const control = model.controls.find(({ key }) => key === "pattern");
  assert.equal(control.default, DEFAULT_PATTERN);
  assert.equal(new Set(PATTERNS.map(({ id }) => id)).size, PATTERNS.length);
  assert.equal(
    new Set(PATTERNS.map(({ checkpointUrl }) => checkpointUrl.href)).size,
    PATTERNS.length,
  );
  assert.match(getPattern(DEFAULT_PATTERN).technicalInfo.license, /CC-BY/);
  assert.match(
    getPattern("membrane-field").technicalInfo.title,
    /Organic Structures/,
  );
  assert.throws(() => getPattern("../checkpoint"), /Unknown/);
});

test("pattern replacement commits once, updates metadata, and caches weights lazily", async (context) => {
  const loads = [];
  const { model, params, canvas, runtimes } = setup(context, {
    load: async (_signal, pattern) => {
      loads.push(pattern.id);
      return pattern.id === DEFAULT_PATTERN ? checkpoint : originalFixture();
    },
  });
  await model.render(canvas, params, 0);
  model.step();
  const original = { ...params, pattern: "membrane-field" };
  await model.render(canvas, original, 100);
  await model.render(canvas, original, 101);
  assert.equal(runtimes.length, 2);
  assert.equal(runtimes[0].disposed, true);
  assert.equal(runtimes[1].steps, 0);
  assert.equal(model.activePattern, "membrane-field");
  assert.match(model.technicalInfo.title, /Membrane Field/);
  await model.render(canvas, params, 102);
  assert.equal(runtimes[1].disposed, true);
  assert.deepEqual(loads, [DEFAULT_PATTERN, "membrane-field"]);
  assert.match(model.technicalInfo.title, /Vesicle Study/);
});

test("failed pattern loads retain old state and metadata; returning to it never resets", async (context) => {
  let loads = 0;
  const { model, params, canvas, runtimes } = setup(context, {
    load: async (_signal, pattern) => {
      loads += 1;
      if (pattern.id !== DEFAULT_PATTERN)
        throw new Error("Pattern unavailable");
      return checkpoint;
    },
  });
  await model.render(canvas, params, 0);
  model.step();
  const original = { ...params, pattern: "membrane-field" };
  await model.render(canvas, original, 1);
  await model.render(canvas, original, 2);
  assert.equal(loads, 2);
  assert.equal(canvas.paintedBy, runtimes[0]);
  assert.equal(runtimes[0].disposed, false);
  assert.equal(model.activePattern, DEFAULT_PATTERN);
  await model.render(canvas, params, 3);
  assert.equal(model.ready, true);
  assert.equal(runtimes.length, 1);
  assert.equal(runtimes[0].steps, 1);
  assert.equal(runtimes[0].restarts, 0);
});

test("superseded pattern loads cannot allocate, reset or paint the retained field", async (context) => {
  let finish;
  let signal;
  const { model, params, canvas, runtimes } = setup(context, {
    load: async (abort, pattern) => {
      if (pattern.id === DEFAULT_PATTERN) return checkpoint;
      signal = abort;
      return new Promise((resolve) => {
        finish = resolve;
      });
    },
  });
  await model.render(canvas, params, 0);
  model.step();
  const pending = model.render(
    canvas,
    { ...params, pattern: "membrane-field" },
    1,
  );
  assert.equal(model.ready, false);
  assert.match(model.technicalInfo.title, /Vesicle Study/);
  assert.equal(model.onParameterChange("pattern", DEFAULT_PATTERN), true);
  assert.equal(model.onParameterChange("pattern", DEFAULT_PATTERN), false);
  assert.equal(signal.aborted, true);
  finish(originalFixture());
  assert.equal(await pending, null);
  await model.render(canvas, params, 2);
  assert.equal(runtimes.length, 1);
  assert.equal(runtimes[0].steps, 1);
  assert.equal(runtimes[0].disposed, false);
});

test("wrong checkpoint identity cannot be presented as an original pattern", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  await model.render(canvas, { ...params, pattern: "membrane-field" }, 1);
  assert.match(model.lastError, /does not match/);
  assert.equal(model.activePattern, DEFAULT_PATTERN);
  assert.equal(runtimes.length, 1);
  assert.equal(runtimes[0].disposed, false);
});

test("audio preset defaults to off while manual ripples and inspector remain independent", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  assert.equal(params.audioPreset, "off");
  assert.equal(Object.hasOwn(params, "audioSporeAmount"), false);
  assert.equal(Object.hasOwn(params, "audioRippleAmount"), false);
  await model.render(canvas, params, 0);
  assert.equal(model.triggerRipple(0, 0, 16, 0), true);
  assert.equal(model._activeRipples[0].x, 0);
  assert.equal(model._activeRipples[0].y, 0);
  assert.equal(model._activeRipples[0].radius, 16);
  assert.equal(model._activeRipples[0].amplitude, 0);
  for (let i = 0; i < 3; i++) model.triggerRipple(i, i, 16);
  assert.equal(model.triggerRipple(20, 20, 16, 1, {automatic: true}), false);
  model._activeRipples[1].automatic = true;
  model.triggerRipple(8, 9, 16);
  assert.equal(model._activeRipples.length, 4);
  assert.equal(model._activeRipples.some((r) => r.automatic), false);
  model.onParameterChange("channelView", "fast_signals");
  await model.render(canvas, model.parameters, 0.2);
  assert.equal(runtimes[0].lastDrawOptions.channelView, "fast_signals");
  model.queueDisturbance(20, 20, 10, "invert");
  model.step();
  assert.equal(runtimes[0].disturbances.at(-1)[3], "invert");
});

test("simulationSize options and normalization adapt dynamically to hardware capabilities", () => {
  // Constrained device (e.g. mobile or headless software WebGL with maxTextureSize 8192 or 2048)
  const constrainedModel = new NeuralGrowthModel({
    capabilities: { maxTextureSize: 8192 },
  });
  const constrainedSizes = constrainedModel.controls.find(
    (c) => c.key === "simulationSize",
  ).options.map((o) => o.value);
  assert.deepEqual(constrainedSizes, [128, 256]);
  assert.equal(constrainedModel.normalizeStoredParameter("simulationSize", 1024), 256);
  assert.equal(constrainedModel.normalizeStoredParameter("simulationSize", 512), 256);
  assert.equal(constrainedModel.normalizeStoredParameter("simulationSize", 256), 256);
  assert.equal(constrainedModel.normalizeStoredParameter("simulationSize", 128), 128);

  // High-DPI capable device (e.g. desktop GPU with maxTextureSize 16384 >= 16384)
  const capableModel = new NeuralGrowthModel({
    capabilities: { maxTextureSize: 16384 },
  });
  const capableControl = capableModel.controls.find(
    (c) => c.key === "simulationSize",
  );
  const capableSizes = capableControl.options.map((o) => o.value);
  assert.deepEqual(capableSizes, [128, 256, 512, 1024]);
  assert.equal(capableModel.normalizeStoredParameter("simulationSize", 1024), 1024);
  assert.equal(capableModel.normalizeStoredParameter("simulationSize", 512), 512);

  const ultraOption = capableControl.options.find((o) => o.value === 512);
  assert.equal(ultraOption.compute, "demanding");
  assert.ok(ultraOption.guidance.includes("262,144"));

  const megaOption = capableControl.options.find((o) => o.value === 1024);
  assert.equal(megaOption.compute, "demanding");
  assert.ok(megaOption.guidance.includes("1,048,576"));

  // Dynamic capabilities update
  constrainedModel.capabilities = { maxTextureSize: 16384 };
  const updatedSizes = constrainedModel.controls.find(
    (c) => c.key === "simulationSize",
  ).options.map((o) => o.value);
  assert.deepEqual(updatedSizes, [128, 256, 512, 1024]);
});

test("grid resizing preserves state via 2x2 tiling when runtime supports state transfer", async (context) => {
  const previousDocument = globalThis.document;
  globalThis.document = { createElement: () => ({ width: 0, height: 0 }) };
  context.after(() => {
    globalThis.document = previousDocument;
  });
  const runtimes = [];
  const model = new NeuralGrowthModel({
    load: async () => checkpoint,
    capabilities: { maxTextureSize: 16384 },
    createRuntime: ({ size, seed }) => {
      const runtime = {
        size,
        seed,
        steps: 0,
        restarts: 0,
        draws: 0,
        data: new Uint8Array(size * size * 12).fill(size === 128 ? 123 : 0),
        step(count) {
          this.steps += count;
        },
        draw() {
          this.draws += 1;
        },
        restart() {},
        readState() {
          return this.data;
        },
        writeState(data) {
          this.data = data;
        },
        dispose() {
          this.disposed = true;
        },
        getStats() {
          return { size: this.size, seed: this.seed, steps: this.steps, resources: { bytes: 100 } };
        },
      };
      runtimes.push(runtime);
      return runtime;
    },
  });
  const canvas = { width: 256, height: 256 };
  await model.render(canvas, { ...defaultParameters(model), simulationSize: 128 }, 0);
  model.step();
  assert.equal(runtimes[0].steps, 1);
  assert.equal(runtimes[0].data[0], 123);

  // Upgrade grid size to 256
  await model.render(canvas, { ...defaultParameters(model), simulationSize: 256 }, 0);
  assert.equal(runtimes.length, 2);
  assert.equal(runtimes[0].disposed, true);
  assert.equal(runtimes[1].size, 256);
  assert.equal(runtimes[1].steps, 1);
  assert.equal(runtimes[1].data.length, 256 * 256 * 12);
  assert.equal(runtimes[1].data[0], 123);
  assert.equal(runtimes[1].data[(128 * 256 + 128) * 12], 123);

  // Upgrade grid size to 1024 (tiling from 256)
  await model.render(canvas, { ...defaultParameters(model), simulationSize: 1024 }, 0);
  assert.equal(runtimes.length, 3);
  assert.equal(runtimes[1].disposed, true);
  assert.equal(runtimes[2].size, 1024);
  assert.equal(runtimes[2].steps, 1);
  assert.equal(runtimes[2].data.length, 1024 * 1024 * 12);
  assert.equal(runtimes[2].data[0], 123);
  assert.equal(runtimes[2].data[(512 * 1024 + 512) * 12], 123);
});

test("neural growth controls provide contextual guidance and dormant tap recovery", () => {
  const model = new NeuralGrowthModel();
  const controls = model.controls;

  // 1. Growth speed guidance
  const speedCtrl = controls.find((c) => c.key === "growthSpeed");
  assert.ok(speedCtrl && typeof speedCtrl.getGuidance === "function");
  assert.equal(speedCtrl.getGuidance(0).tag, "paused");
  assert.equal(speedCtrl.getGuidance(30).tag, "recommended");
  assert.equal(speedCtrl.getGuidance(60).tag, "active");
  assert.equal(speedCtrl.getGuidance(100).tag, "rapid");

  // 2. Coordinate transform options and tags
  const transformCtrl = controls.find((c) => c.key === "coordinateTransform");
  assert.ok(transformCtrl && Array.isArray(transformCtrl.options));
  const cartesianOpt = transformCtrl.options.find((o) => o.value === "cartesian");
  const spiralOpt = transformCtrl.options.find((o) => o.value === "spiral");
  assert.equal(cartesianOpt.tag, "recommended");
  assert.equal(spiralOpt.tag, "swirl");
  assert.ok(spiralOpt.guidance.includes("Logarithmic swirl"));

  // 3. Twist contextual guidance
  const twistCtrl = controls.find((c) => c.key === "twist");
  assert.ok(twistCtrl && typeof twistCtrl.getGuidance === "function");
  // In Cartesian mode: inactive
  assert.equal(twistCtrl.getGuidance(25, { coordinateTransform: "cartesian" }).tag, "inactive");
  // In Spiral mode: contextual ranges
  assert.equal(twistCtrl.getGuidance(5, { coordinateTransform: "spiral" }).tag, "gentle");
  assert.equal(twistCtrl.getGuidance(30, { coordinateTransform: "spiral" }).tag, "recommended");
  assert.equal(twistCtrl.getGuidance(55, { coordinateTransform: "spiral" }).tag, "vivid");
  assert.equal(twistCtrl.getGuidance(85, { coordinateTransform: "spiral" }).tag, "high shear");

  // 4. Disturbance mode guidance
  const modeCtrl = controls.find((c) => c.key === "disturbanceMode");
  assert.ok(modeCtrl && Array.isArray(modeCtrl.options));
  const eraseOpt = modeCtrl.options.find((o) => o.value === "erase");
  const noiseOpt = modeCtrl.options.find((o) => o.value === "noise");
  assert.equal(eraseOpt.tag, "clear");
  assert.equal(noiseOpt.tag, "re-seed");

  // 5. Channel inspector guidance
  const channelCtrl = controls.find((c) => c.key === "channelView");
  assert.ok(channelCtrl && Array.isArray(channelCtrl.options));
  const phenotypeOpt = channelCtrl.options.find((o) => o.value === "phenotype");
  const signalsOpt = channelCtrl.options.find((o) => o.value === "fast_signals");
  assert.equal(phenotypeOpt.tag, "recommended");
  assert.equal(signalsOpt.tag, "ch 4-6");

  // 6. Dormant check on model without runtime returns false
  assert.equal(model.isDormant(), false);
});

test("manual infuse and prune brushes dispatch without kick infusion dependency", () => {
  const model = new NeuralGrowthModel();
  const disturbances = [];
  model._runtime = {
    disturb: (x, y, r, mode, opts) => {
      disturbances.push({ x, y, r, mode, ...opts });
    },
  };
  model._needsRuntime = false;
  model._loadingPattern = false;
  model.lastError = null;

  // 1. Infuse brush queuing and draining
  model.queueDisturbance(64, 64, 16, "infuse");
  assert.equal(model._drainDisturbances(), true);
  assert.equal(disturbances.length, 1);
  assert.equal(disturbances[0].mode, "infuse");
  assert.equal(disturbances[0].strength, 1.2);

  // 2. Prune brush queuing and draining
  model.queueDisturbance(80, 90, 20, "prune");
  assert.equal(model._drainDisturbances(), true);
  assert.equal(disturbances.length, 2);
  assert.equal(disturbances[1].mode, "prune");
  assert.equal(disturbances[1].strength, 0.85);

  // 3. Removed automatic kick infusion and prune controls
  assert.equal(model.controls.find((c) => c.key === "kickInfusion"), undefined);
  assert.equal(model.controls.find((c) => c.key === "kickInfusionStrength"), undefined);
  assert.equal(model.controls.find((c) => c.key === "quietPruning"), undefined);
  assert.equal(model.controls.find((c) => c.key === "kickPruning"), undefined);
});

test("resonance controls support modulation matrix routing and parameter bounds", () => {
  const model = new NeuralGrowthModel();

  for (const key of [
    "stateInertia",
    "phaseSwirl",
    "angleWave",
    "perceptionDrift",
    "harmonicWarp",
    "coherentNoise",
  ]) {
    const ctrl = model.controls.find((c) => c.key === key);
    assert.ok(ctrl, `Control ${key} must exist`);
    assert.equal(ctrl.type, "range");
    assert.notEqual(ctrl.modulation, false, `${key} must support modulation`);
  }
  assert.equal(model.controls.find((c) => c.key === "latentMomentum"), undefined);

  // Bounds checks
  const inertiaCtrl = model.controls.find((c) => c.key === "stateInertia");
  assert.equal(inertiaCtrl.min, 0.0);
  assert.equal(inertiaCtrl.max, 0.95);

  const swirlCtrl = model.controls.find((c) => c.key === "phaseSwirl");
  assert.equal(swirlCtrl.min, -0.12);
  assert.equal(swirlCtrl.max, 0.12);

  const waveCtrl = model.controls.find((c) => c.key === "angleWave");
  assert.equal(waveCtrl.min, 0.0);
  assert.equal(waveCtrl.max, 1.2);

  const driftCtrl = model.controls.find((c) => c.key === "perceptionDrift");
  assert.equal(driftCtrl.min, -0.2);
  assert.equal(driftCtrl.max, 0.2);

  const warpCtrl = model.controls.find((c) => c.key === "harmonicWarp");
  assert.equal(warpCtrl.min, 0.0);
  assert.equal(warpCtrl.max, 1.0);

  const noiseCtrl = model.controls.find((c) => c.key === "coherentNoise");
  assert.equal(noiseCtrl.min, 0.0);
  assert.equal(noiseCtrl.max, 0.35);
});

test("brushRadius bounds and normalizes dynamically across simulation grid sizes", () => {
  const model = new NeuralGrowthModel({
    capabilities: { maxTextureSize: 16384 },
  });

  const brushControl = model.controls.find((c) => c.key === "brushRadius");
  assert.equal(brushControl.min, 4);
  assert.equal(brushControl.max, 256);
  assert.equal(brushControl.default, 16);

  // Normalization on default 256 grid: clamped to [4, 128]
  assert.equal(model.normalizeStoredParameter("brushRadius", 16), 16);
  assert.equal(model.normalizeStoredParameter("brushRadius", 4), 4);
  assert.equal(model.normalizeStoredParameter("brushRadius", 2), 4);
  assert.equal(model.normalizeStoredParameter("brushRadius", 100), 100);
  assert.equal(model.normalizeStoredParameter("brushRadius", 128), 128);
  assert.equal(model.normalizeStoredParameter("brushRadius", 200), 128);
  assert.equal(model.normalizeStoredParameter("brushRadius", NaN), 16);

  // Normalization when grid is 128: clamped to [4, 64]
  model._parameters.simulationSize = 128;
  assert.equal(model.normalizeStoredParameter("brushRadius", 100), 64);

  // Normalization when grid is 512: clamped to [4, 256]
  model._parameters.simulationSize = 512;
  assert.equal(model.normalizeStoredParameter("brushRadius", 200), 200);
  assert.equal(model.normalizeStoredParameter("brushRadius", 300), 256);

  // Normalization when grid is 1024: clamped to [4, 256]
  model._parameters.simulationSize = 1024;
  assert.equal(model.normalizeStoredParameter("brushRadius", 256), 256);
  assert.equal(model.normalizeStoredParameter("brushRadius", 400), 256);

  // onParameterChange updates brushRadius without restarting
  assert.equal(model.onParameterChange("brushRadius", 64), true);
  assert.equal(model.parameters.brushRadius, 64);
});

test("ResonanceConfig validates bounds and generates step uniforms", () => {
  const defaultConfig = new ResonanceConfig();
  assert.equal(defaultConfig.enabled, false);
  assert.equal(defaultConfig.stateInertia, 0.0);
  assert.equal(defaultConfig.phaseSwirl, 0.0);
  assert.equal(defaultConfig.angleWave, 0.0);
  assert.equal(defaultConfig.angleWaveFreq, 2);
  assert.equal(defaultConfig.perceptionDrift, 0.0);
  assert.equal(defaultConfig.harmonicWarp, 0.0);
  assert.equal(defaultConfig.coherentNoise, 0.0);

  // Disabled config returns zeroed/neutral uniforms
  const disabledUniforms = defaultConfig.toUniforms(150);
  assert.equal(disabledUniforms.resonanceActive, 0);
  assert.equal(disabledUniforms.stateInertia, 0.0);
  assert.equal(disabledUniforms.phaseSwirl, 0.0);
  assert.equal(disabledUniforms.angleWave, 0.0);
  assert.equal(disabledUniforms.perceptionPhase, 0.0);
  assert.equal(disabledUniforms.harmonicWarp, 0.0);
  assert.equal(disabledUniforms.warpFrequency, 1.5);
  assert.equal(disabledUniforms.coherentNoise, 0.0);
  assert.equal(disabledUniforms.stepSeed, 0);

  // Clamping of extreme values
  const clampedConfig = new ResonanceConfig({
    enabled: true,
    stateInertia: 1.5,
    phaseSwirl: -0.9,
    angleWave: 2.5,
    angleWaveFreq: 99,
    perceptionDrift: 0.99,
    harmonicWarp: 2.0,
    coherentNoise: 0.99,
  });
  assert.equal(clampedConfig.stateInertia, 0.95);
  assert.equal(clampedConfig.phaseSwirl, -0.12);
  assert.equal(clampedConfig.angleWave, 1.2);
  assert.equal(clampedConfig.angleWaveFreq, 6);
  assert.equal(clampedConfig.perceptionDrift, 0.2);
  assert.equal(clampedConfig.harmonicWarp, 1.0);
  assert.equal(clampedConfig.coherentNoise, 0.35);

  // Active uniform computation with warp frequency ramp, drift, and step seeds
  const activeConfig = new ResonanceConfig({
    enabled: true,
    stateInertia: 0.25,
    phaseSwirl: 0.04,
    angleWave: 0.3,
    angleWaveFreq: 3,
    perceptionDrift: 0.01,
    perceptionPhase: 0.1,
    harmonicWarp: 0.5,
    coherentNoise: 0.04,
  });
  const u0 = activeConfig.toUniforms(0);
  assert.equal(u0.resonanceActive, 1);
  assert.equal(u0.stateInertia, 0.25);
  assert.equal(u0.phaseSwirl, 0.04);
  assert.equal(u0.angleWave, 0.3);
  assert.equal(u0.angleWaveFreq, 3);
  assert.equal(u0.perceptionPhase, 0.1);
  assert.equal(u0.harmonicWarp, 0.5);
  assert.ok(Math.abs(u0.warpFrequency - (1.5 + (Math.PI * 2 - 1.5) * 0.5)) < 1e-10);
  assert.equal(u0.coherentNoise, 0.04);
  assert.equal(u0.stepSeed, 1013904223);

  const u50 = activeConfig.toUniforms(50);
  assert.ok(Math.abs(u50.perceptionPhase - (0.1 + 0.01 * 50)) < 1e-6);
  assert.notEqual(u50.stepSeed, u0.stepSeed);

  const maxWarp = new ResonanceConfig({ enabled: true, harmonicWarp: 1.0 }).toUniforms(0);
  assert.ok(Math.abs(maxWarp.warpFrequency - Math.PI * 2) < 1e-10);
});

test("RESONANCE_PRESETS are defined and within valid configuration bounds", () => {
  assert.ok(RESONANCE_PRESETS.off);
  assert.equal(RESONANCE_PRESETS.off.enabled, false);

  for (const key of [
    "breathing",
    "liquid_drift",
    "harmonic_pulse",
    "bio_storm",
    "crystalline",
  ]) {
    const preset = RESONANCE_PRESETS[key];
    assert.ok(preset, `Preset ${key} must exist`);
    assert.equal(preset.enabled, true);
    const config = new ResonanceConfig(preset);
    assert.equal(config.enabled, true);
    assert.ok(config.stateInertia >= 0.0 && config.stateInertia <= 0.95);
    assert.ok(config.phaseSwirl >= -0.12 && config.phaseSwirl <= 0.12);
    assert.ok(config.angleWave >= 0.0 && config.angleWave <= 1.2);
    assert.ok(config.perceptionDrift >= -0.2 && config.perceptionDrift <= 0.2);
    assert.ok(config.harmonicWarp >= 0.0 && config.harmonicWarp <= 1.0);
    assert.ok(config.coherentNoise >= 0.0 && config.coherentNoise <= 0.35);
  }
});

test("NeuralGrowthModel integrates temporal resonance controls, presets, and legacy migrations", async (t) => {
  const { model, params, canvas, runtimes } = setup(t);

  const modeControl = model.controls.find((c) => c.key === "resonanceMode");
  assert.ok(modeControl);
  assert.equal(modeControl.default, "off");
  assert.deepEqual(
    modeControl.options.map((option) => option.value),
    [
      "off",
      "breathing",
      "liquid_drift",
      "harmonic_pulse",
      "bio_storm",
      "crystalline",
      "custom",
    ],
  );

  // Normalization (including legacy preset names)
  assert.equal(model.normalizeStoredParameter("resonanceMode", "subtle"), "breathing");
  assert.equal(model.normalizeStoredParameter("resonanceMode", "full"), "harmonic_pulse");
  assert.equal(model.normalizeStoredParameter("resonanceMode", "liquid_drift"), "liquid_drift");
  assert.equal(model.normalizeStoredParameter("resonanceMode", "invalid"), "off");
  assert.equal(model.normalizeStoredParameter("stateInertia", 0.5), 0.5);
  assert.equal(model.normalizeStoredParameter("phaseSwirl", -0.04), -0.04);
  assert.equal(model.normalizeStoredParameter("angleWave", 0.65), 0.65);
  assert.equal(model.normalizeStoredParameter("perceptionDrift", 0.05), 0.05);
  assert.equal(model.normalizeStoredParameter("harmonicWarp", 0.7), 0.7);
  assert.equal(model.normalizeStoredParameter("coherentNoise", 0.1), 0.1);

  // parameterDefaultsForChange maps preset values and leaves echo untouched
  const breathingDefaults = model.parameterDefaultsForChange("resonanceMode", "breathing");
  assert.deepEqual(breathingDefaults, {
    stateInertia: 0.35,
    phaseSwirl: 0.025,
    angleWave: 0.18,
    perceptionDrift: 0,
    harmonicWarp: 0,
    coherentNoise: 0.015,
  });

  const harmonicDefaults = model.parameterDefaultsForChange("resonanceMode", "harmonic_pulse");
  assert.deepEqual(harmonicDefaults, {
    stateInertia: 0.15,
    phaseSwirl: 0.04,
    angleWave: 0.25,
    perceptionDrift: 0,
    harmonicWarp: 0.18,
    coherentNoise: 0.01,
  });

  // Switching preset via onParameterChange updates slider values
  model.onParameterChange("resonanceMode", "crystalline");
  assert.equal(model.parameters.resonanceMode, "crystalline");
  assert.equal(model.parameters.stateInertia, 0.55);
  assert.equal(model.parameters.phaseSwirl, -0.03);
  assert.equal(model.parameters.harmonicWarp, 0.22);

  // Modifying slider shifts mode to custom
  model.onParameterChange("perceptionDrift", 0.08);
  assert.equal(model.parameters.resonanceMode, "custom");
  assert.equal(model.parameters.perceptionDrift, 0.08);

  // _getResonanceConfig produces valid ResonanceConfig
  const customConfig = model._getResonanceConfig();
  assert.ok(customConfig instanceof ResonanceConfig);
  assert.equal(customConfig.enabled, true);
  assert.equal(customConfig.perceptionDrift, 0.08);

  // Initialize runtime via render
  await model.render(canvas, params, 0);
  const runtime = runtimes[0];
  assert.ok(runtime);

  // Manual step passes resonance configuration
  model.step();
  assert.ok(runtime.lastStepOptions);
  assert.ok(runtime.lastStepOptions.resonance instanceof ResonanceConfig);

  // Live simulation tick forwards resonance configuration
  model.setClockRunning(true);
  await model.render(canvas, { ...params, growthSpeed: 30 }, 0.0);
  await model.render(canvas, { ...params, growthSpeed: 30 }, 0.04, { advanceSimulation: true });
  assert.ok(runtime.lastStepOptions.resonance instanceof ResonanceConfig);

  // Reset to off zeros all six base fields and returns disabled config.
  model.onParameterChange("resonanceMode", "off");
  for (const key of [
    "stateInertia",
    "phaseSwirl",
    "angleWave",
    "perceptionDrift",
    "harmonicWarp",
    "coherentNoise",
  ]) {
    assert.equal(model.parameters[key], 0, key);
  }
  assert.equal(model._getResonanceConfig().enabled, false);

  // Zero edit while off stays off; nonzero edit flips to custom and activates.
  assert.equal(model.parameterDefaultsForChange("perceptionDrift", 0), null);
  model.onParameterChange("perceptionDrift", 0);
  assert.equal(model.parameters.resonanceMode, "off");
  assert.equal(model._getResonanceConfig().enabled, false);

  assert.deepEqual(
    model.parameterDefaultsForChange("coherentNoise", 0.05),
    { resonanceMode: "custom" },
  );
  model.onParameterChange("coherentNoise", 0.05);
  assert.equal(model.parameters.resonanceMode, "custom");
  assert.equal(model._getResonanceConfig().enabled, true);
  assert.equal(model._getResonanceConfig().coherentNoise, 0.05);

  // Effective (modulated) values enable resonance even when resonanceMode is "off".
  model.onParameterChange("resonanceMode", "off");
  const modulatedFromOff = model._getResonanceConfig({
    ...model.parameters,
    resonanceMode: "off",
    stateInertia: 0.3,
  });
  assert.equal(modulatedFromOff.enabled, true);
  assert.equal(modulatedFromOff.stateInertia, 0.3);

  // Near-zero effective values keep the fast-path disabled.
  assert.equal(
    model._getResonanceConfig({
      ...model.parameters,
      resonanceMode: "custom",
      stateInertia: 0,
      phaseSwirl: 0,
      angleWave: 0,
      perceptionDrift: 1e-7,
      harmonicWarp: 0,
      coherentNoise: 0,
    }).enabled,
    false,
  );

  // Legacy saved runs: "off" without latentMomentum zeros dormant fields and deletes legacy keys.
  const migratedOff = model.migrateStoredParameters({
    resonanceMode: "off",
    resonanceDrift: 0.05,
    resonanceFeedback: 0.4,
    resonanceNoise: 0.1,
    resonanceWarp: 0.2,
  });
  assert.equal(migratedOff.resonanceMode, "off");
  for (const key of ["resonanceDrift", "resonanceFeedback", "resonanceNoise", "resonanceWarp", "latentMomentum"]) {
    assert.equal(Object.hasOwn(migratedOff, key), false, key);
  }

  // Legacy "off" with nonzero latentMomentum preserves it into stateInertia and sets custom.
  const migratedMomentum = model.migrateStoredParameters({
    resonanceMode: "off",
    resonanceDrift: 0.05,
    resonanceFeedback: 0.4,
    resonanceNoise: 0.1,
    resonanceWarp: 0.2,
    latentMomentum: 0.4,
  });
  assert.equal(migratedMomentum.resonanceMode, "custom");
  assert.equal(migratedMomentum.stateInertia, 0.4);
  assert.equal(Object.hasOwn(migratedMomentum, "resonanceDrift"), false);
  assert.equal(Object.hasOwn(migratedMomentum, "latentMomentum"), false);

  // Legacy preset names map to new presets and merge feedback/momentum via max.
  const migratedSubtle = model.migrateStoredParameters({
    resonanceMode: "subtle",
    resonanceDrift: 0.01,
    resonanceFeedback: 0.2,
    latentMomentum: 0.35,
    resonanceNoise: 0.015,
    resonanceWarp: 0.1,
  });
  assert.equal(migratedSubtle.resonanceMode, "breathing");
  assert.equal(migratedSubtle.perceptionDrift, 0.01);
  assert.equal(migratedSubtle.stateInertia, 0.35);
  assert.equal(migratedSubtle.coherentNoise, 0.015);
  assert.equal(migratedSubtle.harmonicWarp, 0.1);

  const migratedFull = model.migrateStoredParameters({ resonanceMode: "full" });
  assert.equal(migratedFull.resonanceMode, "harmonic_pulse");

  const preservedCustom = model.migrateStoredParameters({
    resonanceMode: "custom",
    perceptionDrift: 0.05,
  });
  assert.equal(preservedCustom.perceptionDrift, 0.05);

  // Audio route migration prefers active resonanceFeedback over latentMomentum,
  // promotes active latentMomentum if feedback is "none", and preserves explicit stateInertia.
  assert.deepEqual(
    model.migrateAudioRoutes({
      resonanceDrift: { source: "audioLow", depth: 0.2 },
      resonanceFeedback: { source: "kick", depth: 0.5 },
      latentMomentum: { source: "audioMid", depth: 0.3 },
    }),
    {
      perceptionDrift: { source: "audioLow", depth: 0.2 },
      stateInertia: { source: "kick", depth: 0.5 },
    },
  );
  assert.deepEqual(
    model.migrateAudioRoutes({
      resonanceFeedback: { source: "none", depth: 0 },
      latentMomentum: { source: "audioMid", depth: 0.3 },
    }),
    {
      stateInertia: { source: "audioMid", depth: 0.3 },
    },
  );
  assert.deepEqual(
    model.migrateAudioRoutes({
      stateInertia: { source: "audioHigh", depth: 0.1 },
      resonanceFeedback: { source: "kick", depth: 0.5 },
    }),
    {
      stateInertia: { source: "audioHigh", depth: 0.1 },
    },
  );

  // LFO route migration prefers enabled legacy entry and preserves explicit stateInertia.
  assert.deepEqual(
    model.migrateLfoRoutes({
      resonanceNoise: { enabled: true, rate: 0.5 },
      resonanceFeedback: { enabled: false, rate: 0.2 },
      latentMomentum: { enabled: true, rate: 0.8 },
    }),
    {
      coherentNoise: { enabled: true, rate: 0.5 },
      stateInertia: { enabled: true, rate: 0.8 },
    },
  );
  assert.deepEqual(
    model.migrateLfoRoutes({
      stateInertia: { enabled: false, rate: 0.1 },
      latentMomentum: { enabled: true, rate: 0.8 },
    }),
    {
      stateInertia: { enabled: false, rate: 0.1 },
    },
  );

  // palettePhase documents Phenotype/Native RGB behavior.
  const phaseCtrl = model.controls.find((c) => c.key === "palettePhase");
  assert.match(phaseCtrl.help, /Phenotype/);
  assert.match(phaseCtrl.help, /Native RGB/);

  // Item 4: clamping at the same value while in breathing/harmonic_pulse does not flip to custom.
  model.onParameterChange("resonanceMode", "breathing");
  assert.equal(model.parameterDefaultsForChange("harmonicWarp", 0), null);
  model.onParameterChange("harmonicWarp", 0);
  assert.equal(model.parameters.resonanceMode, "breathing");
  model.onParameterChange("harmonicWarp", 0.2);
  assert.equal(model.parameters.resonanceMode, "custom");
});

test("NeuralGrowthModel integrates coordinate geometry controls (strength, center, softness)", () => {
  const model = new NeuralGrowthModel();
  const controls = model.controls;

  const strengthCtrl = controls.find((c) => c.key === "geometryStrength");
  assert.ok(strengthCtrl);
  assert.equal(strengthCtrl.default, 1.0);
  assert.equal(strengthCtrl.min, 0);
  assert.equal(strengthCtrl.max, 1);

  const centerXCtrl = controls.find((c) => c.key === "geometryCenterX");
  assert.ok(centerXCtrl);
  assert.equal(centerXCtrl.default, 0);
  assert.equal(centerXCtrl.min, -1);
  assert.equal(centerXCtrl.max, 1);

  const centerYCtrl = controls.find((c) => c.key === "geometryCenterY");
  assert.ok(centerYCtrl);
  assert.equal(centerYCtrl.default, 0);

  const softnessCtrl = controls.find((c) => c.key === "geometrySoftness");
  assert.ok(softnessCtrl);
  assert.equal(softnessCtrl.default, 0.25);

  // Normalization
  assert.equal(model.normalizeStoredParameter("geometryStrength", 0.5), 0.5);
  assert.equal(model.normalizeStoredParameter("geometryStrength", 2.5), 1.0);
  assert.equal(model.normalizeStoredParameter("geometryStrength", -0.5), 0.0);
  assert.equal(model.normalizeStoredParameter("geometryStrength", "invalid"), 1.0);

  assert.equal(model.normalizeStoredParameter("geometryCenterX", -0.75), -0.75);
  assert.equal(model.normalizeStoredParameter("geometryCenterX", 2.0), 1.0);
  assert.equal(model.normalizeStoredParameter("geometryCenterX", -2.0), -1.0);
  assert.equal(model.normalizeStoredParameter("geometryCenterX", "invalid"), 0.0);

  assert.equal(model.normalizeStoredParameter("geometryCenterY", 0.35), 0.35);
  assert.equal(model.normalizeStoredParameter("geometrySoftness", 0.8), 0.8);
  assert.equal(model.normalizeStoredParameter("geometrySoftness", -0.1), 0.0);
  assert.equal(model.normalizeStoredParameter("geometrySoftness", "invalid"), 0.25);

  // Guidance checks
  assert.equal(
    strengthCtrl.getGuidance(0.5, { coordinateTransform: "cartesian" }).tag,
    "inactive",
  );
  assert.equal(
    strengthCtrl.getGuidance(0.02, { coordinateTransform: "vortex" }).tag,
    "subtle",
  );
  assert.equal(
    strengthCtrl.getGuidance(0.3, { coordinateTransform: "vortex" }).tag,
    "balanced",
  );
  assert.equal(
    strengthCtrl.getGuidance(0.7, { coordinateTransform: "vortex" }).tag,
    "orbital",
  );
  assert.equal(
    strengthCtrl.getGuidance(0.95, { coordinateTransform: "vortex" }).tag,
    "full warp",
  );

  assert.equal(
    centerXCtrl.getGuidance(0.0, { coordinateTransform: "spiral" }).tag,
    "centered",
  );
  assert.equal(
    centerXCtrl.getGuidance(0.5, { coordinateTransform: "spiral" }).tag,
    "right",
  );
  assert.equal(
    centerXCtrl.getGuidance(-0.5, { coordinateTransform: "spiral" }).tag,
    "left",
  );

  assert.equal(
    softnessCtrl.getGuidance(0.02, { coordinateTransform: "dipole" }).tag,
    "sharp",
  );
  assert.equal(
    softnessCtrl.getGuidance(0.3, { coordinateTransform: "dipole" }).tag,
    "regularized",
  );
  assert.equal(
    softnessCtrl.getGuidance(0.7, { coordinateTransform: "dipole" }).tag,
    "feathered",
  );

  // onParameterChange
  assert.equal(model.onParameterChange("geometryStrength", 0.7), true);
  assert.equal(model.parameters.geometryStrength, 0.7);
  assert.equal(model.onParameterChange("geometryCenterX", 0.3), true);
  assert.equal(model.parameters.geometryCenterX, 0.3);
  assert.equal(model.onParameterChange("geometryCenterY", -0.4), true);
  assert.equal(model.parameters.geometryCenterY, -0.4);
  assert.equal(model.onParameterChange("geometrySoftness", 0.5), true);
  assert.equal(model.parameters.geometrySoftness, 0.5);

  // setGeometryCenter and resetGeometryCenter convenience helpers
  model.setGeometryCenter(0.42, -0.85);
  assert.equal(model.parameters.geometryCenterX, 0.42);
  assert.equal(model.parameters.geometryCenterY, -0.85);

  model.resetGeometryCenter();
  assert.equal(model.parameters.geometryCenterX, 0);
  assert.equal(model.parameters.geometryCenterY, 0);
});

test("palette cycling with slow phase drift configures controls, normalizes values and updates dynamics", () => {
  const model = new NeuralGrowthModel();
  const controls = model.controls;

  const paletteCtrl = controls.find((c) => c.key === "palette");
  assert.ok(paletteCtrl);
  const paletteValues = paletteCtrl.options.map((o) => o.value);
  assert.deepEqual(paletteValues, [
    "native",
    "spectral",
    "thermal",
    "neon",
    "ocean",
    "verdant",
  ]);

  const phaseCtrl = controls.find((c) => c.key === "palettePhase");
  assert.ok(phaseCtrl);
  assert.equal(phaseCtrl.min, 0);
  assert.equal(phaseCtrl.max, 360);
  assert.equal(phaseCtrl.default, 0);
  assert.equal(phaseCtrl.wrap, true);
  assert.equal(phaseCtrl.format, "degrees");
  assert.equal(phaseCtrl.getGuidance(0).tag, "aligned");
  assert.equal(phaseCtrl.getGuidance(45).tag, "45° shift");

  const speedCtrl = controls.find((c) => c.key === "paletteCycleSpeed");
  assert.ok(speedCtrl);
  assert.equal(speedCtrl.min, 0);
  assert.equal(speedCtrl.max, 1);
  assert.equal(speedCtrl.default, 0);
  assert.equal(speedCtrl.format, "percent");
  assert.equal(speedCtrl.getGuidance(0).tag, "stationary");
  assert.equal(speedCtrl.getGuidance(0.08).tag, "slow drift");
  assert.equal(speedCtrl.getGuidance(0.3).tag, "flowing");
  assert.equal(speedCtrl.getGuidance(0.8).tag, "rapid");

  // Normalization
  assert.equal(model.normalizeStoredParameter("palette", "thermal"), "thermal");
  assert.equal(model.normalizeStoredParameter("palette", "neon"), "neon");
  assert.equal(model.normalizeStoredParameter("palette", "ocean"), "ocean");
  assert.equal(model.normalizeStoredParameter("palette", "verdant"), "verdant");
  assert.equal(model.normalizeStoredParameter("palette", "invalid"), "native");

  assert.equal(model.normalizeStoredParameter("palettePhase", 180), 180);
  assert.equal(model.normalizeStoredParameter("palettePhase", 450), 90);
  assert.equal(model.normalizeStoredParameter("palettePhase", -90), 270);
  assert.equal(model.normalizeStoredParameter("palettePhase", "invalid"), 0);

  assert.equal(model.normalizeStoredParameter("paletteCycleSpeed", 0.05), 0.05);
  assert.equal(model.normalizeStoredParameter("paletteCycleSpeed", 1.5), 1.0);
  assert.equal(model.normalizeStoredParameter("paletteCycleSpeed", -0.5), 0.0);
  assert.equal(model.normalizeStoredParameter("paletteCycleSpeed", "invalid"), 0.0);

  // onParameterChange
  assert.equal(model.onParameterChange("palette", "thermal"), true);
  assert.equal(model.parameters.palette, "thermal");
  assert.equal(model.onParameterChange("palettePhase", 120), true);
  assert.equal(model.parameters.palettePhase, 120);
  assert.equal(model.onParameterChange("paletteCycleSpeed", 0.1), true);
  assert.equal(model.parameters.paletteCycleSpeed, 0.1);

  // isDynamic activation via paletteCycleSpeed
  assert.equal(
    model.isDynamic({
      growthSpeed: 0,
      paletteCycleSpeed: 0.05,
    }),
    true,
  );
  assert.equal(
    model.isDynamic({
      growthSpeed: 0,
      paletteCycleSpeed: 0,
    }),
    false,
  );
});

test("temporal echoes configure controls, normalize values, and update dynamics", () => {
  const model = new NeuralGrowthModel();
  const controls = model.controls;

  const decayCtrl = controls.find((c) => c.key === "echoDecay");
  assert.ok(decayCtrl);
  assert.equal(decayCtrl.min, 0);
  assert.equal(decayCtrl.max, 0.98);
  assert.equal(decayCtrl.step, 0.02);
  assert.equal(decayCtrl.default, 0.0);
  assert.equal(decayCtrl.format, "percent");
  assert.equal(decayCtrl.getGuidance(0).tag, "disabled");
  assert.equal(decayCtrl.getGuidance(0.2).tag, "subtle wake");
  assert.equal(decayCtrl.getGuidance(0.6).tag, "comet wake");
  assert.equal(decayCtrl.getGuidance(0.9).tag, "phosphor dream");

  const driftCtrl = controls.find((c) => c.key === "echoDrift");
  assert.ok(driftCtrl);
  assert.equal(driftCtrl.min, -1);
  assert.equal(driftCtrl.max, 1);
  assert.equal(driftCtrl.step, 0.05);
  assert.equal(driftCtrl.default, 0.25);
  assert.equal(driftCtrl.getGuidance(0).tag, "stationary");
  assert.equal(driftCtrl.getGuidance(0.5).tag, "downstream");
  assert.equal(driftCtrl.getGuidance(-0.5).tag, "counter-stream");

  const modeCtrl = controls.find((c) => c.key === "echoMode");
  assert.ok(modeCtrl);
  assert.deepEqual(
    modeCtrl.options.map((o) => o.value),
    ["field_advection", "radial_bloom", "linear_drift"],
  );

  const styleCtrl = controls.find((c) => c.key === "echoStyle");
  assert.ok(styleCtrl);
  assert.deepEqual(
    styleCtrl.options.map((o) => o.value),
    ["phosphor", "mist"],
  );

  // Normalization
  assert.equal(model.normalizeStoredParameter("echoDecay", 0.7), 0.7);
  assert.equal(model.normalizeStoredParameter("echoDecay", 1.5), 0.98);
  assert.equal(model.normalizeStoredParameter("echoDecay", -0.5), 0.0);
  assert.equal(model.normalizeStoredParameter("echoDecay", "invalid"), 0.0);

  assert.equal(model.normalizeStoredParameter("echoDrift", 0.4), 0.4);
  assert.equal(model.normalizeStoredParameter("echoDrift", 2.0), 1.0);
  assert.equal(model.normalizeStoredParameter("echoDrift", -2.0), -1.0);
  assert.equal(model.normalizeStoredParameter("echoDrift", "invalid"), 0.25);

  assert.equal(model.normalizeStoredParameter("echoMode", "radial_bloom"), "radial_bloom");
  assert.equal(model.normalizeStoredParameter("echoMode", "linear_drift"), "linear_drift");
  assert.equal(model.normalizeStoredParameter("echoMode", "invalid"), "field_advection");

  assert.equal(model.normalizeStoredParameter("echoStyle", "mist"), "mist");
  assert.equal(model.normalizeStoredParameter("echoStyle", "invalid"), "phosphor");

  // onParameterChange
  assert.equal(model.onParameterChange("echoDecay", 0.8), true);
  assert.equal(model.parameters.echoDecay, 0.8);
  assert.equal(model.onParameterChange("echoDrift", -0.3), true);
  assert.equal(model.parameters.echoDrift, -0.3);
  assert.equal(model.onParameterChange("echoMode", "radial_bloom"), true);
  assert.equal(model.parameters.echoMode, "radial_bloom");
  assert.equal(model.onParameterChange("echoStyle", "mist"), true);
  assert.equal(model.parameters.echoStyle, "mist");

  // isDynamic activation via echoDecay
  assert.equal(
    model.isDynamic({
      growthSpeed: 0,
      echoDecay: 0.5,
    }),
    true,
  );
  assert.equal(
    model.isDynamic({
      growthSpeed: 0,
      echoDecay: 0,
    }),
    false,
  );
});

test("retired audio settings and legacy presets are dropped without enabling new effects or moving the viewport", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  const retired = {
    audioProfile: "dynamic",
    beatShockwave: "on",
    shockwaveIntensity: 1,
    acousticInjection: "dye",
    acousticThreshold: 0.2,
    acousticPosition: "center",
    cameraBreathing: "punchy",
    cameraReactivity: 1,
    audioRippleAmount: 0.9,
    audioSporeAmount: 0.08,
  };
  const restored = sanitizeParameters(model, {
    ...params,
    ...retired,
    audioPreset: "kick-spore",
    zoom: 2,
  });
  for (const key of Object.keys(retired))
    assert.equal(Object.hasOwn(restored, key), false, key);
  assert.equal(restored.audioPreset, "off");
  assert.equal(sanitizeParameters(model, { audioPreset: "kick" }).audioPreset, "kick");
  await model.render(canvas, restored, 0);
  assert.equal(model.effectiveZoom, 2);
  assert.deepEqual(model.effectivePan, [0, 0]);
  assert.deepEqual(runtimes[0].disturbances, []);
});

test("audio frames never dispatch automatic spores or ripples; recovery spores drain only on clocked simulation renders", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, { ...params, rotation: 10.125, palettePhase: 12.25 }, 0);
  assert.equal(model.parameters.rotation, 10.125);
  assert.equal(model.parameters.palettePhase, 12.25);
  model.setClockRunning(true);
  const now = performance.now();
  const levels = { generation: 1, beatId: 1, hasSignal: true, beatStrength: 1, onsetTimestamp: now };
  model.onAudioFrame(levels, now, params);
  model.onAudioFrame({ ...levels, beatId: 2, onsetTimestamp: now + 10 }, now + 10, params);
  assert.equal(model._audioResponse.active.length, 0);
  assert.equal(model._activeRipples?.length || 0, 0);
  assert.equal(model._audioResponse.queueRecovery(now, 0.5, 0.5), true);
  await model.render(canvas, { ...params, automaticRecovery: true }, 0.1);
  assert.equal(runtimes[0].disturbances.length, 0);
  model.notePointerInteraction(true);
  assert.equal(model._audioResponse.active.length, 0);
  model.notePointerInteraction(false);
  assert.equal(model._audioResponse.queueRecovery(now + 20, 0.5, 0.5), false);
  model.setClockRunning(false);
  assert.equal(model._activeRipples?.length || 0, 0);
});

test("Kick and multi-band audio presets trigger display-only ripples, steady echo holds, and clean up safely", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, { ...params, audioPreset: "kick" }, 0);
  model.setClockRunning(true);
  const t0 = 1000;
  const baseLevels = {
    generation: 2,
    beatId: 3,
    hasSignal: true,
    beatStrength: 0,
    kick: 0.4,
    low: 0.8,
    mid: 0.2,
    high: 0.1,
    onsetTimestamp: t0,
  };
  // First frame primes beatId/generation without a phantom ripple.
  model.onAudioFrame(baseLevels, t0, () => ({ ...params, audioPreset: "kick" }), true);
  assert.equal(model._activeRipples?.length || 0, 0);

  // Stale or non-finite onsetTimestamp is ignored.
  model.onAudioFrame(
    { ...baseLevels, beatId: 4, onsetTimestamp: -Infinity },
    t0 + 20,
    () => ({ ...params, audioPreset: "kick" }),
    true,
  );
  assert.equal(model._activeRipples?.length || 0, 0);

  // Fresh rising beatId fires ripple using lastBeat.strength fallback and holds steady echoDecay.
  model.onAudioFrame(
    { ...baseLevels, beatId: 5, onsetTimestamp: t0 + 40 },
    t0 + 50,
    () => ({ ...params, audioPreset: "kick" }),
    true,
    { beatId: 5, strength: 0.9 },
  );
  assert.equal(model._activeRipples.length, 1);
  assert.equal(model._activeRipples[0].automatic, true);
  assert.ok(model.isDynamic({ ...params, growthSpeed: 0, echoDecay: 0 }));

  // After 200ms within the hold window, echoHoldDecay remains steady (no double-exponential collapse).
  model.onAudioFrame(
    { ...baseLevels, beatId: 5, kick: 0, hasSignal: false },
    t0 + 250,
    () => ({ ...params, audioPreset: "kick" }),
    true,
  );
  assert.equal(model.getAudioEffectDiagnostics().echoHoldDecay, 0.91);
  assert.ok(model.getAudioEffectDiagnostics().echoHoldRemainingMs > 0);
  await model.render(canvas, { ...params, audioPreset: "kick", echoDecay: 0 }, 0.1);
  assert.equal(runtimes[0].lastDrawOptions.echoDecay, 0.91);
  assert.ok(runtimes[0].lastDrawOptions.echoChroma > 0.05);
  assert.ok(runtimes[0].lastDrawOptions.zoom > 1);
  assert.equal(runtimes[0].disturbances.length, 0);

  // low_breath produces visible zoom/echo response on default cartesian geometry.
  model.onAudioFrame(
    { ...baseLevels, beatId: 5, low: 0.9 },
    t0 + 260,
    () => ({ ...params, audioPreset: "low_breath", coordinateTransform: "cartesian" }),
    true,
  );
  assert.equal(model._activeRipples.length, 0); // preset switch cleared auto ripples
  model.onAudioFrame(
    { ...baseLevels, beatId: 5, low: 0.9 },
    t0 + 280,
    () => ({ ...params, audioPreset: "low_breath", coordinateTransform: "cartesian" }),
    true,
  );
  assert.ok(model.getAudioEffectDiagnostics().zoomPulse > 0.04);
  assert.ok(model.getAudioEffectDiagnostics().echoHoldDecay >= 0.84);

  // Missing beatId is handled gracefully without throwing.
  model.onAudioFrame(
    { generation: 2, hasSignal: true, low: 0.5 },
    t0 + 300,
    () => ({ ...params, audioPreset: "kick" }),
    true,
  );
  // cancelAudio clears transient pulses and _lastEchoTime.
  model.cancelAudio({ reason: "test-stop" });
  assert.equal(model.getAudioEffectDiagnostics().echoHoldDecay, 0);
  assert.equal(model._lastEchoTime, null);

  // Item 3c-A: _nativeProjectionReliable requires palette === "native".
  model.parameters.palette = "spectral";
  model.parameters.palettePhase = 0;
  model.parameters.channelView = "phenotype";
  assert.equal(model._nativeProjectionReliable(), false);
  model.parameters.palette = "native";
  assert.equal(model._nativeProjectionReliable(), true);
});

test("legacy guidance parameters are ignored while pure NCA state and temporal controls remain usable", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  const retired = {
    dreamEnabled: "on", dreamStrength: 1, dreamCadence: 1,
    targetLayer: "mixed_7b", targetChannel: 1800,
    dreamJitter: "on", dreamTvWeight: 0.02, dreamChroma: 1,
  };
  const restored = sanitizeParameters(model, { ...params, ...retired, latentMomentum: 0.4 });
  for (const key of Object.keys(retired)) assert.equal(Object.hasOwn(restored, key), false, key);
  assert.equal(restored.stateInertia, 0.4);
  assert.equal(restored.resonanceMode, "custom");
  await model.render(canvas, restored, 0);
  model.step();
  assert.equal(runtimes[0].steps, 1);
  assert.equal(runtimes[0].lastStepOptions.resonance.stateInertia, 0.4);
  assert.equal(Object.hasOwn(runtimes[0].lastStepOptions, "latentMomentum"), false);
  for (const key of Object.keys(retired)) assert.equal(Object.hasOwn(runtimes[0].lastStepOptions, key), false, key);
});

test("automatic recovery is a boolean opt-in and old runs keep it disabled", () => {
  const model = new NeuralGrowthModel();
  const control = model.controls.find(({ key }) => key === "automaticRecovery");
  assert.equal(control.type, "toggle");
  assert.equal(control.default, false);
  assert.equal(
    sanitizeParameters(model, { audioProfile: "dynamic" }).automaticRecovery,
    false,
  );
  assert.equal(
    sanitizeParameters(model, { automaticRecovery: true }).automaticRecovery,
    true,
  );
  assert.equal(
    sanitizeParameters(model, { automaticRecovery: "false" }).automaticRecovery,
    false,
  );
  assert.equal(
    sanitizeParameters(model, { automaticRecovery: "yes" }).automaticRecovery,
    false,
  );
});

test("monitoring remains active when recovery is off; opt-in queues bounded recovery without direct GPU writes", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  const runtime = runtimes[0];
  runtime.steps = 100;
  model._vitalityActiveSeconds = 5;
  model.setClockRunning(true);
  let collapsed = false;
  runtime.monitorVitality = () => ({
    generation: runtime.generation,
    steps: runtime.steps++,
    activeSeconds: 5,
    rgbContrast: collapsed ? 0.001 : 0.1,
    hiddenEnergy: collapsed ? 0.001 : 0.2,
    hiddenDelta: collapsed ? 0 : 0.01,
    clipping: 0,
    rgbDelta: 0,
    coverage: 1,
    eligible: new Uint8Array(1024).fill(255),
  });
  for (let i = 0; i < 4; i++) model._monitorVitality(i * 500);
  collapsed = true;
  for (let i = 4; i < 7; i++) model._monitorVitality(i * 500);
  assert.equal(model.vitalityStatus, "collapsed");
  assert.equal(model._audioResponse.active.length, 0);
  model.onParameterChange("automaticRecovery", true);
  for (let i = 0; i < 3; i++) model._monitorVitality(20000 + i * 500);
  assert.equal(model._audioResponse.active.length, 2);
  assert.equal(model._queuedDisturbances.length, 0);
  assert.equal(runtime.disturbances.length, 0);
  model.onAudioFrame(
    { hasSignal: false, generation: 1, beatId: 0 },
    4016,
    params,
  );
  assert.equal(
    model._audioResponse.active.length,
    2,
    "Audio silence must not cancel independent recovery",
  );
  model.onAudioFrame({}, 4017, params, false);
  assert.equal(model._audioResponse.active.length, 2, "Turning audio analysis off must preserve recovery");
  const now = performance.now();
  model._audioResponse.lastStep = now - 16;
  for (const spore of model._audioResponse.active) spore.start = now - 100;
  await model.render(canvas, { ...params, automaticRecovery: true }, 0.1, {
    advanceSimulation: true,
  });
  assert.equal(runtime.disturbances.length, 0, "No rescue dose without an NCA update");
  await model.render(canvas, { ...params, automaticRecovery: true }, 0.2, { advanceSimulation: true });
  assert.ok(runtime.disturbances.length > 0);
  assert.equal(runtime.disturbances[0][3], "seed");
  assert.equal(runtime.disturbances[0][4].automatic, true);
  assert.equal(runtime.disturbances[0][4].lockBarrier, true);
  model.onParameterChange("rotation", 45);
  assert.equal(model._audioResponse.active.length, 0);
  assert.ok(model._vitalityWatchdog.manualUntil > performance.now() + 7900);
  model._audioResponse.queueRecovery(performance.now(), .5, .5);
  await model.render(canvas, params, .2);
  assert.equal(model._audioResponse.active.length, 0, "Restored disabled settings must cancel pending recovery");
  model.setClockRunning(false);
  assert.equal(model._audioResponse.active.length, 0);
});

test("manual erase protection survives grid resizing and clears only through paint, reset or explicit action", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  model.queueDisturbance(0, 0, 12, "erase");
  assert.ok(model._recoveryIntent.cells.some(Boolean));
  assert.ok(model._vitalityWatchdog.manualUntil > performance.now() + 7900);
  await model.render(canvas, { ...params, simulationSize: 256 }, 0);
  assert.equal(model._recoveryIntent.allows(0.01, 0.01), false);
  assert.equal(model._recoveryIntent.allows(0.51, 0.51), false);
  assert.deepEqual(
    [...runtimes[1].protection],
    [...model._recoveryIntent.cells],
  );
  model.queueDisturbance(4, 4, 12, "noise");
  assert.equal(model._recoveryIntent.allows(0.015, 0.015), true);
  assert.ok(model._recoveryIntent.cells.some(Boolean));
  model.clearRecoveryProtection();
  assert.equal(model._recoveryIntent.cells.some(Boolean), false);
  model.queueDisturbance(50, 50, 12, "erase");
  model.restart();
  assert.equal(model._recoveryIntent.cells.some(Boolean), false);
  assert.equal(model._vitalityActiveSeconds, 0);
});

test("explicit context-loss retry clears CPU intent without uploading into the lost runtime", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  model.queueDisturbance(20, 20, 10, "erase");
  const lost = runtimes[0];
  lost.lost = true;
  lost.setProtectionMask = () => {
    throw new Error("Must not upload into a lost context");
  };
  model._fail(new Error("The WebGL context was lost"));
  assert.doesNotThrow(() => model.restart());
  assert.equal(model._recoveryIntent.cells.some(Boolean), false);
  await model.render(canvas, params, 0);
  assert.equal(model.ready, true);
  assert.equal(runtimes.length, 2);
  assert.equal(lost.disposed, true);
});

test("paused redraws synchronize geometry controls without advancing or reading state", async (context) => {
  const { model, params, canvas, runtimes } = setup(context);
  await model.render(canvas, params, 0);
  const runtime = runtimes[0];
  runtime.readState = () =>
    assert.fail("Paused geometry sync must not read state");
  for (const coordinateTransform of ["spiral", "kaleidoscope", "voronoi"]) {
    await model.render(
      canvas,
      {
        ...params,
        coordinateTransform,
        twist: 89,
        rotation: 120,
        geometryStrength: 0.5,
        geometryCenterX: 0.125,
        geometryCenterY: -0.25,
        geometrySoftness: 0.8,
        foldCount: 9,
        topology: "hexagonal",
      },
      1,
    );
    assert.equal(runtime.steps, 0);
    assert.equal(
      runtime.lastStepOptions.coordinateTransform,
      coordinateTransform,
    );
    assert.equal(runtime.lastStepOptions.twist, (89 * Math.PI) / 180);
    assert.equal(runtime.lastStepOptions.rotation, (120 * Math.PI) / 180);
    assert.equal(runtime.lastStepOptions.geometryStrength, 0.5);
    assert.equal(runtime.lastStepOptions.geometryCenterX, 0.125);
    assert.equal(runtime.lastStepOptions.geometryCenterY, -0.25);
    assert.equal(runtime.lastStepOptions.geometrySoftness, 0.8);
    assert.equal(runtime.lastStepOptions.foldCount, 9);
    assert.equal(runtime.lastStepOptions.topology, "hexagonal");
  }
  const twist = model.controls.find((c) => c.key === "twist");
  for (const degrees of [-90, 0, 90]) {
    const guidance = twist.getGuidance(degrees, {
      coordinateTransform: "kaleidoscope",
      foldCount: 9,
    });
    assert.match(guidance.text, /Rotates.*Folds controls the petal count/);
    assert.doesNotMatch(guidance.text, /Modulates.*count/);
  }
});

test("pattern profiles validate across all 161 catalog entries and fall back cleanly for custom checkpoints", () => {
  const validForm = new Set(["directional", "organic", "sparse", "unknown"]);
  const validColor = new Set(["neutral", "balanced", "bright", "high_chroma", "unknown"]);
  const validWarp = new Set(["resilient", "moderate", "delicate", "unknown"]);
  const validMotion = new Set(["settled", "lively", "unknown"]);
  const validSource = new Set(["measured", "curated", "unclassified"]);

  assert.equal(Object.keys(PATTERN_PROFILES).length, PATTERNS.length);
  for (const pattern of PATTERNS) {
    const profile = getPatternProfile(pattern.id);
    assert.ok(validForm.has(profile.form), `${pattern.id} form: ${profile.form}`);
    assert.ok(validColor.has(profile.color), `${pattern.id} color: ${profile.color}`);
    assert.ok(validWarp.has(profile.warpTolerance), `${pattern.id} warp: ${profile.warpTolerance}`);
    assert.ok(validMotion.has(profile.motion), `${pattern.id} motion: ${profile.motion}`);
    assert.ok(validSource.has(profile.source), `${pattern.id} source: ${profile.source}`);
    assert.notEqual(profile.source, "unclassified", `${pattern.id} should be classified`);
  }
  assert.equal(getPatternProfile("custom:user-123"), UNCLASSIFIED_PROFILE);
  assert.equal(getPatternProfile("nonexistent-pattern"), UNCLASSIFIED_PROFILE);
  assert.equal(getPatternProfile(null), UNCLASSIFIED_PROFILE);
  assert.equal(Object.isFrozen(PATTERN_PROFILES), true);
});

test("evaluatePatternHints prioritizes one calm heads-up per slot from base parameters", () => {
  const delicate = {
    form: "directional",
    color: "bright",
    warpTolerance: "delicate",
    motion: "settled",
    source: "measured",
    stats: { meanSat: 0.08 },
  };
  const hints = evaluatePatternHints(delicate, {
    resonanceMode: "crystalline",
    harmonicWarp: 0.22,
    perceptionDrift: 0.02,
    angleWave: 0.6,
    palette: "native",
    audioPreset: "kick",
    channelView: "fast_signals",
    coordinateTransform: "cartesian",
    echoDecay: 0,
  });
  assert.match(hints.pattern, /Rough guide:/);
  assert.match(hints.pattern, /Often pairs well with:/);
  assert.equal(hints.temporal.tag, "heads-up");
  assert.match(hints.temporal.text, /Harmonic Warp/);
  assert.equal(hints.audio.tag, "heads-up");
  assert.match(hints.audio.text, /Phenotype/);
  assert.equal(hints.display.tag, "heads-up");
  assert.match(hints.display.text, /Native RGB/);

  // Neutral low-sat native hue shift note fires in Phenotype view.
  const neutralAudio = evaluatePatternHints(
    { ...delicate, color: "neutral" },
    { audioPreset: "prism", palette: "native", channelView: "phenotype" },
  );
  assert.equal(neutralAudio.audio.tag, "heads-up");
  assert.match(neutralAudio.audio.text, /low-saturation Native RGB/);

  // low_breath and full_kit on cartesian emit no obsolete geometry warning.
  const cleanPattern = {
    form: "organic",
    color: "balanced",
    warpTolerance: "resilient",
    motion: "lively",
    source: "measured",
    stats: { meanSat: 0.35 },
  };
  assert.equal(
    evaluatePatternHints(cleanPattern, {
      audioPreset: "low_breath",
      palette: "native",
      channelView: "phenotype",
      coordinateTransform: "cartesian",
    }).audio,
    null,
  );
  assert.equal(
    evaluatePatternHints(cleanPattern, {
      audioPreset: "full_kit",
      palette: "native",
      channelView: "phenotype",
      coordinateTransform: "cartesian",
    }).audio,
    null,
  );

  // Moderate warpTolerance stays quiet at preset levels (0.22) and warns >= 0.30.
  assert.equal(
    evaluatePatternHints(
      { ...cleanPattern, warpTolerance: "moderate" },
      { resonanceMode: "crystalline", harmonicWarp: 0.22 },
    ).temporal,
    null,
  );
  assert.match(
    evaluatePatternHints(
      { ...cleanPattern, warpTolerance: "moderate" },
      { resonanceMode: "custom", harmonicWarp: 0.32 },
    ).temporal.text,
    /Above ~0\.30 Harmonic Warp/,
  );

  // Bright low-saturation gray pattern still triggers the Native RGB audio hint via stats.meanSat.
  assert.match(
    evaluatePatternHints(
      { ...cleanPattern, color: "bright", stats: { meanSat: 0.04 } },
      { audioPreset: "kick", palette: "native", channelView: "phenotype" },
    ).audio.text,
    /low-saturation Native RGB/,
  );

  // Dark-background strong grid/stripe rescues sparse -> directional at max(C2, C4) >= 0.55.
  assert.equal(
    classifyPatternTraits({
      darkShare: 0.42,
      orient2Fold: 0.01,
      orient4Fold: 0.71,
      meanLuma: 0.21,
      rawWhiteShare: 0.0,
      meanSat: 0.5,
      motionRgbDelta: 0.05,
      motionHiddenDelta: 0.04,
      warpRgbClipJump: 0,
      warpHiddenClipJump: 0,
      warpContrastRatio: 0.95,
      warpLumaShift: 0,
    }).form,
    "directional",
  );
  assert.equal(
    classifyPatternTraits({
      darkShare: 0.35,
      orient2Fold: 0.33,
      orient4Fold: 0.09,
      meanLuma: 0.24,
      rawWhiteShare: 0.0,
      meanSat: 0.36,
      motionRgbDelta: 0.05,
      motionHiddenDelta: 0.04,
      warpRgbClipJump: 0,
      warpHiddenClipJump: 0,
      warpContrastRatio: 0.95,
      warpLumaShift: 0,
    }).form,
    "sparse",
  );

  // Sparse noise/inertia, directional drift, settled off, and unclassified starter hints.
  assert.match(
    evaluatePatternHints(
      { ...cleanPattern, form: "directional" },
      { resonanceMode: "custom", perceptionDrift: 0.02 },
    ).temporal.text,
    /directional stripes\/grids/,
  );
  assert.match(
    evaluatePatternHints(
      { ...cleanPattern, form: "sparse" },
      { resonanceMode: "custom", coherentNoise: 0.1 },
    ).temporal.text,
    /sparse motifs/,
  );
  assert.match(
    evaluatePatternHints(
      { ...cleanPattern, motion: "settled" },
      { resonanceMode: "off" },
    ).temporal.text,
    /settle quickly/,
  );
  assert.match(
    evaluatePatternHints(UNCLASSIFIED_PROFILE, { resonanceMode: "off" }).temporal.text,
    /Unclassified checkpoint/,
  );
  assert.match(
    evaluatePatternHints(
      { ...cleanPattern, motion: "settled" },
      {
        audioPreset: "kick",
        palette: "native",
        channelView: "phenotype",
        coordinateTransform: "cartesian",
        echoDecay: 0,
        resonanceMode: "off",
      },
    ).audio.text,
    /settled Cartesian field/,
  );
});

test("mergePatternProfiles preserves curated entries and manual notes across re-runs", () => {
  const existing = {
    a: { form: "organic", color: "balanced", warpTolerance: "moderate", motion: "settled", source: "curated", note: "Keep me", stats: { meanLuma: 0.5 } },
    b: { form: "organic", color: "balanced", warpTolerance: "moderate", motion: "settled", source: "measured", note: "Measured note", stats: { meanLuma: 0.4 } },
  };
  const measured = {
    a: { form: "sparse", color: "bright", warpTolerance: "delicate", motion: "lively", source: "measured", stats: { meanLuma: 0.9 } },
    b: { form: "directional", color: "neutral", warpTolerance: "resilient", motion: "lively", source: "measured", stats: { meanLuma: 0.2 } },
  };
  const kept = mergePatternProfiles(existing, measured, { refreshStats: false });
  assert.equal(kept.a.source, "curated");
  assert.equal(kept.a.form, "organic");
  assert.equal(kept.a.note, "Keep me");
  assert.equal(kept.a.stats.meanLuma, 0.5);
  assert.equal(kept.b.form, "directional");
  assert.equal(kept.b.note, "Measured note");

  const refreshed = mergePatternProfiles(existing, measured, { refreshStats: true });
  assert.equal(refreshed.a.form, "organic");
  assert.equal(refreshed.a.source, "curated");
  assert.equal(refreshed.a.note, "Keep me");
  assert.equal(refreshed.a.stats.meanLuma, 0.9);
});

test("computeStateMetrics distinguishes flat, striped, and cross-hatched toroidal fields", () => {
  const size = 32;
  const makeState = (fn) => {
    const data = new Uint8Array(size * size * 12).fill(127);
    for (let y = 0; y < size; y += 1) {
      for (let x = 0; x < size; x += 1) {
        const b = Math.round(fn(x, y));
        const base = (y * size + x) * 12;
        data[base] = data[base + 1] = data[base + 2] = b;
      }
    }
    return data;
  };
  const flat = computeStateMetrics(makeState(() => 127), size);
  assert.equal(flat.localCoherence5, 0);
  assert.equal(flat.localCoherence11, 0);
  assert.equal(flat.globalCoherence, 0);
  assert.equal(flat.orient2Fold, 0);
  assert.equal(flat.orient4Fold, 0);
  assert.equal(flat.meanSat, 0);

  const stripes = computeStateMetrics(
    makeState((x) => (x % 8 < 4 ? 85 : 165)),
    size,
  );
  assert.ok(stripes.localCoherence11 > 0.9, `stripes c11=${stripes.localCoherence11}`);
  assert.ok(stripes.globalCoherence > 0.9, `stripes global=${stripes.globalCoherence}`);
  assert.ok(stripes.orient2Fold > 0.9, `stripes C2=${stripes.orient2Fold}`);
  assert.ok(stripes.orient4Fold > 0.9, `stripes C4=${stripes.orient4Fold}`);

  const grid = computeStateMetrics(
    makeState((x, y) => (x % 16 < 2 || y % 16 < 2 ? 170 : 85)),
    size,
  );
  assert.ok(grid.localCoherence5 > 0.5, `grid c5=${grid.localCoherence5}`);
  assert.ok(grid.globalCoherence < 0.2, `grid global=${grid.globalCoherence}`);
  assert.ok(grid.orient2Fold < 0.2, `grid C2=${grid.orient2Fold}`);
  assert.ok(grid.orient4Fold > 0.85, `grid C4=${grid.orient4Fold}`);
});
