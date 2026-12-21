import test from "node:test";
import assert from "node:assert/strict";
import { NeuralResynthesisModel } from "../../assets/js/models/neural-resynthesis.js";
import {
  validateModelDefinition,
  captureCapabilities,
} from "../../assets/js/core/model-contract.js";
import {
  normalizeBaselineParameters,
  resolveRegion,
  resolveRenderSize,
} from "../../assets/js/models/neural-resynthesis/baseline.js";
function canvas(width = 1, height = 1) {
  const result = { width, height },
    ctx = {
      canvas: result,
      save() {},
      restore() {},
      scale() {},
      fillRect() {},
      drawImage() {},
      beginPath() {},
      rect() {},
      clip() {},
      strokeRect() {},
      fillText() {},
    };
  result.getContext = () => ctx;
  return result;
}
const flush = async () => {
  for (let i = 0; i < 20; i++) await Promise.resolve();
};
function fixture({ renderPass, initialize } = {}) {
  const queue = new Map(),
    engines = [];
  let handle = 0;
  const model = new NeuralResynthesisModel({
    canvasFactory: canvas,
    schedule: (fn) => {
      queue.set(++handle, fn);
      return handle;
    },
    cancelSchedule: (id) => queue.delete(id),
    engineFactory() {
      const engine = {
        calls: [],
        disposed: 0,
        initialize(source, size) {
          this.reference = canvas(size.width, size.height);
          this.conditioning = canvas(size.width, size.height);
          return initialize?.(this, source, size);
        },
        renderPass(p, pass) {
          this.calls.push(pass);
          return renderPass
            ? renderPass(this, p, pass)
            : {
                frame: canvas(this.reference.width, this.reference.height),
                delta: canvas(this.reference.width, this.reference.height),
              };
        },
        dispose() {
          this.disposed++;
        },
      };
      engines.push(engine);
      return engine;
    },
  });
  async function tick() {
    await flush();
    const next = queue.entries().next().value;
    if (next) {
      queue.delete(next[0]);
      next[1]();
      await flush();
    }
  }
  async function drain() {
    await flush();
    for (let i = 0; queue.size; i++) {
      assert.ok(i < 12);
      await tick();
    }
  }
  return { model, engines, queue, tick, drain };
}
test("adapter is lazy, validates against the real schema, and limits capture promises", () => {
  const model = new NeuralResynthesisModel({
    canvasFactory() {
      throw Error("eager allocation");
    },
  });
  validateModelDefinition(model);
  assert.deepEqual(model.getConditioningSlot(), {
    version: 1,
    kind: "preset",
    presetId: "balanced",
    embedding: null,
  });
  assert.equal(model.available, true);
  assert.match(model.backend, /WEBGL2/);
  assert.deepEqual(captureCapabilities(model), {
    png: true,
    gif: false,
    savedRun: false,
    highResolution: false,
  });
});
test("passes, working resolution, and focused regions remain bounded", () => {
  assert.equal(
    normalizeBaselineParameters({ passes: 99, priorPreset: "text" }).passes,
    8,
  );
  assert.equal(
    normalizeBaselineParameters({ priorPreset: "text" }).priorPreset,
    "balanced",
  );
  assert.deepEqual(resolveRenderSize(4000, 2000, 100), {
    width: 1024,
    height: 512,
  });
  assert.deepEqual(resolveRegion(1000, 500, "focused-crop", 100, 0), {
    x: 400,
    y: 0,
    width: 600,
    height: 300,
  });
});
test("progressive work is separate from render, ordered and capped at eight passes", async () => {
  const { model, engines, drain } = fixture();
  model.setSource(canvas(640, 480));
  const run = model.start({ passes: 99, modelResolution: 100 });
  model.render(canvas(320, 240), {});
  assert.equal(model.completedPasses, 0);
  await drain();
  assert.equal((await run).status, "completed");
  assert.deepEqual(engines[0].calls, [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.equal(engines[0].disposed, 1);
  assert.equal(model.history.length, 8);
  assert.equal(model.selectedPass, 7);
});
test("pause and snapshot wait only for active work, then resume the same job", async () => {
  const { model, engines, queue, drain } = fixture();
  model.setSource(canvas(640, 480));
  const run = model.start({ passes: 3 });
  await flush();
  model.pause();
  assert.equal(queue.size, 0);
  await model.waitForIdle();
  const snapshot = canvas(900, 900);
  model.renderSnapshot(snapshot);
  assert.deepEqual([snapshot.width, snapshot.height], [320, 240]);
  assert.equal(engines[0].calls.length, 0);
  model.resume();
  await drain();
  await run;
  assert.equal(model.completedPasses, 3);
});
test("late completion cannot publish after switch; disposal waits before releasing active resources", async () => {
  let finish;
  const { model, engines, tick, drain } = fixture({
    renderPass: (engine) =>
      new Promise((resolve) => {
        finish = () =>
          resolve({
            frame: canvas(engine.reference.width, engine.reference.height),
            delta: canvas(20, 20),
          });
      }),
  });
  model.setSource(canvas(640, 480));
  const run = model.start({ passes: 2 });
  await tick();
  assert.equal(typeof finish, "function");
  model.cancel();
  assert.equal(engines[0].disposed, 0);
  model.render(canvas(200, 200), {});
  finish();
  await flush();
  assert.equal(engines[0].disposed, 1);
  assert.equal(model.completedPasses, 0);
  assert.equal((await run).cancelled, true);
  model.engineFactory = () => {
    const e = {
      initialize() {
        this.reference = canvas(10, 10);
      },
      renderPass() {
        return { frame: canvas(10, 10) };
      },
      dispose() {},
    };
    return e;
  };
  const next = model.start({ passes: 1 });
  await drain();
  assert.equal((await next).completedPasses, 1);
});
test("cancel during delayed initialization releases its unpublished canvases", async () => {
  let finish;
  const { model, engines } = fixture({
    initialize: () =>
      new Promise((resolve) => {
        finish = resolve;
      }),
  });
  model.setSource(canvas(80, 80));
  const run = model.start();
  await flush();
  model.cancel();
  assert.equal(engines[0].disposed, 0);
  finish();
  await flush();
  await run;
  assert.equal(engines[0].disposed, 1);
  assert.equal(engines[0].reference.width, 1);
  assert.equal(model.history.length, 0);
});
test("inspection, pass selection and native snapshots never advance or initialize a job", async () => {
  const { model, engines, drain } = fixture();
  model.setSource(canvas(400, 300));
  const run = model.start({ passes: 2 });
  await drain();
  await run;
  for (const inspectionView of [
    "output",
    "wipe",
    "filmstrip",
    "delta",
    "conditioning",
  ]) {
    model.onParameterChange("inspectionView", inspectionView);
    model.render(canvas(600, 600), { inspectionView });
    const snapshot = canvas(600, 600);
    model.renderSnapshot(snapshot);
    assert.equal(snapshot.width, 200);
  }
  model.selectPass(0);
  assert.equal(model.selectedPass, 0);
  assert.deepEqual(engines[0].calls, [1, 2]);
  assert.equal(engines.length, 1);
  const old = model.history[0];
  model.setSource(canvas(90, 90));
  assert.equal(old.width, 1);
  assert.equal(model.history.length, 0);
  const source = model.sourceImage;
  await model.dispose();
  assert.equal(source.width, 1);
});
