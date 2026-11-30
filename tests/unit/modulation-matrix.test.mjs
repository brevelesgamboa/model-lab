import test from "node:test";
import assert from "node:assert/strict";
import {
  restoreAudioMatrix,
  audioMatrixForModel,
  getAudioRoute,
  applyAudioModulation,
  setAudioRoute,
  normalizeAudioSource,
  MODULATION_SOURCES,
  getModulationLevel,
} from "../../assets/js/core/modulation-matrix.js";

test("restoring retired Inception and Energy routes disables them while migrating legacy bands", () => {
  const model = "neural-growth";
  restoreAudioMatrix(
    model,
    {
      rotation: { source: "inception", depth: 0.8 },
      echoDecay: { source: "audioActivity", depth: 0.5 },
      echoDrift: { source: "audioBass", depth: 0.3 },
      palettePhase: { source: "audioBody", depth: 0.4 },
      warp: { source: "audioAir", depth: -0.2 },
      growthSpeed: { source: "bass", depth: -0.4 },
      twist: { source: "kick", depth: 0.2 },
    },
    [
      "rotation",
      "echoDecay",
      "echoDrift",
      "palettePhase",
      "warp",
      "growthSpeed",
      "twist",
    ],
  );
  assert.equal(getAudioRoute(model, "rotation").source, "none");
  assert.equal(getAudioRoute(model, "echoDecay").source, "none");
  assert.deepEqual(audioMatrixForModel(model), {
    echoDrift: { source: "audioLow", depth: 0.3, owner: "user" },
    palettePhase: { source: "audioMid", depth: 0.4, owner: "user" },
    warp: { source: "audioHigh", depth: -0.2, owner: "user" },
    growthSpeed: { source: "bass", depth: -0.4, owner: "user" },
    twist: { source: "kick", depth: 0.2, owner: "user" },
  });
  const range = { type: "range", min: 0, max: 100 };
  assert.equal(
    applyAudioModulation(range, 50, getAudioRoute(model, "rotation"), {
      inception: 1,
    }),
    50,
  );
  assert.equal(
    applyAudioModulation(range, 50, getAudioRoute(model, "growthSpeed"), {
      low: 1,
    }),
    30,
  );
  assert.equal(
    applyAudioModulation(range, 50, getAudioRoute(model, "twist"), { kick: 1 }),
    60,
  );
  restoreAudioMatrix(model, {}, []);
});

test("restoring retired audio destination routes drops them while keeping existing parameter routes", () => {
  const model = "neural-growth";
  restoreAudioMatrix(
    model,
    {
      audioRippleAmount: { source: "audioBeat", depth: 0.9, owner: "preset" },
      audioSporeAmount: { source: "audioMid", depth: 0.75, owner: "preset" },
      echoDecay: { source: "audioBeat", depth: 0.8, owner: "preset", ceiling: 0.7 },
      palettePhase: { source: "audioBeat", depth: 0.18, owner: "preset" },
    },
    ["rotation", "echoDecay", "palettePhase"],
  );
  assert.deepEqual(audioMatrixForModel(model), {
    echoDecay: { source: "audioBeat", depth: 0.8, owner: "preset", ceiling: 0.7 },
    palettePhase: { source: "audioBeat", depth: 0.18, owner: "preset" },
  });
  restoreAudioMatrix(model, {}, []);
});

test("source registry exposes Off/Kick/Low/Mid/High, normalizes legacy names, and validates depth", () => {
  assert.deepEqual(
    MODULATION_SOURCES.map(({ value, label }) => ({ value, label })),
    [
      { value: "none", label: "Off" },
      { value: "audioBeat", label: "Kick" },
      { value: "audioLow", label: "Low" },
      { value: "audioMid", label: "Mid" },
      { value: "audioHigh", label: "High" },
    ],
  );
  assert.equal(normalizeAudioSource("audioBass"), "audioLow");
  assert.equal(normalizeAudioSource("audioBody"), "audioMid");
  assert.equal(normalizeAudioSource("audioAir"), "audioHigh");
  assert.equal(normalizeAudioSource("audioActivity"), "none");
  assert.equal(normalizeAudioSource("activity"), "none");
  const levels = {
    low: 0.1,
    mid: 0.2,
    high: 0.3,
    kick: 0.4,
    music: 0.6,
    hasSignal: true,
  };
  assert.deepEqual(
    MODULATION_SOURCES.map(({ value }) => getModulationLevel(value, levels)),
    [0, 0.4, 0.1, 0.2, 0.3],
  );
  assert.equal(getModulationLevel("bass", levels), 0.6);
  assert.equal(getModulationLevel("audioActivity", levels), 0);
  assert.equal(
    getModulationLevel("audioLow", { ...levels, hasSignal: false }),
    0.1,
  );
  for (const depth of [NaN, Infinity, "invalid", "", null, false, {}, []])
    assert.equal(
      setAudioRoute("validation", "rotation", { source: "audioBeat", depth })
        .depth,
      0.25,
    );
  assert.equal(
    setAudioRoute("validation", "rotation", { source: "audioBeat", depth: -5 })
      .depth,
    -1,
  );
  restoreAudioMatrix("validation", {}, []);
});
