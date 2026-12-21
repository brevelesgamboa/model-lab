import test from "node:test";
import assert from "node:assert/strict";
import {
  TextureNcaRuntime,
  SPIRAL_MAX_PITCH_RADIANS,
  clampGeometryTwist,
  clampGeometryStrength,
} from "../../assets/js/models/neural-growth/runtime.js";
import { ResonanceConfig } from "../../assets/js/models/neural-growth/resonance-config.js";
import { applyLfo } from "../../assets/js/core/lfo.js";
import { applyAudioModulation } from "../../assets/js/core/modulation-matrix.js";

test("geometry guards cap spiral pitch at 89 degrees and reject non-finite inputs", () => {
  const limit = (89 * Math.PI) / 180;
  assert.equal(SPIRAL_MAX_PITCH_RADIANS, limit);
  for (const value of [Math.PI / 2, Math.PI, 100]) {
    assert.equal(clampGeometryTwist("spiral", value), limit);
    assert.equal(clampGeometryTwist("spiral", -value), -limit);
  }
  assert.equal(clampGeometryTwist("spiral", "0.5"), 0.5);
  assert.equal(clampGeometryTwist("wave", Math.PI), Math.PI);
  assert.equal(clampGeometryStrength(-0.1), 0);
  assert.equal(clampGeometryStrength(1.1), 1);
  assert.equal(clampGeometryStrength("0.4"), 0.4);
  for (const value of [NaN, Infinity, -Infinity, undefined, "invalid"]) {
    assert.equal(clampGeometryTwist("spiral", value), 0);
    assert.equal(clampGeometryStrength(value), 1);
  }
});

test("runtime guards combined audio and LFO pitch while retaining resonance uploads", () => {
  const runtime = Object.create(TextureNcaRuntime.prototype);
  const uploads = new Map();
  Object.assign(runtime, {
    gl: { isContextLost: () => false },
    size: 128,
    steps: 10,
    layout: { random: () => 0.5 },
    model: { layers: [{ scale: 1 }, { scale: 1 }] },
    weights: [{}, {}],
    run: (name, _output, _inputs, uniforms) => uploads.set(name, uniforms),
  });
  const definition = { type: "range", min: -90, max: 90 };
  const lfo = { enabled: true, waveform: "sine", rate: 1, depth: 1, phase: 0 };
  const resonance = new ResonanceConfig({
    enabled: true,
    perceptionDrift: 0.02,
    stateInertia: 0.35,
  });
  for (const [idx, [time, depth, expectedPitch, strength, expectedStrength]] of [
    [0.25, 1, SPIRAL_MAX_PITCH_RADIANS, 2, 1],
    [0.75, -1, -SPIRAL_MAX_PITCH_RADIANS, -1, 0],
  ].entries()) {
    const degrees = applyAudioModulation(
      definition,
      applyLfo(definition, 0, lfo, time),
      { source: "kick", depth },
      { kick: 1 },
    );
    const step = runtime.steps;
    runtime.step(1, {
      coordinateTransform: "spiral",
      twist: (degrees * Math.PI) / 180,
      geometryStrength: strength,
      rotation: 0.3,
      resonance,
    });
    assert.equal(uploads.get("perception").u_twist, expectedPitch);
    assert.equal(
      uploads.get("perception").u_geometryStrength,
      expectedStrength,
    );
    assert.equal(uploads.get("perception").u_angle, 0.3);
    const expectedPhase = (idx + 1) * 0.02;
    assert.ok(Math.abs(uploads.get("perception").u_perceptionPhase - expectedPhase) < 1e-10);
    assert.equal(uploads.get("update").u_resonanceFeedback, 0.35);
    assert.equal(uploads.get("update").u_resonanceActive, 1);
    assert.equal(runtime.steps, step + 1);
  }
});

test("temporal resonance uploads hidden-only harmonic warp, phase swirl, and seamless wave/noise clocks", () => {
  const { runtime, canvas, uploads } = drawRuntime();
  runtime.step(1, { resonance: new ResonanceConfig({ enabled: false }) });
  assert.equal(uploads.get("update").u_resonanceActive, 0);
  assert.equal(uploads.get("hidden").u_activationWarp, 0.0);
  assert.equal(uploads.get("delta").u_activationWarp, 0.0);

  const resonance = new ResonanceConfig({
    enabled: true,
    stateInertia: 0.2,
    phaseSwirl: -0.04,
    angleWave: 0.5,
    angleWaveFreq: 3,
    harmonicWarp: 0.6,
    coherentNoise: 0.08,
  });
  runtime.step(1, { resonance });
  assert.equal(uploads.get("update").u_resonanceActive, 1);
  assert.equal(uploads.get("update").u_resonanceFeedback, 0.2);
  assert.equal(uploads.get("update").u_phaseSwirl, -0.04);
  assert.equal(uploads.get("update").u_noiseStrength, 0.08);
  assert.ok(Math.abs(uploads.get("update").u_noiseTime - 0.025) < 1e-10);
  assert.equal(uploads.get("perception").u_angleWaveAmp, 0.5);
  assert.equal(uploads.get("perception").u_angleWaveFreq, 3);
  assert.ok(Math.abs(uploads.get("perception").u_waveTime - 0.04) < 1e-10);
  assert.equal(uploads.get("hidden").u_activationWarp, 0.6);
  assert.ok(
    Math.abs(uploads.get("hidden").u_warpFrequency - (1.5 + (Math.PI * 2 - 1.5) * 0.6)) < 1e-10,
  );
  assert.equal(uploads.get("delta").u_activationWarp, 0.0);

  runtime.draw(canvas, { echoDecay: 0.8 });
  assert.equal(uploads.get("echo").u_angleWaveAmp, 0.5);
  assert.equal(uploads.get("echo").u_angleWaveFreq, 3);
  assert.ok(Math.abs(uploads.get("echo").u_waveTime - 0.04) < 1e-10);

  const waveBefore = runtime.waveTime;
  const noiseBefore = runtime.noiseTime;
  runtime.step(0, { resonance });
  assert.equal(runtime.waveTime, waveBefore);
  assert.equal(runtime.noiseTime, noiseBefore);
});

function drawRuntime() {
  const uploads = new Map();
  const released = [];
  const copies = [];
  const allocate = (width, height) => ({ width, height, framebuffer: {} });
  const runtime = Object.assign(Object.create(TextureNcaRuntime.prototype), {
    gl: {
      isContextLost: () => false,
      bindFramebuffer() {},
      blitFramebuffer: (...args) => copies.push(args),
    },
    canvas: { width: 768, height: 768 },
    size: 128,
    steps: 0,
    layout: { random: () => 0.5 },
    model: { layers: [{ scale: 1 }, { scale: 1 }] },
    weights: [{}, {}],
    allocate,
    allocateEchoTarget: allocate,
    releaseTarget: (target) => released.push(target),
    run: (name, _output, _inputs, uniforms) => uploads.set(name, uniforms),
  });
  const canvas = {
    width: 768,
    height: 768,
    getContext: () => ({ drawImage() {} }),
  };
  return { runtime, canvas, uploads, released, copies };
}

test("echo and perception share every geometry transform code and viewport uniforms", () => {
  const { runtime, canvas, uploads } = drawRuntime();
  const transforms = [
    "cartesian",
    "vortex",
    "spiral",
    "julia",
    "dipole",
    "wave",
    "saddle",
    "kaleidoscope",
    "vortex_pair",
    "voronoi",
  ];
  for (const [code, coordinateTransform] of transforms.entries()) {
    runtime.step(1, {
      coordinateTransform,
      geometryCenterX: 0.4,
      geometryCenterY: -0.2,
    });
    runtime.draw(canvas, { echoDecay: 0.8, zoom: 4, pan: [0.125, -0.25] });
    assert.equal(uploads.get("perception").u_transform, code);
    assert.equal(uploads.get("echo").u_transform, code);
    assert.equal(uploads.get("echo").u_zoom, uploads.get("visualize").u_zoom);
    assert.deepEqual(uploads.get("echo").u_pan, uploads.get("visualize").u_pan);
    assert.equal(uploads.get("echo").u_geometryCenterX, 0.4);
    assert.equal(uploads.get("echo").u_geometryCenterY, -0.2);
  }
});

test("echo history survives display resizing and snapshot draws never write history", () => {
  const { runtime, canvas, released, copies } = drawRuntime();
  runtime.step(0);
  runtime.draw(canvas, { echoDecay: 0.8 });
  const history = runtime.echoTargets;
  for (const extent of [1024, 768, 1024, 2048, 4096, 768]) {
    canvas.width = canvas.height = extent;
    const index = runtime.echoIndex;
    const count = copies.length;
    const snapshot = extent >= 2048;
    runtime.draw(canvas, { echoDecay: 0.8, preserveEchoHistory: snapshot });
    assert.equal(runtime.echoTargets, history);
    assert.equal(runtime.echoIndex, snapshot ? index : 1 - index);
    assert.equal(copies.length, count + (snapshot ? 0 : 1));
  }
  assert.ok(history.every((target) => !released.includes(target)));
});

test("ripple uniforms retain a zero origin, explicit radius and zero amplitude", () => {
  const { runtime, canvas, uploads } = drawRuntime();
  runtime.draw(canvas, {
    ripples: [
      {
        x: 0,
        y: 0,
        radius: 16,
        amplitude: 0,
        startTime: performance.now() - 100,
        duration: 1,
      },
    ],
  });
  const frame = uploads.get("visualize");
  assert.equal(frame.u_ripple0[0], 0);
  assert.equal(frame.u_ripple0[1], 0);
  assert.equal(frame.u_ripple0[3], 16);
  assert.equal(frame.u_rippleAmps[0], 0);
});

test("paused configuration changes geometry without GPU passes, readbacks or simulation steps", () => {
  const { runtime, canvas, uploads } = drawRuntime();
  runtime.step(0, {
    coordinateTransform: "spiral",
    rotation: Infinity,
    twist: 2,
    geometryStrength: 0.5,
    geometryCenterX: 0.125,
    geometryCenterY: -0.25,
    geometrySoftness: 0.8,
    foldCount: 12,
    topology: "hexagonal",
  });
  assert.equal(runtime.steps, 0);
  assert.equal(uploads.size, 0);
  runtime.draw(canvas, { echoDecay: 0.8 });
  const echo = uploads.get("echo");
  assert.equal(echo.u_transform, 2);
  assert.equal(echo.u_twist, SPIRAL_MAX_PITCH_RADIANS);
  assert.equal(echo.u_angle, 0);
  assert.equal(echo.u_geometryStrength, 0.5);
  assert.equal(echo.u_geometryCenterX, 0.125);
  assert.equal(echo.u_geometryCenterY, -0.25);
  assert.equal(echo.u_geometrySoftness, 0.8);
  assert.equal(echo.u_foldCount, 12);
  assert.equal(runtime.topology, "hexagonal");
});

test("echo field uses the applied perception phase and paused sync refreshes it", () => {
  const { runtime, canvas, uploads } = drawRuntime();
  runtime.steps = 20;
  const resonance = new ResonanceConfig({
    enabled: true,
    perceptionDrift: 0.02,
  });
  runtime.step(3, { rotation: 0.3, resonance, coordinateTransform: "vortex" });
  const perception = uploads.get("perception");
  runtime.draw(canvas, { echoDecay: 0.8 });
  assert.equal(
    uploads.get("echo").u_angle + uploads.get("echo").u_perceptionPhase,
    perception.u_angle + perception.u_perceptionPhase,
  );
  runtime.step(0, { rotation: 0.7, resonance });
  runtime.draw(canvas, { echoDecay: 0.8 });
  assert.equal(runtime.steps, 23);
  assert.equal(uploads.get("echo").u_angle, 0.7);
  assert.ok(Math.abs(uploads.get("echo").u_perceptionPhase - 3 * 0.02) < 1e-10);
  runtime.draw(canvas, { echoDecay: 0.8, echoMode: "linear_drift" });
  assert.equal(uploads.get("echo").u_mode, 2);
  assert.equal(uploads.get("echo").u_angle, 0.7);
});

test("echo draw normalizes decay/drift by dt, handles zero dt, and clears stale history safely", () => {
  const { runtime, canvas, copies, uploads } = drawRuntime();
  let clears = 0;
  runtime.clearEchoHistory = () => {
    clears += 1;
  };
  runtime.draw(canvas, {
    echoDecay: 0.9,
    echoDrift: 0.5,
    echoChroma: 0.25,
    echoDeltaSeconds: 1 / 60,
    channelView: "phenotype",
  });
  const at60 = uploads.get("echo");
  assert.ok(Math.abs(at60.u_decay - 0.9) < 1e-10);
  assert.ok(Math.abs(at60.u_driftStep - 0.5 * 0.006) < 1e-10);
  assert.equal(at60.u_echoChroma, 0.25);

  runtime.draw(canvas, {
    echoDecay: 0.9,
    echoDrift: 0.5,
    echoDeltaSeconds: 1 / 120,
    channelView: "phenotype",
  });
  const at120 = uploads.get("echo");
  assert.ok(Math.abs(at120.u_decay - Math.sqrt(0.9)) < 1e-10);
  assert.ok(Math.abs(at120.u_driftStep - 0.5 * 0.006 * 0.5) < 1e-10);

  // Zero dt repaint preserves history buffer without writing or flipping.
  const copiesBefore = copies.length;
  const indexBefore = runtime.echoIndex;
  runtime.draw(canvas, {
    echoDecay: 0.9,
    echoDrift: 0.5,
    echoDeltaSeconds: 0,
    channelView: "phenotype",
  });
  assert.equal(uploads.get("echo").u_decay, 0.9);
  assert.equal(uploads.get("echo").u_driftStep, 0);
  assert.equal(copies.length, copiesBefore);
  assert.equal(runtime.echoIndex, indexBefore);

  // Snapshot draw with different channelView never clears echo history.
  runtime.draw(canvas, {
    echoDecay: 0.9,
    channelView: "energy_heat",
    preserveEchoHistory: true,
  });
  assert.equal(clears, 0);

  // Switching live channelView clears stale echo history.
  runtime.draw(canvas, {
    echoDecay: 0.9,
    channelView: "energy_heat",
  });
  assert.equal(clears, 1);

  // Dropping decay to 0 clears active echo history once.
  runtime.draw(canvas, { echoDecay: 0, channelView: "energy_heat" });
  assert.equal(clears, 2);
  runtime.draw(canvas, { echoDecay: 0, channelView: "energy_heat" });
  assert.equal(clears, 2);
});

test("perceptionPhaseAccumulator wraps negative drift via Euclidean modulo and ignores step(0)", () => {
  const { runtime, uploads } = drawRuntime();
  const resonance = new ResonanceConfig({
    enabled: true,
    perceptionDrift: -0.05,
  });
  runtime.step(0, { resonance });
  assert.equal(runtime.lastPerceptionPhase, 0);
  runtime.step(2, { resonance });
  const expected = Math.PI * 2 - 0.1;
  assert.ok(Math.abs(uploads.get("perception").u_perceptionPhase - expected) < 1e-10);
  runtime.step(0, { resonance });
  assert.ok(Math.abs(runtime.lastPerceptionPhase - expected) < 1e-10);
});
