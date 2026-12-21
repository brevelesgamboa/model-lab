import test from "node:test";
import assert from "node:assert/strict";
import {
  AudioDiagnosticsRecorder,
  traceAudioRoutes,
  describeAudioDebug,
  createAudioDebugReport,
} from "../../assets/js/audio/audio-diagnostics.js";

function makeSnapshot(overrides = {}) {
  return {
    sourceType: "debug-synth",
    status: "active",
    error: null,
    contextState: "running",
    sampleRate: 48000,
    fftSize: 2048,
    baseLatencyMs: 5,
    outputLatencyMs: 10,
    generation: 1,
    lastBeat: null,
    settings: { inputGain: 1, kickOffset: 0.06, kickGate: 0.04 },
    sample: {
      ageMs: 16,
      rms: 0.1,
      peak: 0.25,
      clippedFraction: 0,
      kickFlux: 0.02,
      kickThreshold: 0.1,
      kickDecision: "below-threshold",
      rawBands: { low: 0.05, mid: 0.01, high: 0 },
      bandGains: { low: 2, mid: 2, high: 2 },
    },
    levels: {
      low: 0.5,
      mid: 0.1,
      high: 0.02,
      kick: 0.4,
      beatId: 0,
      beatStrength: 0,
      onsetTimestamp: null,
      hasSignal: true,
    },
    ...overrides,
  };
}

test("AudioDiagnosticsRecorder keeps bounded history, resets on generation change, and tracks beat gaps", () => {
  const recorder = new AudioDiagnosticsRecorder({
    capacity: 3,
    eventCapacity: 2,
    intervalMs: 100,
  });

  // Initial observation sets baseline beatId without inventing a past event.
  recorder.record(
    makeSnapshot({
      levels: { ...makeSnapshot().levels, beatId: 4, beatStrength: 0.2 },
    }),
    100,
  );
  assert.equal(recorder.snapshot().history.length, 1);
  assert.equal(recorder.snapshot().events.length, 0);

  // Within intervalMs: beat event is still captured, history sample is throttled.
  recorder.record(
    makeSnapshot({
      lastBeat: { beatId: 5, timestamp: 140, strength: 0.8 },
      levels: {
        ...makeSnapshot().levels,
        beatId: 5,
        beatStrength: 0, // silenced right after beat; lastBeat preserves strength
        onsetTimestamp: 140,
      },
    }),
    150,
  );
  assert.equal(recorder.snapshot().history.length, 1);
  assert.deepEqual(recorder.snapshot().events, [
    {
      beatId: 5,
      timestamp: 140,
      strength: 0.8,
      intervalMs: null,
      skippedEvents: 0,
    },
  ]);

  // Consecutive beat records intervalMs.
  recorder.record(
    makeSnapshot({
      lastBeat: { beatId: 6, timestamp: 640, strength: 0.6 },
      levels: { ...makeSnapshot().levels, beatId: 6, onsetTimestamp: 640 },
    }),
    650,
  );
  assert.equal(recorder.snapshot().events[1].intervalMs, 500);

  // Skipped beat reports null interval and skippedEvents count, honoring eventCapacity.
  recorder.record(
    makeSnapshot({
      lastBeat: { beatId: 8, timestamp: 1640, strength: 0.9 },
      levels: { ...makeSnapshot().levels, beatId: 8, onsetTimestamp: 1640 },
    }),
    1660,
  );
  const events = recorder.snapshot().events;
  assert.equal(events.length, 2);
  assert.equal(events[1].beatId, 8);
  assert.equal(events[1].intervalMs, null);
  assert.equal(events[1].skippedEvents, 1);

  // History enforces capacity and returns cloned entries.
  recorder.record(makeSnapshot(), 1800);
  recorder.record(makeSnapshot(), 1950);
  const snap = recorder.snapshot();
  assert.equal(snap.history.length, 3);
  snap.history[0].low = 999;
  snap.events[0].strength = 999;
  assert.notEqual(recorder.snapshot().history[0].low, 999);
  assert.notEqual(recorder.snapshot().events[0].strength, 999);

  // Generation change clears prior history and beats.
  recorder.record(makeSnapshot({ generation: 2 }), 2100);
  assert.equal(recorder.snapshot().history.length, 1);
  assert.equal(recorder.snapshot().events.length, 0);
});

test("traceAudioRoutes distinguishes live status, wrap, preset ceiling, and range limits", () => {
  const controls = [
    { key: "pattern", type: "select", label: "Pattern" },
    { key: "echoDecay", type: "range", label: "Echo Decay", min: 0, max: 1 },
    {
      key: "palettePhase",
      type: "range",
      label: "Palette Phase",
      min: 0,
      max: 1,
      wrap: true,
    },
    { key: "twist", type: "range", label: "Twist", min: -1, max: 1 },
    { key: "gain", type: "range", label: "Gain", min: 0, max: 1 },
    { key: "offParam", type: "range", label: "Off", min: 0, max: 1 },
  ];
  const baseParameters = {
    echoDecay: 0.5,
    palettePhase: 0.9,
    twist: 0,
    gain: 0.5,
    offParam: 0.2,
  };
  const routes = {
    echoDecay: { source: "audioBeat", depth: 0.8, owner: "preset", ceiling: 0.7 },
    palettePhase: { source: "audioBeat", depth: 0.5 },
    twist: { source: "audioLow", depth: 0 },
    gain: { source: "audioMid", depth: 0.4 },
    offParam: { source: "none", depth: 0.4 },
  };
  const renderedParameters = {
    __modulationFrame: {
      echoDecay: {
        baseValue: 0.5,
        oscillatorValue: 0.5,
        audioValue: 0.82,
        effectiveValue: 0.7,
        audioSource: "audioBeat",
        audioDepth: 0.8,
        audioCeiling: 0.7,
      },
      palettePhase: {
        baseValue: 0.9,
        oscillatorValue: 0.9,
        audioValue: 1.1,
        effectiveValue: 0.1,
        audioSource: "audioBeat",
        audioDepth: 0.5,
        audioCeiling: null,
      },
      gain: {
        baseValue: 0.5,
        oscillatorValue: 0.5,
        audioValue: 0.6,
        effectiveValue: 0.6,
        audioSource: "audioMid",
        audioDepth: 0.4,
        audioCeiling: null,
      },
    },
  };
  const levels = { kick: 0.8, low: 0.7, mid: 0.5, high: 0 };

  const active = traceAudioRoutes(
    { controls, baseParameters, routes, renderedParameters, playing: true, busy: false },
    levels,
  );
  assert.deepEqual(
    active.map((r) => [r.key, r.status]),
    [
      ["echoDecay", "Preset ceiling"],
      ["palettePhase", "Wrapped"],
      ["twist", "Zero depth"],
      ["gain", "Modulating"],
    ],
  );

  // Negative audio delta on a preset-ceiling route hitting min 0 is a Range limit, not Preset ceiling.
  const negativeCeiling = traceAudioRoutes(
    {
      controls: [controls[1]],
      baseParameters: { echoDecay: 0.2 },
      routes: { echoDecay: { source: "audioBeat", depth: -0.8, owner: "preset", ceiling: 0.7 } },
      renderedParameters: {
        __modulationFrame: {
          echoDecay: {
            baseValue: 0.2,
            oscillatorValue: 0.2,
            audioValue: -0.12,
            effectiveValue: 0,
            audioSource: "audioBeat",
            audioDepth: -0.8,
            audioCeiling: 0.7,
          },
        },
      },
      playing: true,
      busy: false,
    },
    levels,
  );
  assert.equal(negativeCeiling[0].status, "Range limit");

  // LFO above preset ceiling holds at the oscillator value and reports Preset ceiling.
  const lfoAboveCeiling = traceAudioRoutes(
    {
      controls: [controls[1]],
      baseParameters: { echoDecay: 0.5 },
      routes: { echoDecay: { source: "audioBeat", depth: 0.8, owner: "preset", ceiling: 0.7 } },
      renderedParameters: {
        __modulationFrame: {
          echoDecay: {
            baseValue: 0.5,
            oscillatorValue: 0.8,
            audioValue: 0.95,
            effectiveValue: 0.8,
            audioSource: "audioBeat",
            audioDepth: 0.8,
            audioCeiling: 0.7,
          },
        },
      },
      playing: true,
      busy: false,
    },
    levels,
  );
  assert.equal(lfoAboveCeiling[0].status, "Preset ceiling");

  // Paused, busy, waiting-for-render, and no-source-envelope states.
  assert.equal(
    traceAudioRoutes(
      { controls: [controls[4]], baseParameters, routes, renderedParameters, playing: false, busy: false },
      levels,
    )[0].status,
    "Clock paused",
  );
  assert.equal(
    traceAudioRoutes(
      { controls: [controls[4]], baseParameters, routes, renderedParameters, playing: true, busy: true },
      levels,
    )[0].status,
    "Render suspended",
  );
  assert.equal(
    traceAudioRoutes(
      { controls: [controls[4]], baseParameters: { gain: 0.8 }, routes, renderedParameters, playing: true, busy: false },
      levels,
    )[0].status,
    "Waiting for render",
  );
  assert.equal(
    traceAudioRoutes(
      { controls: [controls[4]], baseParameters, routes, renderedParameters, playing: true, busy: false },
      { ...levels, mid: 0 },
    )[0].status,
    "No source envelope",
  );
});

test("describeAudioDebug and createAudioDebugReport summarize every pipeline stage without raw audio", () => {
  const state = {
    modelId: "neural-growth",
    pattern: "coral",
    simulationSize: 256,
    playing: true,
    busy: false,
    renderAgeMs: 12,
  };
  const activeRoute = [{ key: "gain", depth: 0.4 }];
  assert.match(
    describeAudioDebug(makeSnapshot({ error: "Denied" }), state, activeRoute),
    /Audio error: Denied/,
  );
  assert.match(
    describeAudioDebug(makeSnapshot({ status: "requesting" }), state, activeRoute),
    /Waiting for an audio source/,
  );
  assert.match(
    describeAudioDebug(makeSnapshot({ status: "idle" }), state, activeRoute),
    /No audio input/,
  );
  assert.match(
    describeAudioDebug(makeSnapshot({ contextState: "suspended" }), state, activeRoute),
    /suspended/,
  );
  assert.match(
    describeAudioDebug(
      makeSnapshot({ sample: { ...makeSnapshot().sample, ageMs: 600 } }),
      state,
      activeRoute,
    ),
    /stale/,
  );
  assert.match(
    describeAudioDebug(
      makeSnapshot({ sample: { ...makeSnapshot().sample, clippedFraction: 0.05 } }),
      state,
      activeRoute,
    ),
    /clipping/,
  );
  assert.match(
    describeAudioDebug(
      makeSnapshot({ levels: { ...makeSnapshot().levels, hasSignal: false } }),
      state,
      activeRoute,
    ),
    /below the signal gate/,
  );
  assert.match(
    describeAudioDebug(makeSnapshot(), { ...state, busy: true }, activeRoute),
    /suspended for another task/,
  );
  assert.match(
    describeAudioDebug(makeSnapshot(), { ...state, playing: false }, activeRoute),
    /Clock paused/,
  );
  assert.match(describeAudioDebug(makeSnapshot(), state, []), /No audio routes/);
  assert.match(
    describeAudioDebug(makeSnapshot(), state, [{ key: "gain", depth: 0 }]),
    /zero depth/,
  );
  assert.match(
    describeAudioDebug(makeSnapshot(), state, activeRoute),
    /Follow the route table/,
  );

  const report = createAudioDebugReport({
    snapshot: makeSnapshot(),
    state,
    generator: { running: false, preset: "silence" },
    recording: { history: [], events: [] },
    routes: activeRoute,
    frozen: true,
  });
  assert.equal(report.format, "gl-bench-audio-debug-v1");
  assert.equal(report.frozen, true);
  assert.equal(report.visual.simulationSize, 256);
  assert.equal("waveform" in report.audio.sample, false);
});
