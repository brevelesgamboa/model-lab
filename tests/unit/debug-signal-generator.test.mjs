import test from "node:test";
import assert from "node:assert/strict";
import { RhythmController } from "../../assets/js/core/rhythm-controller.js";
import {
  DEBUG_SYNTH_PRESETS,
  MIN_DEBUG_BPM,
  MAX_DEBUG_BPM,
  DEFAULT_DEBUG_BPM,
  clampDebugBpm,
  stepIntervalSeconds,
  advanceLookaheadCursor,
  createDebugSignalGenerator,
} from "../../assets/js/audio/debug-signal-generator.js";

function createAudioParam(initialValue = 0) {
  const ops = [];
  const param = {
    value: initialValue,
    ops,
    setValueAtTime(value, time) {
      this.value = value;
      ops.push(["setValueAtTime", value, time]);
    },
    linearRampToValueAtTime(value, time) {
      this.value = value;
      ops.push(["linearRampToValueAtTime", value, time]);
    },
    exponentialRampToValueAtTime(value, time) {
      assert.ok(value > 0, `exponentialRamp requires > 0, got ${value}`);
      this.value = value;
      ops.push(["exponentialRampToValueAtTime", value, time]);
    },
    setTargetAtTime(value, time, constant) {
      this.value = value;
      ops.push(["setTargetAtTime", value, time, constant]);
    },
  };
  return param;
}

function createFakeAudioContext() {
  const nodes = [];
  const connectNode = (base) => {
    const node = {
      ...base,
      connections: [],
      stopped: false,
      disconnected: false,
      startedAt: null,
      stoppedAt: null,
      onended: null,
      connect(dest) {
        this.connections.push(dest);
        return dest;
      },
      disconnect() {
        this.disconnected = true;
      },
      start(time = 0) {
        this.startedAt = time;
      },
      stop(time = 0) {
        this.stopped = true;
        this.stoppedAt = time;
      },
    };
    nodes.push(node);
    return node;
  };

  const context = {
    sampleRate: 48000,
    state: "running",
    currentTime: 10.0,
    destination: { kind: "destination" },
    nodes,
    async resume() {},
    createGain() {
      return connectNode({ kind: "gain", gain: createAudioParam(1) });
    },
    createAnalyser() {
      const freqBins = 1024;
      return connectNode({
        kind: "analyser",
        fftSize: 2048,
        frequencyBinCount: freqBins,
        minDecibels: -90,
        maxDecibels: -10,
        smoothingTimeConstant: 0.15,
        getByteFrequencyData() {},
        getFloatFrequencyData() {},
        getByteTimeDomainData() {},
        getFloatTimeDomainData() {},
      });
    },
    createOscillator() {
      return connectNode({
        kind: "oscillator",
        type: "sine",
        frequency: createAudioParam(440),
      });
    },
    createBiquadFilter() {
      return connectNode({
        kind: "biquad",
        type: "lowpass",
        frequency: createAudioParam(1000),
        Q: createAudioParam(1),
      });
    },
    createBuffer(channels, length, sampleRate) {
      const buffers = Array.from(
        { length: channels },
        () => new Float32Array(length),
      );
      return {
        sampleRate,
        length,
        getChannelData: (index) => buffers[index],
      };
    },
    createBufferSource() {
      return connectNode({ kind: "bufferSource", buffer: null });
    },
  };
  return context;
}

test("timing helpers clamp BPM, compute beat intervals, and recover stale scheduler cursors", () => {
  assert.equal(clampDebugBpm(30), MIN_DEBUG_BPM);
  assert.equal(clampDebugBpm(240), MAX_DEBUG_BPM);
  assert.equal(clampDebugBpm("bad"), DEFAULT_DEBUG_BPM);
  assert.equal(clampDebugBpm(128.4), 128);

  assert.equal(stepIntervalSeconds(120, 1), 0.5);
  assert.equal(stepIntervalSeconds(120, 2), 0.25);

  assert.equal(advanceLookaheadCursor(10.1, 10.0), 10.1);
  assert.equal(advanceLookaheadCursor(9.0, 10.0), 10.02);
  assert.equal(advanceLookaheadCursor(NaN, 10.0), 10.02);
  assert.equal(DEBUG_SYNTH_PRESETS.length, 8);
});

test("debug signal generator runs silent by default, supports all presets, monitoring, one-shots, and cleans up on stop", async (t) => {
  const controller = new RhythmController();
  const createdContexts = [];
  const prevAudioContext = globalThis.AudioContext;
  globalThis.AudioContext = function MockAudioContext() {
    const ctx = createFakeAudioContext();
    createdContexts.push(ctx);
    return ctx;
  };
  t.after(() => {
    globalThis.AudioContext = prevAudioContext;
  });

  const timers = new Map();
  let nextTimerId = 1;
  const states = [];
  const generator = createDebugSignalGenerator({
    rhythmController: controller,
    setIntervalFn: (fn, ms) => {
      const id = nextTimerId++;
      timers.set(id, { fn, ms });
      return id;
    },
    clearIntervalFn: (id) => {
      timers.delete(id);
    },
    onStateChange: (state) => states.push(state),
  });

  const started = await generator.start("kick-pulse");
  assert.equal(started, true);
  const context = createdContexts[0];
  assert.ok(context);
  assert.equal(controller.sourceType, "debug-synth");
  assert.equal(controller.status, "active");

  const gainNodes = context.nodes.filter((n) => n.kind === "gain");
  const mutedAnalyserSink = gainNodes[0];
  const masterGain = gainNodes[1];
  const monitorGain = gainNodes[2];
  const analyser = context.nodes.find((n) => n.kind === "analyser");
  assert.equal(mutedAnalyserSink.gain.value, 0);
  assert.ok(monitorGain);
  assert.equal(monitorGain.gain.value, 0);
  assert.ok(monitorGain.connections.includes(context.destination));
  assert.ok(masterGain.connections.includes(analyser));
  assert.ok(masterGain.connections.includes(monitorGain));

  assert.equal(timers.size, 1);
  assert.ok(context.nodes.some((n) => n.kind === "oscillator" && n.startedAt !== null));

  generator.setMonitoring(true);
  assert.equal(generator.getState().monitoring, true);
  assert.ok(monitorGain.gain.value > 0);
  generator.setMonitoring(false);
  assert.equal(monitorGain.gain.value, 0);

  generator.setBpm(140);
  assert.equal(generator.getState().bpm, 140);

  for (const { value } of DEBUG_SYNTH_PRESETS) {
    generator.setPreset(value);
    assert.equal(generator.getState().preset, value);
    if (value === "silence-burst") {
      assert.equal(timers.size, 1);
      context.currentTime = 12.5;
      timers.values().next().value.fn();
    }
  }

  generator.stop();
  assert.equal(controller.status, "idle");
  assert.equal(controller.sourceType, "off");
  assert.equal(timers.size, 0);
  assert.equal(generator.getState().running, false);
  assert.equal(generator.getState().activeMode, "off");
  assert.equal(masterGain.disconnected, true);

  // Triggering a one-shot connects debug-synth cleanly and rejects unknown hit types.
  const hitOk = await generator.triggerOneShot("snare");
  assert.equal(hitOk, true);
  assert.equal(generator.getState().activeMode, "oneshot");
  assert.equal(controller.sourceType, "debug-synth");
  await assert.rejects(() => generator.triggerOneShot("cowbell"), RangeError);

  generator.stop();
  assert.equal(generator.getState().running, false);
  assert.ok(states.length > 0);
});

test("silence preset schedules no voices and stop cancels a pending connection without stopping another source", async (t) => {
  const prevAudioContext = globalThis.AudioContext;
  let resolvers = [];
  let createdContext = null;
  let mode = "running";
  globalThis.AudioContext = function MockAudioContext() {
    const ctx = createFakeAudioContext();
    ctx.state = mode;
    ctx.resume = () =>
      mode === "suspended"
        ? new Promise((resolve) => {
            resolvers.push(resolve);
          })
        : Promise.resolve();
    createdContext = ctx;
    return ctx;
  };
  const flushResumes = () => {
    const pending = resolvers;
    resolvers = [];
    for (const resolve of pending) resolve();
  };
  t.after(() => {
    globalThis.AudioContext = prevAudioContext;
  });

  const controller = new RhythmController();
  const generator = createDebugSignalGenerator({
    rhythmController: controller,
    setIntervalFn: () => 1,
    clearIntervalFn: () => {},
  });

  // Digital Silence connects cleanly with no oscillator voices.
  assert.equal(await generator.start("silence"), true);
  assert.equal(createdContext.nodes.filter((n) => n.kind === "oscillator").length, 0);
  generator.stop();

  // Stopping while connectNodeSource() is resuming cancels the pending synth session.
  mode = "suspended";
  const pending = generator.start("kick-pulse");
  generator.stop();
  mode = "running";
  createdContext.state = "running";
  flushResumes();
  assert.equal(await pending, false);
  assert.equal(controller.status, "idle");
  assert.equal(controller.sourceType, "off");

  // If another source takes over while pending, generator.stop() leaves the new source active.
  mode = "suspended";
  const replaced = generator.start("kick-pulse");
  const takeover = controller.connectNodeSource(
    (ctx) => ({ outputNode: ctx.createGain(), cleanup() {} }),
    { sourceType: "external-test" },
  );
  generator.stop();
  mode = "running";
  createdContext.state = "running";
  flushResumes();
  assert.equal(await replaced, false);
  assert.equal(await takeover, true);
  assert.equal(controller.sourceType, "external-test");
  controller.stop();
});
