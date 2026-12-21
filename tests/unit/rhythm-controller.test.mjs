import test from "node:test";
import assert from "node:assert/strict";
import { RhythmController } from "../../assets/js/core/rhythm-controller.js";

function createMockAudio(sampleRate = 48000, fftSize = 2048) {
  const binCount = fftSize / 2;
  const binWidth = sampleRate / fftSize;
  const floatBuffer = new Float32Array(binCount).fill(-100);
  const byteBuffer = new Uint8Array(binCount).fill(0);

  const analyser = {
    fftSize,
    frequencyBinCount: binCount,
    minDecibels: -90,
    maxDecibels: -10,
    smoothingTimeConstant: 0.15,
    getFloatFrequencyData: (target) => target.set(floatBuffer),
    getByteFrequencyData: (target) => target.set(byteBuffer),
  };

  const context = {
    sampleRate,
    state: "running",
    resume: async () => {},
  };

  function setTone(frequencyHz, db = -12) {
    floatBuffer.fill(-100);
    byteBuffer.fill(0);
    const centerBin = Math.round(frequencyHz / binWidth);
    for (let offset = -2; offset <= 2; offset += 1) {
      const bin = centerBin + offset;
      if (bin >= 0 && bin < binCount) {
        const binDb = db - Math.abs(offset) * 3;
        floatBuffer[bin] = binDb;
        const norm = Math.max(
          0,
          Math.min(
            1,
            (binDb - analyser.minDecibels) /
              (analyser.maxDecibels - analyser.minDecibels),
          ),
        );
        byteBuffer[bin] = Math.round(norm * 255);
      }
    }
  }

  function setSilence() {
    floatBuffer.fill(-100);
    byteBuffer.fill(0);
  }

  return { analyser, context, setTone, setSilence, binWidth };
}

test("initial levels are zero and inactive", () => {
  const controller = new RhythmController();
  const levels = controller.getLevels();
  assert.equal(controller.sourceType, "off");
  assert.equal(levels.low, 0);
  assert.equal(levels.mid, 0);
  assert.equal(levels.high, 0);
  assert.equal(levels.kick, 0);
  assert.equal(levels.kickOnset, 0);
  assert.equal(levels.activity, 0);
  assert.equal(levels.hasSignal, false);
});

test("complete silence rejects signal and returns silent levels without auto-gain blowup", () => {
  const controller = new RhythmController();
  const mock = createMockAudio();
  controller.context = mock.context;
  controller.analyser = mock.analyser;
  controller.frequencyData = new Uint8Array(mock.analyser.frequencyBinCount);
  controller.floatFrequencyData = new Float32Array(
    mock.analyser.frequencyBinCount,
  );
  controller.status = "active";

  mock.setSilence();
  const levels = controller.update(100);
  assert.equal(levels.hasSignal, false);
  assert.equal(levels.low, 0);
  assert.equal(levels.mid, 0);
  assert.equal(levels.high, 0);
  assert.equal(levels.kick, 0);
  assert.equal(levels.kickOnset, 0);
  assert.equal(levels.activity, 0);
});

test("sustained ambient drone preserves low level without decaying to zero", () => {
  const controller = new RhythmController();
  const mock = createMockAudio();
  controller.context = mock.context;
  controller.analyser = mock.analyser;
  controller.frequencyData = new Uint8Array(mock.analyser.frequencyBinCount);
  controller.floatFrequencyData = new Float32Array(
    mock.analyser.frequencyBinCount,
  );
  controller.status = "active";

  // Simulate continuous 60 Hz ambient sub-bass drone at -20 dBFS
  mock.setTone(60, -20);

  let levels = null;
  // Step for 4 seconds at 60 fps
  for (let frame = 0; frame <= 240; frame += 1) {
    const timestamp = frame * 16.666;
    levels = controller.update(timestamp);
  }

  assert.ok(levels.hasSignal, "Ambient drone should register as active signal");
  assert.ok(
    levels.low > 0.35,
    `Ambient low level (${levels.low}) should remain elevated, not adapted out`,
  );
  assert.ok(
    levels.kickOnset < 0.1,
    `Ambient drone should not trigger kick shockwaves (kickOnset = ${levels.kickOnset})`,
  );
});

test("repeated kicks at 120 BPM trigger onsets and re-arm reliably", () => {
  const controller = new RhythmController();
  const mock = createMockAudio();
  controller.context = mock.context;
  controller.analyser = mock.analyser;
  controller.frequencyData = new Uint8Array(mock.analyser.frequencyBinCount);
  controller.floatFrequencyData = new Float32Array(
    mock.analyser.frequencyBinCount,
  );
  controller.status = "active";

  const beatIntervalMs = 500; // 120 BPM
  const kickDurationMs = 60;
  let shockwaveTriggers = 0;
  let beatArmed = true;
  let lastBeatTime = -1000;

  // Simulate 4 beats (2000 ms)
  const totalFrames = 120;
  const frameDurationMs = 16.666;

  for (let frame = 0; frame < totalFrames; frame += 1) {
    const timestamp = frame * frameDurationMs;
    const timeInBeat = timestamp % beatIntervalMs;

    if (timeInBeat < kickDurationMs) {
      mock.setTone(55, -8); // loud kick hit
    } else {
      mock.setSilence();
    }

    const levels = controller.update(timestamp);
    const triggerLevel = levels.kickOnset;

    if (triggerLevel < 0.25) {
      beatArmed = true;
    }

    const elapsed = timestamp - lastBeatTime;
    if (beatArmed && triggerLevel >= 0.55 && elapsed >= 180) {
      lastBeatTime = timestamp;
      beatArmed = false;
      shockwaveTriggers += 1;
    }
  }

  assert.equal(
    shockwaveTriggers,
    4,
    `Expected all 4 beats to trigger shockwaves, got ${shockwaveTriggers}`,
  );
});

test("kick sustain modulation envelope holds before releasing", () => {
  const controller = new RhythmController();
  const mock = createMockAudio();
  controller.context = mock.context;
  controller.analyser = mock.analyser;
  controller.frequencyData = new Uint8Array(mock.analyser.frequencyBinCount);
  controller.floatFrequencyData = new Float32Array(
    mock.analyser.frequencyBinCount,
  );
  controller.status = "active";

  // Hit a kick at t = 0
  mock.setTone(55, -8);
  const hitLevels = controller.update(0);
  assert.ok(hitLevels.kick >= 0.55, "Kick envelope should spike on hit");
  assert.ok(hitLevels.kickOnset >= 0.55, "Kick onset should spike on hit");

  // Silence follows at t = 40 ms (within hold window of 45 ms)
  mock.setSilence();
  const holdLevels = controller.update(40);
  assert.ok(
    holdLevels.kick >= 0.5,
    "Kick modulation envelope should hold sustain across hold window",
  );
  assert.ok(
    holdLevels.kickOnset < 0.35,
    "Kick onset should decay rapidly to allow re-arming",
  );

  // At t = 150 ms (well into release)
  const releaseLevels = controller.update(150);
  assert.ok(
    releaseLevels.kick < holdLevels.kick,
    "Kick modulation envelope should release smoothly",
  );
  assert.ok(releaseLevels.kickOnset < 0.1, "Kick onset should be near zero");
});

test("quiet audio is boosted by auto-gain within safe limits", () => {
  const controller = new RhythmController();
  const mock = createMockAudio();
  controller.context = mock.context;
  controller.analyser = mock.analyser;
  controller.frequencyData = new Uint8Array(mock.analyser.frequencyBinCount);
  controller.floatFrequencyData = new Float32Array(
    mock.analyser.frequencyBinCount,
  );
  controller.status = "active";

  // Quiet track at -30 dBFS
  mock.setTone(65, -30);

  let levels = null;
  for (let frame = 0; frame <= 180; frame += 1) {
    levels = controller.update(frame * 16.666);
  }

  assert.ok(
    levels.hasSignal,
    "Quiet audio above noise floor should register as signal",
  );
  assert.ok(
    levels.low > 0.15,
    `Quiet audio should be scaled up to audible level, got low = ${levels.low}`,
  );
  assert.ok(levels.low <= 1.0, "Quiet audio should not exceed unit clamp");
});

test("fallback to frequencyData if floatFrequencyData is missing", () => {
  const controller = new RhythmController();
  const mock = createMockAudio();
  controller.context = mock.context;
  controller.analyser = mock.analyser;
  controller.frequencyData = new Uint8Array(mock.analyser.frequencyBinCount);
  controller.floatFrequencyData = null; // simulate environment without float buffer
  controller.status = "active";

  mock.setTone(60, -15);
  const levels = controller.update(100);
  assert.ok(levels.hasSignal);
  assert.ok(levels.low > 0);
});

function configuredController() {
  const controller = new RhythmController();
  const mock = createMockAudio();
  controller.context = mock.context;
  controller.analyser = mock.analyser;
  controller.frequencyData = new Uint8Array(mock.analyser.frequencyBinCount);
  controller.floatFrequencyData = new Float32Array(
    mock.analyser.frequencyBinCount,
  );
  controller.status = "active";
  return { controller, mock };
}

test("global detector settings clamp, preserve defaults and reject invalid input", () => {
  const controller = new RhythmController();
  assert.equal(controller.inputGain, 1);
  assert.equal(controller.kickOffset, 0.06);
  assert.equal(controller.kickGate, 0.04);
  let changes = 0;
  controller.subscribe(() => (changes += 1));
  assert.equal(controller.setInputGain(10), 3);
  assert.equal(controller.setInputGain(10), 3);
  assert.equal(changes, 1);
  assert.equal(controller.setInputGain(-1), 0.1);
  assert.equal(controller.setKickOffset(1), 0.25);
  assert.equal(controller.setKickGate(-1), 0);
  assert.equal(controller.setKickOffset(NaN), 0.25);
  assert.equal(controller.setInputGain(Infinity), 0.1);
});

test("gain cannot change raw-domain onset detection or replay a held tone", () => {
  const low = configuredController(),
    high = configuredController();
  low.controller.setInputGain(0.3);
  high.controller.setInputGain(2);
  low.mock.setTone(55, -24);
  high.mock.setTone(55, -24);
  const lo = low.controller.update(100),
    hi = high.controller.update(100);
  assert.ok(hi.low > lo.low);
  assert.equal(hi.beatId, lo.beatId);
  assert.equal(hi.beatStrength, lo.beatStrength);
  const bytes = high.controller.frequencyData,
    floats = high.controller.floatFrequencyData;
  for (let t = 117; t < 3000; t += 17) {
    high.controller.setInputGain(t % 2 ? 3 : 0.1);
    assert.equal(high.controller.update(t).beatId, 1);
  }
  assert.equal(high.controller.frequencyData, bytes);
  assert.equal(high.controller.floatFrequencyData, floats);
});

test("accepted beat ids are unique, refractory and monotonic across reset and sessions", () => {
  const { controller, mock } = configuredController();
  mock.setTone(55, -8);
  assert.equal(controller.update(0).beatId, 1);
  assert.equal(controller.update(0).beatId, 1);
  mock.setSilence();
  controller.update(40);
  mock.setTone(55, -8);
  assert.equal(controller.update(100).beatId, 1);
  mock.setSilence();
  controller.update(140);
  mock.setTone(55, -8);
  const beat = controller.update(180);
  assert.equal(beat.beatId, 2);
  assert.equal(beat.onsetTimestamp, 180);
  const generation = beat.generation;
  controller.resetAnalysis();
  assert.ok(controller.getLevels().generation > generation);
  mock.setSilence();
  controller.update(200);
  mock.setTone(55, -8);
  assert.equal(controller.update(400).beatId, 3);
});

test("float waveform gating preserves quiet bands, rejects DC and reuses both waveform interfaces", () => {
  const { controller, mock } = configuredController();
  let amplitude = 0.001;
  mock.analyser.getFloatTimeDomainData = (buffer) => {
    for (let i = 0; i < buffer.length; i++)
      buffer[i] = amplitude * Math.sin(i * 0.13);
  };
  mock.analyser.getByteTimeDomainData = (buffer) => buffer.fill(128);
  mock.setTone(4000, -35);
  for (let t = 0; t <= 1000; t += 16) controller.update(t);
  assert.equal(controller.getLevels().hasSignal, true);
  assert.ok(controller.getLevels().high > controller.getLevels().mid);
  const floats = controller.floatTimeDomainData,
    bytes = controller.getTimeDomainData();
  amplitude = 0;
  controller.update(1016);
  assert.equal(controller.getLevels().hasSignal, false);
  assert.equal(controller.floatTimeDomainData, floats);
  assert.equal(controller.getTimeDomainData(), bytes);
  mock.analyser.getFloatTimeDomainData = (buffer) => buffer.fill(0.5);
  assert.equal(controller.update(1032).hasSignal, false);
});

test("silence, suspended contexts and hidden-tab gaps decay stale envelopes without false resume kicks", () => {
  const { controller, mock } = configuredController();
  mock.setTone(55, -8);
  controller.update(0);
  mock.context.state = "suspended";
  for (let t = 16; t < 500; t += 16) controller.update(t);
  assert.equal(controller.getLevels().hasSignal, false);
  assert.ok(controller.getLevels().kick < 0.1);
  mock.context.state = "running";
  assert.equal(controller.update(500).beatId, 1);
  const generation = controller.generation;
  const resumed = controller.update(5000);
  assert.ok(resumed.generation > generation);
  assert.equal(resumed.beatId, 1);
  mock.setSilence();
  for (let t = 5016; t < 15000; t += 16) controller.update(t);
  assert.ok(controller.getLevels().low < 1e-6);
  assert.ok(controller.getLevels().activity < 0.002);
});

test("band envelopes use their individual attack/release constants and activity releases slowly", () => {
  for (const [key, frequency, attack, release] of [
    ["low", 70, 0.05, 0.35],
    ["mid", 500, 0.08, 0.45],
    ["high", 4000, 0.025, 0.2],
  ]) {
    const { controller, mock } = configuredController();
    mock.setSilence();
    controller.update(0);
    mock.setTone(frequency, -20);
    const hit = controller.update(50);
    const limits = { low: [28, 160], mid: [160, 2000], high: [2000, 12000] };
    const raw = controller.linearBandRMS(...limits[key]);
    const floor = Math.min(0.0002, raw * 0.1);
    const gain = Math.min(
      12,
      controller.inputGain / Math.max(0.025, controller.bandPeaks[key] - floor),
    );
    const target = Math.sqrt(Math.min(1, (raw - floor) * gain));
    assert.ok(
      Math.abs(hit[key] - target * (1 - Math.exp(-0.05 / attack))) < 1e-10,
      key,
    );
    mock.setSilence();
    const quiet = controller.update(100);
    assert.ok(
      Math.abs(quiet[key] - hit[key] * Math.exp(-0.05 / release)) < 1e-10,
      key,
    );
    assert.ok(
      Math.abs(quiet.activity - hit.activity * Math.exp(-0.05 / 1.5)) < 1e-10,
    );
  }
});

test("connectNodeSource connects debug-synth node graphs, enforces session tokens, and cleans up on stop", async () => {
  const controller = new RhythmController();
  let cleanedUp = 0;
  let resumeCalls = 0;
  const mockAnalyser = {
    fftSize: 2048,
    frequencyBinCount: 1024,
    minDecibels: -90,
    maxDecibels: -10,
    smoothingTimeConstant: 0.15,
    connectedTo: [],
    connect(dest) {
      this.connectedTo.push(dest);
      return dest;
    },
    disconnect() {},
  };
  const makeGain = () => ({
    gain: { value: 1 },
    connectedTo: [],
    disconnected: false,
    connect(dest) {
      this.connectedTo.push(dest);
      return dest;
    },
    disconnect() {
      this.disconnected = true;
    },
  });
  controller.context = {
    sampleRate: 48000,
    state: "running",
    destination: { kind: "dest" },
    resume: async () => {
      resumeCalls += 1;
    },
    createAnalyser: () => mockAnalyser,
    createGain: makeGain,
  };

  const outputNode = {
    connectedTo: [],
    disconnected: false,
    connect(dest) {
      this.connectedTo.push(dest);
      return dest;
    },
    disconnect() {
      this.disconnected = true;
    },
  };

  const ok = await controller.connectNodeSource(
    () => ({
      outputNode,
      cleanup: () => {
        cleanedUp += 1;
      },
    }),
    { sourceType: "debug-synth" },
  );
  assert.equal(ok, true);
  assert.equal(resumeCalls, 0);
  assert.equal(controller.status, "active");
  assert.equal(controller.sourceType, "debug-synth");
  assert.ok(outputNode.connectedTo.includes(mockAnalyser));
  assert.equal(cleanedUp, 0);

  controller.stop();
  assert.equal(cleanedUp, 1);
  assert.equal(controller.status, "idle");
  assert.equal(controller.sourceType, "off");
  assert.equal(outputNode.disconnected, true);

  // Stale session token cancels cleanly if stop() fires while resuming.
  let resolveResume;
  const suspendedContext = {
    sampleRate: 48000,
    state: "suspended",
    destination: { kind: "dest" },
    resume: () =>
      new Promise((resolve) => {
        resolveResume = resolve;
      }),
    createAnalyser: () => mockAnalyser,
    createGain: makeGain,
  };
  controller.context = suspendedContext;
  const pending = controller.connectNodeSource(() => ({ outputNode }), {
    sourceType: "debug-synth",
  });
  controller.stop();
  suspendedContext.state = "running";
  resolveResume();
  assert.equal(await pending, false);
  assert.equal(controller.status, "idle");
});

test("getDiagnostics reports cached telemetry, kick decisions, waveform clipping, and stays immutable", () => {
  const controller = new RhythmController();
  const initial = controller.getDiagnostics(100);
  assert.equal(initial.status, "idle");
  assert.equal(initial.contextState, "not-created");
  assert.equal(initial.sample, null);
  assert.equal(initial.lastBeat, null);
  assert.equal(initial.levels.onsetTimestamp, null);

  const { controller: primed, mock: primedMock } = configuredController();
  primed.resetAnalysis();
  primedMock.setTone(55, -8);
  primed.update(100);
  assert.equal(primed.getDiagnostics(100).sample.kickDecision, "priming");

  const { controller: active, mock } = configuredController();
  mock.setSilence();
  active.update(100);
  assert.equal(active.getDiagnostics(125).sample.kickDecision, "silence");
  assert.equal(active.getDiagnostics(125).sample.ageMs, 25);
  assert.equal(active.getDiagnostics(125).sample.waveformAvailable, false);
  assert.equal(active.getDiagnostics(125).sample.peak, null);
  assert.equal(active.getDiagnostics(125).sample.clippedFraction, null);

  // Float waveform enables RMS, peak, DC offset, and clipping diagnostics.
  let wave = new Float32Array(mock.analyser.fftSize);
  mock.analyser.getFloatTimeDomainData = (target) => target.set(wave);
  for (let i = 0; i < wave.length; i += 1) {
    wave[i] = i % 2 === 0 ? 1.0 : -1.0;
  }
  mock.setTone(500, -18);
  active.update(150);
  const clipped = active.getDiagnostics(150);
  assert.equal(clipped.sample.waveformAvailable, true);
  assert.equal(clipped.sample.peak, 1);
  assert.equal(clipped.sample.clippedFraction, 1);
  assert.equal(clipped.sample.kickDecision, "low-energy");

  // Quiet kick-band energy rejects as low-energy after priming.
  wave.fill(0);
  for (let i = 0; i < wave.length; i += 1) {
    wave[i] = i % 2 === 0 ? 0.05 : -0.05;
  }
  active.update(200);
  assert.equal(active.getDiagnostics(200).sample.kickDecision, "low-energy");

  // Strong kick onset accepts, then refractory blocks rapid follow-up, then below-threshold holds steady.
  mock.setTone(55, -8);
  active.update(250);
  const accepted = active.getDiagnostics(260);
  assert.equal(accepted.sample.kickDecision, "accepted");
  assert.equal(accepted.sample.refractoryRemainingMs, 160);
  assert.equal(accepted.lastBeat.beatId, 1);
  assert.equal(accepted.lastBeat.timestamp, 250);
  const strength = accepted.lastBeat.strength;
  assert.ok(strength > 0);

  // Mutating returned snapshot objects never mutates controller state.
  accepted.sample.rawBands.low = 999;
  accepted.sample.bandGains.low = 999;
  accepted.lastBeat.strength = 0;
  assert.notEqual(active.getDiagnostics(260).sample.rawBands.low, 999);
  assert.notEqual(active.getDiagnostics(260).sample.bandGains.low, 999);
  assert.equal(active.getDiagnostics(260).lastBeat.strength, strength);

  mock.setSilence();
  active.update(280);
  assert.equal(active.getDiagnostics(280).lastBeat.beatId, 1);
  assert.equal(active.getDiagnostics(280).lastBeat.strength, strength);

  mock.setTone(55, -4);
  active.update(320);
  assert.equal(active.getDiagnostics(320).sample.kickDecision, "refractory");
  assert.equal(active.getDiagnostics(320).sample.refractoryRemainingMs, 90);

  active.update(500);
  assert.equal(active.getDiagnostics(500).sample.kickDecision, "below-threshold");

  // Sample gap > 500ms resets analysis and reports sample-gap.
  active.update(1200);
  assert.equal(active.getDiagnostics(1200).sample.kickDecision, "sample-gap");
  assert.equal(active.getDiagnostics(1200).lastBeat, null);
});
