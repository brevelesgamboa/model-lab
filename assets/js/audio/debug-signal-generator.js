export const DEBUG_SYNTH_PRESETS = Object.freeze([
  { value: "silence", label: "Digital Silence" },
  { value: "kick-pulse", label: "Kick Pulse" },
  { value: "full-kit", label: "Full Kit Groove" },
  { value: "low-70", label: "Low 70 Hz" },
  { value: "mid-600", label: "Mid 600 Hz" },
  { value: "high-6k", label: "High 6 kHz" },
  { value: "sustained-drone", label: "Sustained Drone" },
  { value: "silence-burst", label: "Silence + Burst" },
]);

export const MIN_DEBUG_BPM = 60;
export const MAX_DEBUG_BPM = 180;
export const DEFAULT_DEBUG_BPM = 120;
const LOOKAHEAD_MS = 25;
const SCHEDULE_AHEAD_SEC = 0.12;
const RESET_STALE_THRESHOLD_SEC = 0.15;
const RESET_LEAD_SEC = 0.02;
const AMP_FLOOR = 1e-4;
const FREQ_FLOOR_HZ = 28;
const MONITOR_GAIN = 0.25;

export function clampDebugBpm(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return DEFAULT_DEBUG_BPM;
  return Math.max(MIN_DEBUG_BPM, Math.min(MAX_DEBUG_BPM, Math.round(numeric)));
}

export function stepIntervalSeconds(bpm, subdivisions = 1) {
  const safeDiv = Math.max(1, Number(subdivisions) || 1);
  return 60 / clampDebugBpm(bpm) / safeDiv;
}

export function advanceLookaheadCursor(
  nextEventTime,
  currentTime,
  resetLeadSec = RESET_LEAD_SEC,
) {
  if (!Number.isFinite(nextEventTime) || nextEventTime < currentTime - RESET_STALE_THRESHOLD_SEC) {
    return currentTime + resetLeadSec;
  }
  return nextEventTime;
}

function createWhiteNoiseBuffer(context, durationSec = 1) {
  const sampleRate = Math.max(8000, context.sampleRate || 48000);
  const length = Math.max(1, Math.round(sampleRate * durationSec));
  const buffer = context.createBuffer(1, length, sampleRate);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < length; i += 1) {
    channel[i] = Math.random() * 2 - 1;
  }
  return buffer;
}

export function createDebugSignalGenerator({
  rhythmController,
  setIntervalFn = (...args) => globalThis.setInterval(...args),
  clearIntervalFn = (id) => globalThis.clearInterval(id),
  onStateChange = null,
} = {}) {
  let preset = "kick-pulse";
  let bpm = DEFAULT_DEBUG_BPM;
  let monitoring = false;
  let running = false;
  let activeMode = "off"; // "off" | "preset" | "oneshot"
  let error = null;

  let pendingToken = null;
  let context = null;
  let masterGain = null;
  let monitorGain = null;
  let noiseBuffer = null;
  let schedulerTimer = null;
  let nextStepTime = 0;
  let stepIndex = 0;
  const activeNodes = new Set();

  const notify = () => {
    try {
      onStateChange?.(getState());
    } catch {
      /* listener safety */
    }
  };

  function getState() {
    return {
      running,
      activeMode,
      preset,
      bpm,
      monitoring,
      error,
      sourceType: rhythmController?.sourceType || "off",
    };
  }

  function trackNode(node, autoDetach = true) {
    activeNodes.add(node);
    if (autoDetach && "onended" in node) {
      node.onended = () => {
        activeNodes.delete(node);
        try {
          node.disconnect();
        } catch {
          /* already disconnected */
        }
      };
    }
    return node;
  }

  function clearScheduler() {
    if (schedulerTimer !== null) {
      clearIntervalFn(schedulerTimer);
      schedulerTimer = null;
    }
  }

  function stopVoices() {
    clearScheduler();
    for (const node of [...activeNodes]) {
      activeNodes.delete(node);
      try {
        node.stop?.();
      } catch {
        /* oscillator/source may already be stopped */
      }
      try {
        node.disconnect?.();
      } catch {
        /* already disconnected */
      }
    }
  }

  function teardownGraph() {
    stopVoices();
    running = false;
    activeMode = "off";
    try {
      monitorGain?.disconnect?.();
    } catch {
      /* already disconnected */
    }
    try {
      masterGain?.disconnect?.();
    } catch {
      /* already disconnected */
    }
    masterGain = null;
    monitorGain = null;
    noiseBuffer = null;
    context = null;
    notify();
  }

  function scheduleKickVoice(time) {
    if (!context || !masterGain) return;
    const osc = trackNode(context.createOscillator());
    const gain = trackNode(context.createGain(), false);
    osc.type = "sine";
    osc.frequency.setValueAtTime(135, time);
    osc.frequency.exponentialRampToValueAtTime(
      Math.max(FREQ_FLOOR_HZ, 48),
      time + 0.085,
    );

    gain.gain.setValueAtTime(AMP_FLOOR, time);
    gain.gain.linearRampToValueAtTime(0.85, time + 0.002);
    gain.gain.exponentialRampToValueAtTime(AMP_FLOOR, time + 0.18);
    gain.gain.setValueAtTime(0, time + 0.182);

    osc.connect(gain);
    gain.connect(masterGain);
    osc.onended = () => {
      activeNodes.delete(osc);
      activeNodes.delete(gain);
      try {
        osc.disconnect();
        gain.disconnect();
      } catch {
        /* already disconnected */
      }
    };
    osc.start(time);
    osc.stop(time + 0.19);
  }

  function scheduleSnareVoice(time) {
    if (!context || !masterGain) return;
    const osc = trackNode(context.createOscillator());
    const bodyGain = trackNode(context.createGain(), false);
    osc.type = "triangle";
    osc.frequency.setValueAtTime(240, time);
    osc.frequency.exponentialRampToValueAtTime(
      Math.max(FREQ_FLOOR_HZ, 165),
      time + 0.08,
    );
    bodyGain.gain.setValueAtTime(AMP_FLOOR, time);
    bodyGain.gain.linearRampToValueAtTime(0.38, time + 0.002);
    bodyGain.gain.exponentialRampToValueAtTime(AMP_FLOOR, time + 0.09);
    bodyGain.gain.setValueAtTime(0, time + 0.092);
    osc.connect(bodyGain);
    bodyGain.connect(masterGain);
    osc.onended = () => {
      activeNodes.delete(osc);
      activeNodes.delete(bodyGain);
      try {
        osc.disconnect();
        bodyGain.disconnect();
      } catch {
        /* already disconnected */
      }
    };
    osc.start(time);
    osc.stop(time + 0.1);

    if (!noiseBuffer) noiseBuffer = createWhiteNoiseBuffer(context, 0.5);
    const noise = trackNode(context.createBufferSource());
    noise.buffer = noiseBuffer;
    const filter = trackNode(context.createBiquadFilter(), false);
    filter.type = "bandpass";
    filter.frequency.setValueAtTime(950, time);
    filter.Q.setValueAtTime(1.1, time);
    const noiseGain = trackNode(context.createGain(), false);
    noiseGain.gain.setValueAtTime(AMP_FLOOR, time);
    noiseGain.gain.linearRampToValueAtTime(0.55, time + 0.002);
    noiseGain.gain.exponentialRampToValueAtTime(AMP_FLOOR, time + 0.12);
    noiseGain.gain.setValueAtTime(0, time + 0.122);

    noise.connect(filter);
    filter.connect(noiseGain);
    noiseGain.connect(masterGain);
    noise.onended = () => {
      activeNodes.delete(noise);
      activeNodes.delete(filter);
      activeNodes.delete(noiseGain);
      try {
        noise.disconnect();
        filter.disconnect();
        noiseGain.disconnect();
      } catch {
        /* already disconnected */
      }
    };
    noise.start(time);
    noise.stop(time + 0.13);
  }

  function scheduleHatVoice(time, peak = 0.45) {
    if (!context || !masterGain) return;
    if (!noiseBuffer) noiseBuffer = createWhiteNoiseBuffer(context, 0.5);
    const noise = trackNode(context.createBufferSource());
    noise.buffer = noiseBuffer;

    const hp = trackNode(context.createBiquadFilter(), false);
    hp.type = "highpass";
    hp.frequency.setValueAtTime(4500, time);
    hp.Q.setValueAtTime(0.8, time);

    const bp = trackNode(context.createBiquadFilter(), false);
    bp.type = "bandpass";
    bp.frequency.setValueAtTime(6500, time);
    bp.Q.setValueAtTime(1.2, time);

    const gain = trackNode(context.createGain(), false);
    gain.gain.setValueAtTime(AMP_FLOOR, time);
    gain.gain.linearRampToValueAtTime(peak, time + 0.002);
    gain.gain.exponentialRampToValueAtTime(AMP_FLOOR, time + 0.045);
    gain.gain.setValueAtTime(0, time + 0.047);

    noise.connect(hp);
    hp.connect(bp);
    bp.connect(gain);
    gain.connect(masterGain);
    noise.onended = () => {
      activeNodes.delete(noise);
      activeNodes.delete(hp);
      activeNodes.delete(bp);
      activeNodes.delete(gain);
      try {
        noise.disconnect();
        hp.disconnect();
        bp.disconnect();
        gain.disconnect();
      } catch {
        /* already disconnected */
      }
    };
    noise.start(time);
    noise.stop(time + 0.055);
  }

  function scheduleBurstSlice(time, duration = 0.5) {
    if (!context || !masterGain) return;
    for (const [freq, peak] of [
      [70, 0.28],
      [600, 0.22],
      [6000, 0.16],
    ]) {
      const osc = trackNode(context.createOscillator());
      const gain = trackNode(context.createGain(), false);
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, time);
      gain.gain.setValueAtTime(AMP_FLOOR, time);
      gain.gain.linearRampToValueAtTime(peak, time + 0.01);
      gain.gain.setValueAtTime(peak, time + Math.max(0.02, duration - 0.015));
      gain.gain.exponentialRampToValueAtTime(AMP_FLOOR, time + duration);
      gain.gain.setValueAtTime(0, time + duration + 0.002);
      osc.connect(gain);
      gain.connect(masterGain);
      osc.onended = () => {
        activeNodes.delete(osc);
        activeNodes.delete(gain);
        try {
          osc.disconnect();
          gain.disconnect();
        } catch {
          /* already disconnected */
        }
      };
      osc.start(time);
      osc.stop(time + duration + 0.01);
    }
  }

  function startContinuousSines(voices) {
    if (!context || !masterGain) return;
    const now = context.currentTime;
    for (const [freq, level] of voices) {
      const osc = trackNode(context.createOscillator(), false);
      const gain = trackNode(context.createGain(), false);
      osc.type = "sine";
      osc.frequency.setValueAtTime(Math.max(FREQ_FLOOR_HZ, freq), now);
      gain.gain.setValueAtTime(AMP_FLOOR, now);
      gain.gain.linearRampToValueAtTime(level, now + 0.015);
      osc.connect(gain);
      gain.connect(masterGain);
      osc.start(now);
    }
  }

  function runLookaheadTick() {
    if (!running || !context || activeMode !== "preset") return;
    nextStepTime = advanceLookaheadCursor(nextStepTime, context.currentTime);
    const horizon = context.currentTime + SCHEDULE_AHEAD_SEC;
    while (nextStepTime < horizon) {
      if (preset === "kick-pulse") {
        scheduleKickVoice(nextStepTime);
        nextStepTime += stepIntervalSeconds(bpm, 1);
      } else if (preset === "full-kit") {
        const sub = stepIndex % 8;
        if (sub === 0 || sub === 4) scheduleKickVoice(nextStepTime);
        if (sub === 2 || sub === 6) scheduleSnareVoice(nextStepTime);
        scheduleHatVoice(nextStepTime, sub % 2 === 1 ? 0.45 : 0.25);
        stepIndex += 1;
        nextStepTime += stepIntervalSeconds(bpm, 2);
      } else if (preset === "silence-burst") {
        // 1.5s digital silence followed by 0.5s multi-band burst every 2.0s cycle.
        scheduleBurstSlice(nextStepTime + 1.5, 0.5);
        nextStepTime += 2.0;
      } else {
        break;
      }
    }
  }

  function activatePresetVoices() {
    stopVoices();
    if (!context || !masterGain || activeMode !== "preset") return;
    stepIndex = 0;
    if (preset === "silence") return;
    if (preset === "low-70") {
      startContinuousSines([[70, 0.35]]);
      return;
    }
    if (preset === "mid-600") {
      startContinuousSines([[600, 0.35]]);
      return;
    }
    if (preset === "high-6k") {
      startContinuousSines([[6000, 0.8]]);
      return;
    }
    if (preset === "sustained-drone") {
      startContinuousSines([
        [65, 0.032],
        [220, 0.016],
      ]);
      return;
    }
    nextStepTime = context.currentTime + RESET_LEAD_SEC;
    runLookaheadTick();
    schedulerTimer = setIntervalFn(runLookaheadTick, LOOKAHEAD_MS);
  }

  async function ensureConnected(mode = "preset") {
    if (
      running &&
      context &&
      masterGain &&
      rhythmController?.sourceType === "debug-synth" &&
      rhythmController?.status === "active"
    ) {
      activeMode = mode;
      return true;
    }
    error = null;
    const connection = rhythmController.connectNodeSource(
      (ctx) => {
        context = ctx;
        masterGain = ctx.createGain();
        masterGain.gain.value = 1;
        monitorGain = ctx.createGain();
        monitorGain.gain.value = monitoring ? MONITOR_GAIN : 0;
        masterGain.connect(monitorGain);
        monitorGain.connect(ctx.destination);
        running = true;
        activeMode = mode;
        return {
          outputNode: masterGain,
          cleanup: teardownGraph,
        };
      },
      { sourceType: "debug-synth" },
    );
    pendingToken = rhythmController.sessionToken;
    let connected;
    try {
      connected = await connection;
    } finally {
      pendingToken = null;
    }
    if (!connected) {
      teardownGraph();
      return false;
    }
    notify();
    return true;
  }

  async function start(nextPreset = preset) {
    if (DEBUG_SYNTH_PRESETS.some(({ value }) => value === nextPreset)) {
      preset = nextPreset;
    }
    try {
      const ok = await ensureConnected("preset");
      if (!ok) return false;
      activatePresetVoices();
      notify();
      return true;
    } catch (err) {
      error = err instanceof Error ? err.message : String(err);
      notify();
      throw err;
    }
  }

  function stop() {
    error = null;
    if (rhythmController?.sourceType === "debug-synth" ||
        (pendingToken !== null && pendingToken === rhythmController?.sessionToken)) {
      rhythmController.stop();
    } else {
      teardownGraph();
    }
  }

  function setPreset(nextPreset) {
    if (!DEBUG_SYNTH_PRESETS.some(({ value }) => value === nextPreset)) return;
    preset = nextPreset;
    if (running && activeMode === "preset") {
      activatePresetVoices();
    }
    notify();
  }

  function setBpm(nextBpm) {
    bpm = clampDebugBpm(nextBpm);
    if (
      running &&
      activeMode === "preset" &&
      (preset === "kick-pulse" || preset === "full-kit") &&
      context
    ) {
      nextStepTime = context.currentTime + RESET_LEAD_SEC;
    }
    notify();
    return bpm;
  }

  function setMonitoring(enabled) {
    monitoring = Boolean(enabled);
    if (monitorGain && context) {
      const target = monitoring ? MONITOR_GAIN : 0;
      if (typeof monitorGain.gain.setTargetAtTime === "function") {
        monitorGain.gain.setTargetAtTime(target, context.currentTime, 0.015);
      } else {
        monitorGain.gain.value = target;
      }
    }
    notify();
    return monitoring;
  }

  async function triggerOneShot(kind) {
    const mode = running && activeMode === "preset" ? "preset" : "oneshot";
    try {
      const ok = await ensureConnected(mode);
      if (!ok || !context) return false;
      const hitTime = context.currentTime + 0.005;
      if (kind === "kick") scheduleKickVoice(hitTime);
      else if (kind === "snare") scheduleSnareVoice(hitTime);
      else if (kind === "hat") scheduleHatVoice(hitTime, 0.5);
      else throw new RangeError(`Unknown one-shot trigger: ${kind}`);
      notify();
      return true;
    } catch (err) {
      error = err instanceof Error ? err.message : String(err);
      notify();
      throw err;
    }
  }

  return Object.freeze({
    start,
    stop,
    setPreset,
    setBpm,
    setMonitoring,
    triggerOneShot,
    getState,
    dispose: stop,
  });
}
