import { getModulationLevel, MODULATION_SOURCES } from "../core/modulation-matrix.js";

const sourceLabel = (source) =>
  MODULATION_SOURCES.find(({ value }) => value === source)?.label || source;
const finite = (value) => Number.isFinite(value) ? value : null;

// Bounded numeric telemetry only. Never stores waveform samples or media tracks.
export class AudioDiagnosticsRecorder {
  constructor({ capacity = 240, eventCapacity = 32, intervalMs = 100 } = {}) {
    this.capacity = capacity;
    this.eventCapacity = eventCapacity;
    this.intervalMs = intervalMs;
    this.clear();
  }
  clear() {
    this.history = [];
    this.events = [];
    this.generation = null;
    this.lastBeatId = null;
    this.lastSampleAt = -Infinity;
  }
  record(snapshot, timestamp) {
    if (this.generation !== snapshot.generation) {
      this.clear();
      this.generation = snapshot.generation;
    }
    const levels = snapshot.levels || {};
    const id = levels.beatId || 0;
    if (this.lastBeatId !== null && id > this.lastBeatId) {
      const previous = this.events.at(-1);
      const beat = snapshot.lastBeat;
      const onset = beat?.beatId === id ? finite(beat.timestamp) : finite(levels.onsetTimestamp);
      this.events.push({
        beatId: id,
        timestamp: onset,
        strength: beat?.beatId === id ? finite(beat.strength) : finite(levels.beatStrength),
        intervalMs: previous && id === previous.beatId + 1 && onset !== null && previous.timestamp !== null
          ? finite(onset - previous.timestamp) : null,
        skippedEvents: Math.max(0, id - this.lastBeatId - 1),
      });
      if (this.events.length > this.eventCapacity) this.events.shift();
    }
    this.lastBeatId = id;
    if (timestamp - this.lastSampleAt < this.intervalMs) return;
    this.lastSampleAt = timestamp;
    this.history.push({
      timestamp,
      low: levels.low || 0, mid: levels.mid || 0,
      high: levels.high || 0, kick: levels.kick || 0,
      rms: finite(snapshot.sample?.rms),
      flux: finite(snapshot.sample?.kickFlux),
      threshold: finite(snapshot.sample?.kickThreshold),
    });
    if (this.history.length > this.capacity) this.history.shift();
  }
  snapshot() {
    return {
      history: this.history.map((sample) => ({ ...sample })),
      events: this.events.map((event) => ({ ...event })),
    };
  }
}

export function traceAudioRoutes(state, levels) {
  const frame = state.renderedParameters?.__modulationFrame || {};
  return (state.controls || []).flatMap((definition) => {
    const route = state.routes?.[definition.key];
    if (!route || route.source === "none" || definition.type !== "range") return [];
    const applied = frame[definition.key];
    const matchingFrame = applied && applied.audioSource === route.source &&
      Math.abs(applied.audioDepth - route.depth) < 1e-8 &&
      applied.baseValue === Number(state.baseParameters?.[definition.key]);
    const raw = matchingFrame ? applied.audioValue : null;
    const rendered = matchingFrame ? applied.effectiveValue : null;
    const changedByBoundary = raw !== null && Math.abs(raw - rendered) > 1e-7;
    const ceilingValue =
      matchingFrame && applied.audioCeiling !== null && applied.audioCeiling !== undefined
        ? Math.max(applied.baseValue, applied.audioCeiling)
        : null;
    const ceilingLimited =
      ceilingValue !== null &&
      raw - applied.oscillatorValue > 0 &&
      rendered < raw - 1e-7 &&
      Math.abs(rendered - Math.max(applied.oscillatorValue, ceilingValue)) <= 1e-7;
    const limit = !changedByBoundary ? null
      : definition.wrap ? "Wrapped"
        : ceilingLimited ? "Preset ceiling" : "Range limit";
    const signal = getModulationLevel(route.source, levels);
    const status = state.busy ? "Render suspended"
      : !state.playing ? "Clock paused"
        : route.depth === 0 ? "Zero depth"
          : !matchingFrame ? "Waiting for render"
            : signal <= 0.001 ? "No source envelope"
              : limit || "Modulating";
    return [{
      key: definition.key, label: definition.label || definition.key,
      source: route.source, sourceLabel: sourceLabel(route.source), depth: route.depth,
      signal,
      base: finite(Number(state.baseParameters?.[definition.key])),
      oscillator: matchingFrame ? finite(applied.oscillatorValue) : null,
      audioDelta: matchingFrame ? finite(raw - applied.oscillatorValue) : null,
      rendered: finite(rendered),
      limit, status,
    }];
  });
}

export function describeAudioDebug(snapshot, state, routes) {
  if (snapshot.error) return `Audio error: ${snapshot.error}`;
  if (snapshot.status === "requesting") return "Waiting for an audio source to be chosen.";
  if (snapshot.status !== "active") return "No audio input. Start a test signal, or connect audio from the footer.";
  if (snapshot.contextState !== "running") return `Audio context is ${snapshot.contextState}. Resume audio with a user interaction.`;
  if (!snapshot.sample || snapshot.sample.ageMs > 500) return "Audio analysis is stale. Check whether this tab is active.";
  if ((snapshot.sample.clippedFraction || 0) > 0.01) return "The input is clipping. Lower the source volume; analysis gain does not repair clipped input.";
  if (!snapshot.levels.hasSignal) return "Input connected, but below the signal gate. Digital silence should produce this result.";
  if (state.busy) return "Signal detected. Visual rendering is suspended for another task.";
  if (!state.playing) return "Signal detected. Clock paused: analysis continues, while the painting keeps its last rendered values.";
  if (!routes.length) return "Signal detected. No audio routes are assigned; choose an audio source in a parameter’s Mod drawer.";
  if (routes.every((route) => route.depth === 0)) return "Signal detected, but every audio route has zero depth.";
  return "Signal detected. Follow the route table to inspect its effect on the last rendered frame.";
}

export function createAudioDebugReport({ snapshot, state, generator, recording, routes, frozen }) {
  return {
    format: "gl-bench-audio-debug-v1",
    capturedAt: new Date().toISOString(),
    frozen,
    audio: snapshot,
    synth: generator,
    visual: {
      modelId: state.modelId,
      pattern: state.pattern,
      simulationSize: state.simulationSize,
      playing: state.playing,
      busy: state.busy,
      renderAgeMs: finite(state.renderAgeMs),
      routes,
      audioEffects: state.audioEffects || null,
    },
    recording,
  };
}
