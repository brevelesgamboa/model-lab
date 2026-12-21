import { createDebugSignalGenerator } from "../audio/debug-signal-generator.js";
import {
  AudioDiagnosticsRecorder,
  traceAudioRoutes,
  describeAudioDebug,
  createAudioDebugReport,
} from "../audio/audio-diagnostics.js";
import { downloadBlob } from "../core/utils.js";

const format = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : "—";
const decibels = (value) => !Number.isFinite(value) ? "—"
  : value <= 0 ? "−∞ dBFS" : `${(20 * Math.log10(value)).toFixed(1)} dBFS`;
const COLORS = { low: "#f6c85f", mid: "#65d6c0", high: "#b9a0ff", kick: "#ff927f" };

export function createAudioDebugPanel({ panel, getState, rhythmController }) {
  if (!panel) return { update() {}, dispose() {} };
  const fields = new Map([...panel.querySelectorAll("[data-audio-debug-field]")]
    .map((node) => [node.dataset.audioDebugField, node]));
  const query = (name) => panel.querySelector(`[data-audio-debug-${name}]`);
  const preset = query("preset"), toggle = query("toggle"), monitor = query("monitor");
  const bpm = query("bpm"), bpmOut = query("bpm-out"), freeze = query("freeze");
  const routeBody = query("routes"), events = query("events"), history = query("history");
  const settings = [...panel.querySelectorAll("[data-audio-setting]")];
  const recorder = new AudioDiagnosticsRecorder();
  const abort = new AbortController();
  const on = (node, name, fn) => node?.addEventListener(name, fn, { signal: abort.signal });
  let timer = null, frozen = false, pending = false, disposed = false;
  let lastSnapshot = null, lastState = null, lastGenerator = null, lastRoutes = [], generation = null;
  let generator;
  const write = (key, value) => {
    const node = fields.get(key);
    if (node && node.textContent !== value) node.textContent = value;
  };
  const visible = () => !disposed && Boolean(getState().active) && panel.open && !document.hidden;

  function syncControls() {
    if (!generator || disposed) return;
    const state = generator.getState();
    const running = state.running && state.activeMode === "preset";
    toggle.textContent = pending ? "Starting…" : running ? "Stop Synth" : "Start Synth";
    toggle.disabled = pending;
    toggle.setAttribute("aria-pressed", String(running));
    for (const button of panel.querySelectorAll("[data-audio-debug-hit]")) button.disabled = pending;
    preset.disabled = pending;
    preset.value = state.preset;
    monitor.checked = state.monitoring;
    bpm.value = state.bpm;
    bpmOut.textContent = `${state.bpm} BPM`;
    query("status").textContent = state.error ? `Error: ${state.error}`
      : state.running ? `${state.activeMode === "oneshot" ? "One-shot" : "Test signal"} · ${state.monitoring ? "speaker monitor on" : "speaker monitor muted"}`
        : "Test synth off · speaker monitor muted by default";
    for (const input of settings) {
      const setting = input.dataset.audioSetting;
      const value = rhythmController[setting];
      if (document.activeElement !== input) input.value = value;
      const output = panel.querySelector(`[data-audio-setting-output="${setting}"]`);
      output.textContent = setting === "inputGain" ? `${format(value, 2)}×` : format(value, 3);
    }
  }

  function drawHistory() {
    const ctx = history.getContext("2d");
    if (!ctx) return;
    const width = history.width, height = history.height;
    ctx.fillStyle = "#101419";
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = "#303840";
    ctx.lineWidth = 1;
    for (const fraction of [0.25, 0.5, 0.75]) {
      const y = height - 8 - fraction * (height - 16);
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
    }
    const end = recorder.history.at(-1)?.timestamp || 0;
    for (const key of Object.keys(COLORS)) {
      ctx.strokeStyle = COLORS[key]; ctx.lineWidth = 2; ctx.beginPath();
      recorder.history.forEach((sample, index) => {
        const x = Math.max(0, width * (1 - (end - sample.timestamp) / 24000));
        const y = height - 8 - sample[key] * (height - 16);
        if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    history.setAttribute("aria-label", `Last 24 seconds of Low, Mid, High and Kick envelopes; ${recorder.history.length} samples${frozen ? ", frozen" : ""}`);
    write("samples", `${recorder.history.length} / 240 samples · ${frozen ? "frozen view" : "live"}`);
  }

  function renderRoutes(rows) {
    routeBody.replaceChildren();
    for (const route of rows) {
      const row = document.createElement("tr");
      row.dataset.audioRoute = route.key;
      for (const value of [route.label, route.sourceLabel, format(route.signal), format(route.base), format(route.oscillator), format(route.audioDelta), format(route.rendered), route.status]) {
        const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
      }
      routeBody.append(row);
    }
    query("no-routes").hidden = Boolean(rows.length);
  }

  function refresh() {
    if (!visible()) return;
    syncControls();
    if (frozen) return;
    const now = performance.now();
    const snapshot = rhythmController.getDiagnostics(now);
    const state = getState();
    recorder.record(snapshot, now);
    if (generation !== snapshot.generation) {
      generation = snapshot.generation;
      query("report-status").textContent = "";
    }
    lastSnapshot = snapshot; lastState = state; lastGenerator = generator.getState();
    lastRoutes = traceAudioRoutes(state, snapshot.levels);
    const levels = snapshot.levels, sample = snapshot.sample;
    write("source", `${snapshot.sourceType} · ${snapshot.status}`);
    write("context", snapshot.contextState);
    write("sampleRate", snapshot.sampleRate ? `${snapshot.sampleRate.toLocaleString()} Hz · FFT ${snapshot.fftSize}` : "—");
    write("latency", `${format(snapshot.baseLatencyMs, 1)} / ${format(snapshot.outputLatencyMs, 1)} ms`);
    write("age", sample ? `${format(sample.ageMs, 0)} ms` : "No sample");
    write("rms", `${decibels(sample?.rms)}${sample && !sample.waveformAvailable ? " (frequency estimate)" : ""}`);
    write("peak", decibels(sample?.peak));
    write("clipping", Number.isFinite(sample?.clippedFraction) ? `${format(sample.clippedFraction * 100, 2)}%` : "—");
    write("gate", sample ? `${levels.hasSignal ? "Signal" : "Below gate"} · RMS threshold ${sample.signalThresholdRms}` : "No sample");
    for (const key of ["low", "mid", "high", "kick", "beatStrength"]) write(key, format(levels[key]));
    write("beatId", String(levels.beatId || 0));
    write("raw", sample ? ["low", "mid", "high"].map((key) => format(sample.rawBands[key], 5)).join(" / ") : "—");
    write("gains", sample ? ["low", "mid", "high"].map((key) => format(sample.bandGains[key], 2)).join(" / ") : "—");
    write("kickFlux", format(sample?.kickFlux, 5));
    write("kickThreshold", format(sample?.kickThreshold, 5));
    write("kickDecision", sample?.kickDecision || "No sample");
    write("refractory", sample ? `${format(sample.refractoryRemainingMs, 0)} ms` : "—");
    write("renderAge", `${format(state.renderAgeMs, 0)} ms · ${state.busy ? "render suspended" : state.playing ? "clock running" : "clock paused"}`);
    const fx = state.audioEffects;
    write(
      "fxEcho",
      fx && fx.echoHoldDecay > 0.005
        ? `${format(fx.echoHoldDecay, 3)} · ${format(fx.echoHoldRemainingMs, 0)} ms`
        : "off",
    );
    write(
      "fxOffsets",
      fx
        ? `+${format(fx.echoDriftBoost, 2)} / +${format(fx.echoChromaBoost, 2)} / +${format(fx.zoomPulse * 100, 1)}%`
        : "—",
    );
    write("fxRipples", fx ? String(fx.activeAutoRipples || 0) : "—");
    const lastFx = fx?.recentEffects?.at(-1);
    write(
      "fxLast",
      lastFx
        ? `Beat ${lastFx.beatId} · ${lastFx.preset} · strength ${format(lastFx.strength, 2)} · ${lastFx.rippleAccepted ? "ripple ok" : "no ripple"}`
        : "none",
    );
    const diagnosis = describeAudioDebug(snapshot, state, lastRoutes);
    if (query("diagnosis").textContent !== diagnosis) query("diagnosis").textContent = diagnosis;
    renderRoutes(lastRoutes);
    events.replaceChildren();
    for (const beat of recorder.events.slice(-8).reverse()) {
      const item = document.createElement("li");
      item.textContent = `Beat ${beat.beatId} · strength ${format(beat.strength)} · ${beat.intervalMs === null ? "interval unavailable" : `${format(beat.intervalMs, 0)} ms since previous`}${beat.skippedEvents ? ` · ${beat.skippedEvents} events between observations` : ""}`;
      events.append(item);
    }
    query("no-events").hidden = Boolean(recorder.events.length);
    drawHistory();
  }

  generator = createDebugSignalGenerator({ rhythmController, onStateChange: syncControls });
  async function start(action) {
    if (pending) return;
    pending = true; syncControls();
    try { await action(); }
    catch { /* The generator displays its own error without hiding the controls. */ }
    finally {
      pending = false;
      if (!visible()) generator.stop();
      syncControls(); refresh();
    }
  }
  function update() {
    if (visible()) {
      if (timer === null) timer = setInterval(refresh, 100);
      refresh();
    } else {
      if (timer !== null) clearInterval(timer);
      timer = null;
      if (pending || generator.getState().running) generator.stop();
    }
  }
  on(toggle, "click", () => {
    const state = generator.getState();
    if (state.running && state.activeMode === "preset") { generator.stop(); refresh(); }
    else void start(() => generator.start(preset.value));
  });
  for (const button of panel.querySelectorAll("[data-audio-debug-hit]")) {
    on(button, "click", () => { void start(() => generator.triggerOneShot(button.dataset.audioDebugHit)); });
  }
  on(preset, "change", () => generator.setPreset(preset.value));
  on(bpm, "input", () => generator.setBpm(bpm.value));
  on(monitor, "change", () => generator.setMonitoring(monitor.checked));
  for (const input of settings) on(input, "input", () => {
    const setter = { inputGain: "setInputGain", kickOffset: "setKickOffset", kickGate: "setKickGate" }[input.dataset.audioSetting];
    rhythmController[setter](input.value); syncControls(); refresh();
  });
  on(freeze, "click", () => {
    frozen = !frozen;
    freeze.textContent = frozen ? "Resume view" : "Freeze view";
    freeze.setAttribute("aria-pressed", String(frozen));
    query("freeze-note").hidden = !frozen;
    drawHistory(); refresh();
  });
  on(query("clear"), "click", () => {
    recorder.clear(); events.replaceChildren(); query("no-events").hidden = false;
    drawHistory(); refresh();
  });
  on(query("export"), "click", () => {
    if (!lastSnapshot) refresh();
    if (!lastSnapshot) return;
    const report = createAudioDebugReport({ snapshot: lastSnapshot, state: lastState,
      generator: lastGenerator, recording: recorder.snapshot(), routes: lastRoutes, frozen });
    downloadBlob(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }), "gl-bench-audio-debug.json");
    query("report-status").textContent = "Report exported · numeric diagnostics only";
  });
  on(panel, "toggle", update);
  on(document, "visibilitychange", update);
  on(window, "beforeunload", () => generator.stop());
  const unsubscribe = rhythmController.subscribe(() => { syncControls(); refresh(); });
  syncControls();
  return {
    update,
    dispose() {
      disposed = true;
      if (timer !== null) clearInterval(timer);
      abort.abort(); unsubscribe(); generator.dispose();
    },
  };
}
