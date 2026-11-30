import {
  DEBUG_SYNTH_PRESETS,
  createDebugSignalGenerator,
} from "../audio/debug-signal-generator.js";

// DOM-only diagnostics. Rendering and probe cadence remain owned by the model.
export function createGrowthVitalityHud({
  panel,
  getModel,
  render,
  rhythmController = null,
  createSignalGenerator = createDebugSignalGenerator,
}) {
  if (!panel) return { update() {}, dispose() {} };
  let enabled =
    new URLSearchParams(globalThis.window?.location?.search || "").get(
      "growthDebug",
    ) === "1";
  let timer = null,
    audioTimer = null,
    polling = null,
    previousModel = null,
    revision = null,
    lastRefresh = -Infinity,
    lastAudioRefresh = -Infinity;
  const nodes = new Map(
    [...panel.querySelectorAll("[data-vitality-field]")].map((node) => [
      node.dataset.vitalityField,
      node,
    ]),
  );
  const rawToggle = panel.querySelector("[data-vitality-raw]");
  const audioDetails = panel.querySelector("[data-vitality-audio]");
  const audioPreset = panel.querySelector("[data-audio-debug-preset]");
  const audioToggle = panel.querySelector("[data-audio-debug-toggle]");
  const audioBpm = panel.querySelector("[data-audio-debug-bpm]");
  const audioBpmOut = panel.querySelector("[data-audio-debug-bpm-out]");
  const audioMonitor = panel.querySelector("[data-audio-debug-monitor]");
  const audioStatus = panel.querySelector("[data-audio-debug-status]");
  const audioFields = new Map(
    [...panel.querySelectorAll("[data-audio-debug-field]")].map((node) => [
      node.dataset.audioDebugField,
      node,
    ]),
  );
  const write = (key, text) => {
    const node = nodes.get(key);
    if (node && node.textContent !== text) node.textContent = text;
  };
  const writeAudioField = (key, text) => {
    const node = audioFields.get(key);
    if (node && node.textContent !== text) node.textContent = text;
  };
  const number = (value) =>
    Number.isFinite(value) ? value.toFixed(5) : "unavailable";
  const audioValue = (value) =>
    Number.isFinite(value) ? value.toFixed(3) : "0.000";
  const json = (value) => JSON.stringify(value, null, 2);

  let signalGenerator = null;
  function formatAudioStatus(state) {
    if (!state) return "Off · monitor muted by default";
    if (state.error) return `Error: ${state.error}`;
    const ctxState = rhythmController?.context?.state;
    if (
      rhythmController?.status === "active" &&
      rhythmController.sourceType &&
      rhythmController.sourceType !== "debug-synth"
    ) {
      return `External source active (${rhythmController.sourceType})`;
    }
    if (state.running && ctxState === "suspended") {
      return "AudioContext suspended · click Start Synth or interact to resume";
    }
    if (state.running && state.activeMode === "preset") {
      const presetLabel =
        DEBUG_SYNTH_PRESETS.find((item) => item.value === state.preset)?.label ||
        state.preset;
      return `Running · ${presetLabel} · ${state.monitoring ? "monitor on" : "monitor muted"}`;
    }
    if (state.running && state.activeMode === "oneshot") {
      return `One-shot active · ${state.monitoring ? "monitor on" : "monitor muted"}`;
    }
    return `Off · ${state.monitoring ? "monitor armed (unmuted)" : "monitor muted by default"}`;
  }

  function syncAudioControls() {
    if (!signalGenerator || !audioDetails) return;
    const state = signalGenerator.getState();
    const presetActive = Boolean(
      state.running && state.activeMode === "preset",
    );
    if (audioPreset && audioPreset.value !== state.preset) {
      audioPreset.value = state.preset;
    }
    if (audioToggle) {
      const nextLabel = presetActive ? "Stop Synth" : "Start Synth";
      if (audioToggle.textContent !== nextLabel) {
        audioToggle.textContent = nextLabel;
      }
      audioToggle.setAttribute("aria-pressed", String(presetActive));
    }
    if (audioBpm && audioBpm.value !== String(state.bpm)) {
      audioBpm.value = String(state.bpm);
    }
    if (audioBpmOut) {
      const bpmText = `${state.bpm} BPM`;
      if (audioBpmOut.textContent !== bpmText) {
        audioBpmOut.textContent = bpmText;
      }
    }
    if (audioMonitor) {
      audioMonitor.checked = Boolean(state.monitoring);
    }
    if (audioStatus) {
      const nextStatus = formatAudioStatus(state);
      if (audioStatus.textContent !== nextStatus) {
        audioStatus.textContent = nextStatus;
      }
    }
  }

  function refreshAudio(force = false) {
    if (!audioDetails) return;
    const model = getModel();
    if (
      !model ||
      panel.hidden ||
      !panel.open ||
      !audioDetails.open ||
      document.hidden
    ) {
      return;
    }
    const now = performance.now();
    if (!force && now - lastAudioRefresh < 70) return;
    lastAudioRefresh = now;
    const levels =
      rhythmController?.getLevels?.() || rhythmController?.levels || {};
    const sourceType = rhythmController?.sourceType || "off";
    const status = rhythmController?.status || "idle";
    writeAudioField("source", `${sourceType} · ${status}`);
    writeAudioField("low", audioValue(levels.low));
    writeAudioField("mid", audioValue(levels.mid));
    writeAudioField("high", audioValue(levels.high));
    writeAudioField("kick", audioValue(levels.kick));
    writeAudioField(
      "beatId",
      String(Math.round(Number(levels.beatId) || 0)),
    );
    writeAudioField("beatStrength", audioValue(levels.beatStrength));
    syncAudioControls();
  }

  if (audioDetails && rhythmController) {
    signalGenerator = createSignalGenerator({
      rhythmController,
      onStateChange: () => {
        syncAudioControls();
        refreshAudio(true);
      },
    });
  }

  function refresh(force = false) {
    const model = getModel();
    if (!model || panel.hidden || !panel.open || document.hidden) return;
    const now = performance.now();
    if (!force && now - lastRefresh < 250) return;
    lastRefresh = now;
    const d = model.getVitalityDiagnostics(now),
      p = d.probe;
    // Only countdown/age nodes change between telemetry arrivals.
    write(
      "countdowns",
      d.activeBlockers
        .map((name) => {
          const seconds = d.blockerDetails[name].remainingSeconds;
          return `${name}${seconds === null ? "" : ` (${seconds.toFixed(1)}s)`}`;
        })
        .join(" · ") || "none",
    );
    write(
      "age",
      p
        ? `${(p.ageMs / 1000).toFixed(1)}s old · step ${p.steps} · generation ${p.generation}`
        : "No cached probe",
    );
    write(
      "lifetime",
      d.recovery.spores
        .map((spore) => `${spore.remainingUpdates} updates`)
        .join(" / ") || "No active spores",
    );
    write("remaining-dose", number(d.recovery.remainingEnvelopeDose));
    if (revision === d.revision) return;
    revision = d.revision;
    write("state", `${d.state} · bad probes ${d.badCount}/3`);
    write("diagnosis", d.diagnosis || "none");
    write("primary", d.primaryBlocker || "none");
    write(
      "rgb",
      p
        ? `${number(p.rgbContrast)} / ${number(p.rgbEnergy)} / ${number(p.rgbDelta)}`
        : "unavailable",
    );
    write(
      "native",
      p
        ? `${number(p.nativeContrast)} / ${number(p.nativeBrightness)} / ${number(p.nativeDelta)}`
        : "unavailable",
    );
    write(
      "rgb-clipping",
      p
        ? [p.rgbClipping, p.nativeBlackCoverage, p.nativeWhiteCoverage]
            .map((value) =>
              Number.isFinite(value)
                ? `${(value * 100).toFixed(2)}%`
                : "unavailable",
            )
            .join(" / ")
        : "unavailable",
    );
    const counts = d.recovery.counters;
    write(
      "outcomes",
      counts
        ? `${counts.admitted} admitted · ${counts.applied} applied · ${counts.cancelled} cancelled · ${counts.succeeded} succeeded · ${counts.failed} failed`
        : "unavailable",
    );
    const observation = d.recovery.observation;
    write(
      "observation",
      observation
        ? `${observation.phase} · ${observation.observedUpdates}/${observation.requiredUpdates} updates · ${observation.healthyProbes} healthy probes`
        : d.recovery.lastOutcome
          ? `${d.recovery.lastOutcome.status}: ${d.recovery.lastOutcome.reason}`
          : "No attempt yet",
    );
    write(
      "hidden",
      p
        ? `${number(p.hiddenEnergy)} / ${number(p.hiddenDelta)}`
        : "unavailable",
    );
    write(
      "coverage",
      p
        ? `${p.clippingPercent.toFixed(2)}% / ${p.eligibleCoveragePercent.toFixed(2)}%`
        : "unavailable",
    );
    write(
      "probe",
      p
        ? `${p.timestamp.toFixed(1)}ms · ${p.forced ? "forced diagnostic" : "production"}`
        : d.probeError || "Waiting for a probe",
    );
    write(
      "baseline",
      `${d.baseline.status} · ${d.baseline.sampleCount}/${d.baseline.requiredSamples} · ${d.baseline.key}`,
    );
    write(
      "reference",
      json({
        reference: d.baseline.reference,
        ratios: d.baseline.ratios,
        provenance: d.baseline.provenance,
      }),
    );
    write(
      "recovery",
      `${d.recovery.activeSpores} active · ${d.recovery.attemptsRemaining}/2 attempts available · last admitted ${d.recovery.lastAdmittedAttempt ?? "never"}`,
    );
    write(
      "dose",
      `${number(d.recovery.emittedDose)} emitted · ${number(d.recovery.rateCeiling)}/update per-spore peak`,
    );
    write(
      "spores",
      json(
        d.recovery.spores.map(({ x, y, radius, mode, emittedDose }) => ({
          x,
          y,
          radius,
          mode,
          emittedDose,
        })),
      ),
    );
    write("cancellation", d.recovery.lastCancellationReason || "none");
    write("actions", json(d.actions));
    write("geometry", json(d.geometry));
    write("display", json(d.display));
    rawToggle.checked = d.display.rawStateView;
  }

  const stopAudioTimer = () => {
    if (audioTimer) {
      globalThis.clearInterval(audioTimer);
      audioTimer = null;
    }
  };
  const stopDebugSynthIfRunning = () => {
    if (signalGenerator?.getState?.().running) {
      signalGenerator.stop();
    }
  };

  function update() {
    const model = getModel();
    if (previousModel && previousModel !== model)
      previousModel.setRawStateView(false);
    if (previousModel !== model) revision = null;
    previousModel = model;
    panel.hidden = !model || !enabled;
    const visibleHud = !panel.hidden && panel.open && !document.hidden;
    if (!panel.hidden && panel.open) {
      if (!timer) timer = globalThis.setInterval(refresh, 250);
      refresh();
    } else {
      if (timer) globalThis.clearInterval(timer);
      timer = null;
      if (model) model.setRawStateView(false);
      rawToggle.checked = false;
    }
    if (!visibleHud) {
      stopAudioTimer();
      stopDebugSynthIfRunning();
    } else if (audioDetails?.open) {
      if (!audioTimer) {
        audioTimer = globalThis.setInterval(() => refreshAudio(false), 70);
      }
      refreshAudio(true);
    } else {
      stopAudioTimer();
      syncAudioControls();
    }
  }
  function keydown(event) {
    if (
      !getModel() ||
      event.repeat ||
      event.ctrlKey ||
      event.metaKey ||
      event.altKey ||
      event.key.toLowerCase() !== "d" ||
      event.target?.closest?.(
        "input, textarea, select, [contenteditable]:not([contenteditable='false'])",
      )
    )
      return;
    event.preventDefault();
    enabled = !enabled;
    if (enabled) panel.open = true;
    update();
    render();
  }
  function toggled() {
    update();
    render();
  }
  function audioToggled() {
    update();
  }
  function click(event) {
    const model = getModel();
    if (!model) return;
    const audioToggleBtn = event.target.closest("[data-audio-debug-toggle]");
    if (audioToggleBtn && signalGenerator) {
      const state = signalGenerator.getState();
      if (state.running && state.activeMode === "preset") {
        signalGenerator.stop();
      } else {
        void signalGenerator.start(audioPreset?.value).catch(() => {});
      }
      syncAudioControls();
      refreshAudio(true);
      return;
    }
    const audioHitBtn = event.target.closest("[data-audio-debug-hit]");
    if (audioHitBtn && signalGenerator) {
      const kind = audioHitBtn.dataset.audioDebugHit;
      if (kind) {
        void signalGenerator.triggerOneShot(kind).catch(() => {});
        syncAudioControls();
        refreshAudio(true);
      }
      return;
    }
    const force = event.target.closest("[data-vitality-force]");
    const spore = event.target.closest("[data-vitality-spore]");
    if (!force && !spore) return;
    if (force) {
      model.forceVitalityProbe();
      const poll = () => {
        polling = null;
        if (getModel() !== model) return;
        model.pollVitalityDiagnostics();
        refresh(true);
        if (
          model.getVitalityDiagnostics().actions.forceProbe.status === "pending"
        )
          polling = requestAnimationFrame(poll);
      };
      if (!polling) polling = requestAnimationFrame(poll);
    }
    if (spore) model.testRecoverySpore();
    refresh(true);
  }
  function rawChanged() {
    getModel()?.setRawStateView(rawToggle.checked);
    render();
    refresh(true);
  }
  function audioPresetChanged() {
    signalGenerator?.setPreset(audioPreset?.value);
  }
  function audioBpmInput() {
    signalGenerator?.setBpm(audioBpm?.value);
  }
  function audioMonitorChanged() {
    signalGenerator?.setMonitoring(Boolean(audioMonitor?.checked));
  }
  function visibilityChanged() {
    if (document.hidden) {
      stopDebugSynthIfRunning();
    }
    update();
  }
  function beforeUnload() {
    stopDebugSynthIfRunning();
  }
  const unsubscribeRhythm =
    rhythmController?.subscribe?.(() => {
      syncAudioControls();
      refreshAudio(true);
    }) || (() => {});
  panel.open = enabled;
  syncAudioControls();
  panel.addEventListener("toggle", toggled);
  panel.addEventListener("click", click);
  rawToggle.addEventListener("change", rawChanged);
  audioDetails?.addEventListener("toggle", audioToggled);
  audioPreset?.addEventListener("change", audioPresetChanged);
  audioBpm?.addEventListener("input", audioBpmInput);
  audioMonitor?.addEventListener("change", audioMonitorChanged);
  document.addEventListener("keydown", keydown);
  document.addEventListener("visibilitychange", visibilityChanged);
  globalThis.window?.addEventListener?.("beforeunload", beforeUnload);
  return {
    update,
    dispose() {
      if (timer) globalThis.clearInterval(timer);
      stopAudioTimer();
      stopDebugSynthIfRunning();
      signalGenerator?.dispose?.();
      unsubscribeRhythm();
      if (polling) cancelAnimationFrame(polling);
      previousModel?.setRawStateView(false);
      panel.removeEventListener("toggle", toggled);
      panel.removeEventListener("click", click);
      rawToggle.removeEventListener("change", rawChanged);
      audioDetails?.removeEventListener("toggle", audioToggled);
      audioPreset?.removeEventListener("change", audioPresetChanged);
      audioBpm?.removeEventListener("input", audioBpmInput);
      audioMonitor?.removeEventListener("change", audioMonitorChanged);
      document.removeEventListener("keydown", keydown);
      document.removeEventListener("visibilitychange", visibilityChanged);
      globalThis.window?.removeEventListener?.("beforeunload", beforeUnload);
    },
  };
}
