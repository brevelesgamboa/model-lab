import {
  initializeWorkbenchShell,
  updateRangeProgress,
} from "./ui/workbench-shell.js";
import {
  defaultParameters,
  sanitizeParameters as sanitizedStoredParameters,
  supportsModulation,
  captureCapabilities,
} from "./core/model-contract.js";
import { createPlaybackController } from "./app/playback-controller.js";
import {
  createNavigationController,
  resolveView,
} from "./app/navigation-controller.js";
import { createRenderController } from "./app/render-controller.js";
import {
  createControlsController,
  renderModelTechnicalInfo,
  formatControlValue,
  precisionFromStep,
  coerceRangeValue,
} from "./app/controls-controller.js";
import { createResynthesisController } from "./app/resynthesis-controller.js";
import { createNeuronGallery } from "./ui/neuron-gallery.js";
import { CURATED_NEURONS } from "./models/neural-growth/neuron-archetypes.js";
import { createGrowthController } from "./app/growth-controller.js";
import { createCorticalController } from "./app/cortical-controller.js";
import { createDomeController } from "./app/dome-controller.js";
import { createExportController } from "./capture/export-controller.js";
import { ModelRegistry } from "./core/model-registry.js";
import { ExperimentStore } from "./core/experiment-store.js";
import { AsyncCanvasMetrics } from "./core/async-canvas-metrics.js";
import {
  qualityOptions,
  resolveQuality,
  detectCapabilities,
} from "./core/quality.js";
import { rhythmController } from "./core/rhythm-controller.js";
import { terminal } from "./ui/terminal.js";
import { displayMessage } from "./ui/messages.js";
import { applyAudioPreset } from "./models/neural-growth/audio-response.js";
import { GROWTH_BRUSH_KEYS } from "./ui/growth-control-sections.js";
import { makeModulationPanel as buildModulationPanel } from "./ui/modulation-panel.js";
import {
  updateAudioUi,
  toggleAudioInput,
  drawAudioMeter,
} from "./audio/monitor.js";
import {
  AudioVisualizerOverlay,
  initVisualizerUi,
} from "./audio/visualizer-overlay.js";
import { createNcaTrainerController } from "./studio/nca-trainer-controller.js";
import { collectElements } from "./app/dom-elements.js";
import {
  createArchiveController,
  formatArchiveTime,
} from "./archive/archive-controller.js";
import { createHqGallery } from "./capture/hq-gallery.js";
import {
  CLASSIC_FRACTAL_VIEWS,
  FRACTAL_EXPLORE_ROUTE_IDS,
  FRACTAL_ROUTE_IDS,
  LEGACY_PANEL_STORAGE_KEY,
  LEGACY_QUALITY_STORAGE_KEY,
  PANEL_STORAGE_KEY,
  QUALITY_STORAGE_KEY,
} from "./app/config.js";
import {
  applyAudioModulation,
  audioModulationDelta,
  audioMatrixForModel,
  getAudioRoute,
  hasActiveAudioRoute,
  restoreAudioMatrix,
  updateModulationBounds,
} from "./core/modulation-matrix.js";
import {
  sanitizeLfoConfig,
  applyLfo,
  defaultLfoConfig,
  hasActiveLfo,
  lfoPhaseAt,
  lfoSignalAt,
} from "./core/lfo.js";
import { clamp, deepClone, randomSeed } from "./core/utils.js";

const elements = collectElements();

const registry = new ModelRegistry();
const capabilities = detectCapabilities();
const modelParameterState = new Map();
const modelLfoState = new Map();
const controlElements = new Map();
let previewGallery = null;
let currentModel = registry.getDefault();
let currentParameters = {};
let currentLfoState = {};
let latestRender = null;
let animationEnabled = false;
let animationEpoch = performance.now();
let lastTimeSeconds = 0;
let lastRenderedAt = 0;
let lastAnalyzedAt = 0;
let frameCounter = 0;
let animationHandle = 0;
let gifEncoding = false;
let hqRendering = false;
let liveResolutionScale = 1;
let canvasGesture = null;
const touchPoints = new Map();
let smoothedRenderMs = 12;
let fpsFrameCount = 0;
let reportedFps = 0;
let fpsWindowStartedAt = performance.now();
let lastLiveResizeAt = 0;
let lastControlUiAt = 0;
let currentView = "lab";
let resynthesisReleasePending = false;
let resynthesisReleaseError = null;
let panelVisibility = readPanelVisibility();
let qualityMode = readQualityMode();
let qualityProfile = resolveQuality(qualityMode, capabilities);
const canvasMetrics = new AsyncCanvasMetrics(() => {
  currentModel?.setVitalityDisplayMetrics?.(canvasMetrics.sample);
  if (!latestRender || currentModel.getCanvasMetrics) return;
  const commonMetrics = canvasMetrics.value;
  latestRender.commonMetrics = commonMetrics;
  latestRender.metrics = { ...latestRender.metrics, ...commonMetrics };
});

const renderer = createRenderController({
  getSnapshot({
    forceAnalysis = false,
    timeSeconds = lastTimeSeconds,
    advanceSimulation = false,
  } = {}) {
    if (
      !currentModel?.available ||
      currentView !== "lab" ||
      document.hidden ||
      playback.isSuspended() ||
      gifEncoding ||
      hqRendering
    )
      return null;
    currentModel.setDiagnosticsBaseParameters?.(currentParameters);
    return {
      model: currentModel,
      canvas: elements.canvas,
      parameters: effectiveParametersAt(timeSeconds),
      timeSeconds,
      forceAnalysis,
      advanceSimulation: advanceSimulation && playback.isActive(),
    };
  },
  onStart() {
    if (!playback.isActive()) {
      resizeLiveCanvas({ render: false });
      elements.renderState.textContent = "RENDERING";
      elements.renderState.classList.add("is-processing");
    }
  },
  onFrame: acceptRenderedFrame,
  onError(error) {
    elements.renderState.textContent = "RENDER ERROR";
    elements.renderState.classList.remove("is-processing");
    terminal("RENDER", error.message, "warning");
    setStatus("RENDER ERROR");
  },
});
const playback = createPlaybackController({
  getModel: () => currentModel,
  getEnabled: () => animationEnabled,
  getView: () => currentView,
  isHidden: () => document.hidden || gifEncoding || hqRendering,
  onResume: () => {
    animationEpoch = performance.now() - lastTimeSeconds * 1000;
  },
});
const navigation = createNavigationController({
  elements,
  onNavigate(view) {
    if (currentView !== view) renderer.invalidate();
    currentView = view;
    playback.sync();
    growthController.update();
    resynthesisController.update();
    if (view === "about" && !previewGallery) {
      previewGallery = createNeuronGallery({
        neurons: CURATED_NEURONS,
        parameters: { targetLayer: "mixed_6c", targetChannel: -1 },
        previewBridge: registry.neuronPreviews,
      });
      document
        .getElementById("neuron-preview-library")
        .append(previewGallery.element);
    }
    if (view === "saved") archiveController.render();
    if (view === "experiments") void ncaTrainerController.refreshPanels();
    if (view === "lab") renderCurrentFrame({ forceAnalysis: true });
    setStatus(`${view.toUpperCase()} VIEW`);
  },
});
const withExclusiveCompute = (operation) =>
  playback.withExclusiveCompute(async () => {
    await renderer.waitForIdle();
    return operation();
  });
const resynthesisController = createResynthesisController({
  elements,
  getModel: () => currentModel,
  getParameters: () => currentParameters,
  getView: () => currentView,
  isBusy: () => resynthesisReleasePending,
  render: renderCurrentFrame,
  setStatus,
});

const growthController = createGrowthController({
  elements,
  getModel: () => currentModel,
  getView: () => currentView,
  render: renderCurrentFrame,
  getAudioDebugState: () => ({
    modelId: currentModel.id,
    pattern: currentParameters.pattern,
    simulationSize: currentModel.simulationSize,
    controls: currentModel.controls.filter((definition) =>
      supportsModulation(currentModel, definition),
    ),
    baseParameters: currentParameters,
    routes: audioMatrixForModel(currentModel.id),
    renderedParameters: latestRender?.effectiveParameters,
    renderAgeMs: latestRender
      ? performance.now() - latestRender.renderedAt
      : null,
    playing: playback.isActive(),
    busy: playback.isSuspended() || gifEncoding || hqRendering,
    audioEffects: currentModel.getAudioEffectDiagnostics?.() || null,
  }),
  setAnimation,
  setStatus,
  withExclusiveCompute,
  onParameterChange: (key, value) => {
    currentParameters[key] = value;
    currentModel?.onParameterChange?.(key, value);
    const defaults = currentModel?.parameterDefaultsForChange?.(key, value);
    if (defaults) {
      currentParameters = sanitizedStoredParameters(currentModel, {
        ...currentParameters,
        ...defaults,
      });
    }
    modelParameterState.set(currentModel.id, deepClone(currentParameters));
    markPresetCustom();
    if (!GROWTH_BRUSH_KEYS.includes(key)) controlsController.syncValues();
    growthController.update();
    renderCurrentFrame({ forceAnalysis: true });
  },
});
const corticalController = createCorticalController({
  elements,
  getModel: () => currentModel,
  model: registry.get("cortical-topography"),
  render: renderCurrentFrame,
  canInteract: () =>
    currentView === "lab" &&
    !gifEncoding &&
    !hqRendering &&
    !playback.isSuspended(),
});
const domeController = createDomeController({
  elements,
  getModel: () => currentModel,
  model: registry.get("cortical-dream-dome"),
  render: renderCurrentFrame,
  canInteract: () =>
    currentView === "lab" &&
    !gifEncoding &&
    !hqRendering &&
    !playback.isSuspended(),
  onParameterChange: (key, value) => {
    currentParameters[key] = value;
    modelParameterState.set(currentModel.id, deepClone(currentParameters));
    markPresetCustom();
  },
  openGrowthGallery: (options) => growthController.openGallery(options),
});
const controlsController = createControlsController({
  elements,
  controlElements,
  getModel: () => currentModel,
  getParameters: () => currentParameters,
  getLfoState: () => currentLfoState,
  onPreset(preset) {
    applyParameterSet(
      { ...currentParameters, ...preset.parameters },
      { presetName: preset.name },
    );
    terminal("PRESET", `${preset.name} loaded`);
    setStatus(`${preset.name} loaded`);
  },
  onRange: syncRangeControl,
  onValue(definition, value) {
    currentParameters[definition.key] = value;
    if (
      definition.key === "audioPreset" &&
      currentModel.id === "neural-growth"
    ) {
      applyAudioPreset(
        currentModel.id,
        value,
        currentModel.controls
          .filter((def) => supportsModulation(currentModel, def))
          .map(({ key }) => key),
      );
      currentModel.cancelAudio();
      for (const [key, control] of controlElements)
        control.syncAudioRoute?.(getAudioRoute(currentModel.id, key));
      updateLfoCount();
      if (hasActiveAudioRoute(currentModel.id))
        setAnimation(true, { log: false });
    }
    // Discard obsolete completion callbacks, without discarding GPU state.
    if (currentModel.onParameterChange?.(definition.key, value)) {
      renderer.invalidate();
      const defaults = currentModel.parameterDefaultsForChange?.(
        definition.key,
        value,
        currentParameters,
      );
      if (defaults) {
        currentParameters = sanitizedStoredParameters(currentModel, {
          ...currentParameters,
          ...defaults,
        });
        controlsController.syncValues();
      }
    }
    modelParameterState.set(currentModel.id, deepClone(currentParameters));
    markPresetCustom();
    invalidateCurrentRun("PARAMETERS CHANGED");
    if (currentModel.id === "neural-growth") {
      if (
        [
          "pattern",
          "resonanceMode",
          "audioPreset",
          "palette",
          "channelView",
          "coordinateTransform",
        ].includes(definition.key)
      ) {
        controlsController.syncGuidance([
          "pattern",
          "resonanceMode",
          "audioPreset",
          "palette",
        ]);
      }
      growthController.update();
    }
    renderCurrentFrame({ forceAnalysis: true });
  },
  onInfo: showParameterInfo,
  makeModulationPanel,
  onModulationOpen: () =>
    requestAnimationFrame(() =>
      updateEffectiveControlReadouts(effectiveParametersAt(lastTimeSeconds)),
    ),
});

function acceptRenderedFrame({
  model,
  result,
  parameters,
  timeSeconds,
  forceAnalysis,
  renderMilliseconds,
}) {
  const now = performance.now();
  const activelyMoving = modelNeedsAnimation() || Boolean(model.isRunning);
  const interval = activelyMoving
    ? Math.max(1000, qualityProfile.analysisInterval)
    : qualityProfile.analysisInterval;
  const shouldAnalyze =
    forceAnalysis || !latestRender || now - lastAnalyzedAt >= interval;
  const commonMetrics = model.getCanvasMetrics
    ? model.getCanvasMetrics(elements.canvas, shouldAnalyze)
    : canvasMetrics.read(elements.canvas, shouldAnalyze, {
        modelId: model.id,
        frameId: frameCounter,
        ...model.getVitalityFrameContext?.(),
      });
  if (shouldAnalyze) lastAnalyzedAt = now;
  latestRender = {
    renderedAt: now,
    backend: result?.backend || model.backend,
    modelMetrics: result?.modelMetrics || {},
    commonMetrics,
    metrics: {
      ...commonMetrics,
      inferenceMs: Number(result?.inferenceMs) || 0,
    },
    effectiveParameters: parameters,
    timeSeconds,
  };
  if (forceAnalysis || now - lastControlUiAt >= 100) {
    updateEffectiveControlReadouts(parameters, timeSeconds);
    lastControlUiAt = now;
  } else updateModulationFeedback(parameters, now);
  updateLivePerformance(now, renderMilliseconds, parameters);
  frameCounter += 1;
  elements.frameIndex.textContent = String(frameCounter % 10000).padStart(
    4,
    "0",
  );
  const failed =
    result?.status === "error" || result?.modelMetrics?.modelState === "ERROR";
  const processing = Boolean(model.isRunning || model.isOctaveRunning);
  elements.renderState.textContent = failed
    ? "MODEL ERROR"
    : processing
      ? model.id === "neural-resynthesis"
        ? model.processingLabel || "SHADER BASELINE"
        : "PROCESSING"
      : result?.status === "waiting"
        ? model.state
        : activelyMoving && animationEnabled
          ? "LIVE"
          : "FRAME READY";
  elements.renderState.classList.toggle("is-processing", processing);
  elements.modelBackend.textContent = `ARCHITECTURE: ${latestRender.backend}`;
  resynthesisController.update();
  growthController.update();
  corticalController?.update();
  domeController?.update();
  if (failed) setStatus(`${model.name} ERROR`);
  else if (
    ["LOADING", "CHECKING"].some(
      (state) =>
        elements.statusMessage.textContent ===
        displayMessage(`${model.name} ${state}`),
    )
  )
    setStatus(`${model.name} READY`);
  return latestRender;
}

function syncTrainerCheckpointsToGrowth(records) {
  const growth = registry.get("neural-growth");
  if (!growth?.registerCustomCheckpoint) return;
  for (const record of records) {
    try {
      growth.registerCustomCheckpoint(record);
    } catch {
      // Ignore corrupt records when syncing into Neural Growth.
    }
  }
  if (currentModel?.id === "neural-growth") {
    controlsController.render();
  }
}

function openCheckpointInLab(record) {
  const growth = registry.get("neural-growth");
  if (!growth?.registerCustomCheckpoint) return null;
  const patternId = growth.registerCustomCheckpoint(record);
  const base =
    currentModel?.id === "neural-growth"
      ? currentParameters
      : modelParameterState.get("neural-growth") || defaultParameters(growth);
  const next = sanitizedStoredParameters(growth, {
    ...base,
    pattern: patternId,
    seed: record.checkpoint?.startup?.seed ?? base.seed ?? 1,
  });
  if (currentModel?.id === "neural-growth") {
    currentParameters = deepClone(next);
  }
  modelParameterState.set("neural-growth", deepClone(next));
  growth.onParameterChange("pattern", patternId);
  navigate("lab");
  Promise.resolve(selectModel("neural-growth")).then((selected) => {
    if (!selected) return;
    setAnimation(true, { log: false });
    setStatus(
      `${record.name || record.checkpoint?.name || "Custom NCA"} opened in Lab`,
    );
  });
  return patternId;
}

const ncaTrainerController = createNcaTrainerController({
  elements,
  openInLab: openCheckpointInLab,
  onCheckpointsChanged: syncTrainerCheckpointsToGrowth,
  onCheckpointDeleted(id) {
    const growth = registry.get("neural-growth");
    growth?.removeCustomCheckpoint?.(id);
    if (currentModel?.id === "neural-growth") {
      currentParameters = sanitizedStoredParameters(
        currentModel,
        currentParameters,
      );
      modelParameterState.set("neural-growth", deepClone(currentParameters));
      controlsController.render();
    }
  },
  setStatus,
  formatArchiveTime,
  withExclusiveCompute,
});

const hqGallery = createHqGallery({
  elements,
  isRendering: () => hqRendering,
  setStatus,
});

const archiveController = createArchiveController({
  elements,
  onRestore: restoreRun,
  onOpenLab: () => navigate("lab"),
  onClear: () => invalidateCurrentRun(),
  setStatus,
  hqGallery,
});

const visualizerOverlay = new AudioVisualizerOverlay(
  elements.audioVisualizerCanvas,
);

const { savePng, saveGif } = createExportController({
  elements,
  capabilities,
  hqGallery,
  getState: () => ({
    model: currentModel,
    quality: qualityProfile,
    time: lastTimeSeconds,
    gifEncoding,
    hqRendering,
    pending: renderer.getPending(),
  }),
  onBusyChange(type, active) {
    if (type === "gif") gifEncoding = active;
    else hqRendering = active;
    playback.sync();
  },
  renderCurrentFrame,
  effectiveParametersAt,
  updateFractalTools,
  setStatus,
  getVisualizerOverlay: () => visualizerOverlay,
});

function readPanelVisibility() {
  const fallback = { input: true, terminal: false };
  try {
    const parsed = JSON.parse(
      window.localStorage.getItem(PANEL_STORAGE_KEY) ||
        window.localStorage.getItem(LEGACY_PANEL_STORAGE_KEY) ||
        "null",
    );
    if (!parsed || typeof parsed !== "object") return fallback;
    return {
      input: parsed.input !== false,
      terminal: parsed.terminal === true,
    };
  } catch {
    return fallback;
  }
}

function savePanelVisibility() {
  try {
    window.localStorage.setItem(
      PANEL_STORAGE_KEY,
      JSON.stringify(panelVisibility),
    );
  } catch {
    // Layout still works when storage is blocked.
  }
}

function readQualityMode() {
  try {
    return (
      window.localStorage.getItem(QUALITY_STORAGE_KEY) ||
      window.localStorage.getItem(LEGACY_QUALITY_STORAGE_KEY) ||
      "auto"
    );
  } catch {
    return "auto";
  }
}

function saveQualityMode(mode) {
  try {
    window.localStorage.setItem(QUALITY_STORAGE_KEY, mode);
  } catch {
    // The app still works when storage is blocked.
  }
}

function setStatus(message) {
  elements.statusMessage.textContent = displayMessage(message);
}

function defaultLfoState(model) {
  return Object.fromEntries(
    model.controls
      .filter((definition) => supportsModulation(model, definition))
      .map((definition) => [definition.key, defaultLfoConfig()]),
  );
}

function sanitizedLfoState(model, stored) {
  const source = model.migrateLfoRoutes?.(stored) ?? stored;
  const defaults = defaultLfoState(model);
  Object.keys(defaults).forEach((key) => {
    const candidate = source?.[key];
    if (!candidate || typeof candidate !== "object") return;
    defaults[key] = sanitizeLfoConfig(candidate);
  });
  return defaults;
}

function isFractalRoute(model = currentModel) {
  return FRACTAL_ROUTE_IDS.has(model?.id);
}

function supportsCanvasExploration(model = currentModel) {
  return FRACTAL_EXPLORE_ROUTE_IDS.has(model?.id);
}

function pointOnOutputCanvas(event) {
  const bounds = elements.canvas.getBoundingClientRect();
  return {
    x: clamp(Number(event.clientX) - bounds.left, 0, bounds.width),
    y: clamp(Number(event.clientY) - bounds.top, 0, bounds.height),
    width: Math.max(1, bounds.width),
    height: Math.max(1, bounds.height),
  };
}

function updateFromCanvas(parameters, message) {
  applyParameterSet(parameters, { message });
}

function fractalCoordinateAt(point, parameters = currentParameters) {
  const zoom = 10 ** clamp(Number(parameters.zoomExponent), -0.2, 5.5);
  const aspect = point.width / point.height;
  return {
    x:
      Number(parameters.centerX) +
      (((point.x / point.width) * 2 - 1) * aspect) / zoom,
    y: Number(parameters.centerY) + ((point.y / point.height) * 2 - 1) / zoom,
  };
}

function moveExplorerTo(point, message = "VIEW MOVED - SAVE WHEN READY") {
  const location = fractalCoordinateAt(point);
  updateFromCanvas(
    { ...currentParameters, centerX: location.x, centerY: location.y },
    message,
  );
}

function panExplorer(dx, dy, point) {
  const zoom = 10 ** clamp(Number(currentParameters.zoomExponent), -0.2, 5.5);
  const aspect = point.width / point.height;
  updateFromCanvas(
    {
      ...currentParameters,
      centerX: clamp(
        Number(currentParameters.centerX) -
          ((dx / point.width) * 2 * aspect) / zoom,
        -2.5,
        1.5,
      ),
      centerY: clamp(
        Number(currentParameters.centerY) - ((dy / point.height) * 2) / zoom,
        -1.7,
        1.7,
      ),
    },
    "VIEW MOVED - SAVE WHEN READY",
  );
}

function zoomExplorerAt(point, multiplier) {
  const before = fractalCoordinateAt(point);
  const next = {
    ...currentParameters,
    zoomExponent: clamp(
      Number(currentParameters.zoomExponent) + Math.log10(multiplier),
      -0.2,
      5.5,
    ),
  };
  const after = fractalCoordinateAt(point, next);
  next.centerX = clamp(Number(next.centerX) + before.x - after.x, -2.5, 1.5);
  next.centerY = clamp(Number(next.centerY) + before.y - after.y, -1.7, 1.7);
  updateFromCanvas(next, "VIEW ZOOMED - SAVE WHEN READY");
}

function steerFractalField(dx, dy) {
  const next = { ...currentParameters };
  next.rotation = (((Number(next.rotation) + dx * 0.28) % 360) + 360) % 360;
  next.scale = clamp(Number(next.scale) - dy * 0.004, 0.8, 4);
  next.gain = clamp(Number(next.gain) + dx * 0.0008, 0.2, 1.6);
  updateFromCanvas(next, "FIELD STEERED - SAVE WHEN READY");
}

function finishCanvasGesture() {
  touchPoints.clear();
  canvasGesture = null;
  elements.canvas.classList.remove("is-exploring");
}

function startCanvasGesture(event) {
  if (!supportsCanvasExploration()) return;
  if (event.pointerType !== "touch" && event.button !== 0) return;
  event.preventDefault();
  const point = pointOnOutputCanvas(event);
  if (event.pointerType === "touch") touchPoints.set(event.pointerId, point);
  canvasGesture = {
    pointerId: event.pointerId,
    point,
    moved: false,
    pendingX: 0,
    pendingY: 0,
    lastUpdate: 0,
    pinchDistance: 0,
  };
  elements.canvas.setPointerCapture?.(event.pointerId);
  elements.canvas.classList.add("is-exploring");
}

function moveCanvasGesture(event) {
  if (!canvasGesture || !supportsCanvasExploration()) return;
  if (event.pointerType === "touch")
    touchPoints.set(event.pointerId, pointOnOutputCanvas(event));
  const point = pointOnOutputCanvas(event);
  const points = Array.from(touchPoints.values());
  if (
    event.pointerType === "touch" &&
    points.length > 1 &&
    currentModel.id === "fractal-functions"
  ) {
    event.preventDefault();
    const first = points[0];
    const second = points[1];
    const distance = Math.hypot(second.x - first.x, second.y - first.y);
    if (canvasGesture.pinchDistance) {
      const multiplier = clamp(
        distance / canvasGesture.pinchDistance,
        0.78,
        1.28,
      );
      if (Math.abs(multiplier - 1) > 0.01) zoomExplorerAt(point, multiplier);
    }
    canvasGesture.moved = true;
    canvasGesture.pinchDistance = distance;
    return;
  }
  if (canvasGesture.pointerId !== event.pointerId) return;
  const dx = point.x - canvasGesture.point.x;
  const dy = point.y - canvasGesture.point.y;
  canvasGesture.point = point;
  canvasGesture.pendingX += dx;
  canvasGesture.pendingY += dy;
  if (Math.hypot(canvasGesture.pendingX, canvasGesture.pendingY) > 4) {
    canvasGesture.moved = true;
  }
  if (event.timeStamp - canvasGesture.lastUpdate < 28) return;
  if (!canvasGesture.moved) return;
  event.preventDefault();
  const pendingX = canvasGesture.pendingX;
  const pendingY = canvasGesture.pendingY;
  canvasGesture.pendingX = 0;
  canvasGesture.pendingY = 0;
  canvasGesture.lastUpdate = event.timeStamp;
  if (currentModel.id === "fractal-functions")
    panExplorer(pendingX, pendingY, point);
  else steerFractalField(pendingX, pendingY);
}

function endCanvasGesture(event) {
  if (!canvasGesture) return;
  if (event.pointerType === "touch") touchPoints.delete(event.pointerId);
  if (canvasGesture.pointerId === event.pointerId && !canvasGesture.moved) {
    if (currentModel.id === "fractal-functions")
      moveExplorerTo(pointOnOutputCanvas(event));
  }
  if (event.pointerType !== "touch" || touchPoints.size === 0)
    finishCanvasGesture();
}

function zoomCanvasWithWheel(event) {
  if (!supportsCanvasExploration() || currentModel.id !== "fractal-functions")
    return;
  event.preventDefault();
  const multiplier = event.deltaY < 0 ? 1.18 : 1 / 1.18;
  zoomExplorerAt(pointOnOutputCanvas(event), multiplier);
}

function activeLfoCount() {
  return Object.values(currentLfoState || {}).filter(
    (config) => config?.enabled,
  ).length;
}

function updateLfoCount() {
  elements.lfoCount.textContent = String(activeLfoCount());
}

let frozenAudioLevels = null;
function effectiveParametersAt(timeSeconds) {
  const output = {};
  const modulationFrame = {};
  // The analyser/UI keeps running while the simulation clock is paused. Render
  // and export use the last playing envelopes, never a fresh paused audio frame.
  if (playback.isActive() && !document.hidden && !gifEncoding && !hqRendering)
    frozenAudioLevels = rhythmController.getLevels();
  const audioLevels = frozenAudioLevels;
  currentModel.controls.forEach((definition) => {
    const baseValue = currentParameters[definition.key];
    if (definition.type !== "range") {
      output[definition.key] = baseValue;
      return;
    }
    const canModulate = supportsModulation(currentModel, definition);
    const lfoConfig = currentLfoState[definition.key];
    const lfoActive = Boolean(canModulate && lfoConfig?.enabled);
    const oscillatorValue = applyLfo(
      definition,
      baseValue,
      lfoActive ? lfoConfig : null,
      timeSeconds,
      false,
    );
    const audioRoute = canModulate
      ? getAudioRoute(currentModel.id, definition.key)
      : { source: "none", depth: 0 };
    const effectiveValue = applyAudioModulation(
      definition,
      oscillatorValue,
      audioRoute,
      audioLevels,
      baseValue,
    );
    output[definition.key] = effectiveValue;
    modulationFrame[definition.key] = {
      baseValue: Number(baseValue),
      oscillatorValue,
      audioValue:
        oscillatorValue +
        audioModulationDelta(definition, audioRoute, audioLevels),
      effectiveValue,
      audioSource: audioRoute.source,
      audioDepth: audioRoute.source !== "none" ? audioRoute.depth : 0,
      audioCeiling:
        audioRoute.owner === "preset" ? (audioRoute.ceiling ?? null) : null,
      lfoActive,
      lfoDepth: lfoActive ? Number(lfoConfig.depth) : 0,
      lfoPhase: lfoActive ? lfoPhaseAt(lfoConfig, timeSeconds) : 0,
      lfoPolarity: lfoConfig?.polarity || "bipolar",
      lfoSignal: lfoActive
        ? lfoSignalAt(lfoConfig, lfoPhaseAt(lfoConfig, timeSeconds))
        : 0,
    };
  });
  Object.defineProperty(output, "__modulationFrame", {
    value: modulationFrame,
  });
  return output;
}

function invalidateCurrentRun(message = "CURRENT FRAME NOT SAVED") {
  elements.runId.textContent = "UNSAVED";
  elements.captureStatus.textContent = message;
  elements.captureStatus.classList.remove("is-saved");
}

function syncRangeControl(definition, value, { render = true } = {}) {
  const control = controlElements.get(definition.key);
  const next = coerceRangeValue(definition, value);
  const defaults = currentModel?.parameterDefaultsForChange?.(
    definition.key,
    next,
    currentParameters,
  );
  currentParameters[definition.key] = next;
  currentModel?.onParameterChange?.(definition.key, next);
  if (defaults) {
    for (const [key, defaultValue] of Object.entries(defaults)) {
      if (currentParameters[key] === defaultValue) continue;
      currentParameters[key] = defaultValue;
      controlsController.syncControl(key);
    }
  }
  if (control) {
    control.slider.value = String(next);
    control.fine.value = String(next);
    updateRangeProgress(control.slider);
  }
  modelParameterState.set(currentModel.id, deepClone(currentParameters));
  markPresetCustom();
  invalidateCurrentRun("PARAMETERS CHANGED - SAVE WHEN READY");
  if (
    currentModel.id === "neural-growth" &&
    [
      "stateInertia",
      "phaseSwirl",
      "angleWave",
      "perceptionDrift",
      "harmonicWarp",
      "coherentNoise",
      "echoDecay",
    ].includes(definition.key)
  ) {
    controlsController.syncGuidance([
      "resonanceMode",
      "audioPreset",
      "palette",
    ]);
  }
  if (render) renderCurrentFrame({ forceAnalysis: true });
}

function revealTerminalForLearning() {
  if (!panelVisibility.terminal) {
    panelVisibility.terminal = true;
    savePanelVisibility();
    applyPanelVisibility({ render: false });
  }
}

function showParameterInfo(definition) {
  revealTerminalForLearning();
  const info = definition.info || {};
  terminal("PARAMETER", definition.label);
  terminal(
    "PURPOSE",
    info.description ||
      definition.help ||
      `Controls ${definition.label.toLowerCase()} for the active model route.`,
  );
  if (definition.type === "range" || definition.type === "number") {
    terminal(
      "RANGE",
      `${definition.min} to ${definition.max}; normal step ${definition.step}; fine step ${definition.fineStep || definition.step}`,
    );
  } else if (definition.type === "select") {
    terminal(
      "OPTIONS",
      definition.options.map((entry) => entry.label).join(" / "),
    );
  }
  if (info.extremes) terminal("EXTREMES", info.extremes);
  if (supportsModulation(currentModel, definition)) {
    terminal(
      "MODULATION",
      info.lfo ||
        "Enable the LFO to oscillate around the base value. Depth controls travel, rate controls cycles per second, and phase offsets timing.",
    );
  }
  setStatus("Parameter details opened");
}

function makeModulationPanel(definition, config, supportsLfo) {
  return buildModulationPanel({
    definition,
    config,
    supportsLfo,
    modelId: currentModel.id,
    getVisibleBase: () => controlElements.get(definition.key)?.fine?.value,
    coerceRangeValue,
    onCaptureBase(value) {
      currentParameters[definition.key] = value;
      modelParameterState.set(currentModel.id, deepClone(currentParameters));
    },
    onChange({ config: nextConfig, active, activated }) {
      currentModel.noteManualControlEdit?.();
      currentLfoState[definition.key] = nextConfig;
      modelLfoState.set(currentModel.id, deepClone(currentLfoState));
      markPresetCustom();
      invalidateCurrentRun("MODULATION CHANGED - SAVE WHEN READY");
      const control = controlElements.get(definition.key);
      control?.modulationToggle?.classList.toggle("is-active", active);
      control?.modulationToggle?.setAttribute("aria-pressed", String(active));
      updateLfoCount();
      if (activated) setAnimation(true, { log: false });
      requestAnimationFrame(() =>
        updateEffectiveControlReadouts(effectiveParametersAt(lastTimeSeconds)),
      );
      renderCurrentFrame({ forceAnalysis: true });
    },
  });
}

function applyParameterSet(
  parameters,
  {
    render = true,
    message = "PARAMETERS CHANGED - SAVE WHEN READY",
    presetName = "",
  } = {},
) {
  currentModel.noteManualControlEdit?.();
  currentParameters = sanitizedStoredParameters(currentModel, parameters);
  modelParameterState.set(currentModel.id, deepClone(currentParameters));

  controlsController.syncValues();
  invalidateCurrentRun(message);
  controlsController.setPreset(presetName);
  if (render) renderCurrentFrame({ forceAnalysis: true });
}

function markPresetCustom() {
  controlsController.setPreset("");
}

function initializeFractalToolOptions() {
  elements.classicFractalView.replaceChildren();
  const examplePlaceholder = document.createElement("option");
  examplePlaceholder.value = "";
  examplePlaceholder.textContent = "CHOOSE A VIEW";
  elements.classicFractalView.append(examplePlaceholder);
  CLASSIC_FRACTAL_VIEWS.forEach((view) => {
    const option = document.createElement("option");
    option.value = view.id;
    option.textContent = view.name;
    elements.classicFractalView.append(option);
  });
}

function applyClassicFractalView(viewId) {
  const view = CLASSIC_FRACTAL_VIEWS.find((entry) => entry.id === viewId);
  if (!view || currentModel.id !== "fractal-functions") return;
  applyParameterSet(
    { ...currentParameters, ...view.parameters },
    {
      message: view.name + " LOADED - SAVE WHEN READY",
    },
  );
  elements.classicFractalView.value = "";
  terminal("EXAMPLE", view.name + " loaded");
  setStatus(view.name + " LOADED");
}

function updateFractalTools() {
  const canExplore = supportsCanvasExploration();
  elements.fractalTools.hidden = !canExplore;
  elements.fractalExamplesTool.hidden = currentModel.id !== "fractal-functions";

  if (!canExplore) return;

  elements.exploreHint.textContent =
    currentModel.id === "fractal-functions"
      ? "CLICK OR DRAG TO MOVE · SCROLL OR PINCH TO ZOOM"
      : "DRAG TO STEER";
}

function renderParameterControls() {
  controlsController.render();
  updateLfoCount();
  updateEffectiveControlReadouts(effectiveParametersAt(lastTimeSeconds));
}

function updateEffectiveControlReadouts(effectiveParameters) {
  for (const definition of currentModel.controls) {
    if (definition.type !== "range") continue;
    const control = controlElements.get(definition.key);
    if (!control?.effectiveLabel) continue;
    if (control.sectionElement && !control.sectionElement.open) continue;
    const frame = effectiveParameters.__modulationFrame?.[definition.key];
    const active = Boolean(
      frame?.lfoActive || (frame && frame.audioSource !== "none"),
    );
    control.effectiveLabel.textContent = `Value ${formatControlValue(definition, Number(effectiveParameters[definition.key]))}`;
    control.effectiveLabel.classList.toggle("is-active", active);
    control.modulationToggle?.classList.toggle("is-active", active);
    control.modulationToggle?.setAttribute("aria-pressed", String(active));
  }
  updateModulationFeedback(effectiveParameters, performance.now());
}

function updateModulationFeedback(parameters, timestamp) {
  const frames = parameters.__modulationFrame;
  if (!frames) return;
  const kickActive =
    rhythmController.status === "active" &&
    timestamp - rhythmController.lastKickHitTimestamp < 100;
  for (const definition of currentModel.controls) {
    const frame = frames[definition.key];
    const control = controlElements.get(definition.key);
    if (!frame || !control?.feedbackBounds) continue;
    if (control.sectionElement && !control.sectionElement.open) continue;
    const minimum = Number(definition.min);
    const range = Number(definition.max) - minimum;
    updateModulationBounds(
      control.feedbackBounds,
      definition,
      frame.baseValue,
      frame.lfoDepth,
      frame.audioDepth,
      frame.lfoPolarity,
      frame.audioCeiling,
    );
    const left = `${Math.round(control.feedbackBounds.leftPercent * 1000) / 1000}%`;
    const width = `${Math.round(control.feedbackBounds.widthPercent * 1000) / 1000}%`;
    const base = `${Math.round(clamp(range > 0 ? (frame.baseValue - minimum) / range : 0) * 100000) / 1000}%`;
    const value = `${Math.round(clamp(range > 0 ? (frame.effectiveValue - minimum) / range : 0) * 100000) / 1000}%`;
    const active = frame.lfoActive || frame.audioSource !== "none";
    control.modulationWrapRange.style.left = `${control.feedbackBounds.wrapLeftPercent}%`;
    control.modulationWrapRange.style.width = `${control.feedbackBounds.wrapWidthPercent}%`;
    control.modulationWrapRange.style.opacity = active ? "1" : "0.25";
    if (control.feedbackLeft !== left) {
      control.modulationRange.style.left = left;
      control.feedbackLeft = left;
    }
    if (control.feedbackWidth !== width) {
      control.modulationRange.style.width = width;
      control.feedbackWidth = width;
    }
    if (control.feedbackBase !== base) {
      control.baseMarker.style.left = base;
      control.feedbackBase = base;
    }
    if (control.feedbackValue !== value) {
      control.effectiveMarker.style.left = value;
      control.feedbackValue = value;
    }
    if (control.feedbackActive !== active) {
      control.modulationRange.style.opacity = active ? "1" : "0.25";
      control.feedbackActive = active;
    }
    if (!control.modulationPanel.hidden)
      control.modulationDrawer.updateFrame(frame, kickActive);
  }
}

function refreshModelOptions(preferredId = currentModel?.id) {
  elements.modelSelect.replaceChildren();
  registry
    .getAll()
    .filter((model) => model.available)
    .forEach((model) => {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.name;
      elements.modelSelect.append(option);
    });
  const preferred = registry.get(preferredId);
  const selected = preferred?.available ? preferred : registry.getDefault();
  if (selected) elements.modelSelect.value = selected.id;
}

function selectModel(
  modelId,
  { log = true, preserveTime = false, releasedModel = null } = {},
) {
  if (resynthesisReleasePending) {
    elements.modelSelect.value = currentModel.id;
    setStatus(
      resynthesisReleaseError
        ? `Neural worker release unconfirmed: ${resynthesisReleaseError}. Reload before allocating another model.`
        : "WAITING FOR NEURAL WORKER RELEASE",
    );
    return false;
  }
  if (gifEncoding || hqRendering || playback.isSuspended()) {
    setStatus("WAIT FOR THE CURRENT COMPUTATION");
    return false;
  }
  const nextModel = registry.get(modelId);
  if (!nextModel || !nextModel.available) {
    navigate("experiments");
    setStatus("MODEL UNAVAILABLE; TRAIN OR IMPORT IN TEXTURE TRAINER");
    return false;
  }

  // Other routes keep their synchronous switch path. This mode owns an
  // asynchronous worker/device lifetime and must finish it before replacement.
  if (
    currentModel?.id === "neural-resynthesis" &&
    releasedModel !== currentModel
  ) {
    const outgoing = currentModel;
    resynthesisReleasePending = true;
    elements.modelSelect.disabled = true;
    elements.advancedControls.inert = true;
    elements.resynthesisTools.inert = true;
    resynthesisController.update();
    setStatus("WAITING FOR NEURAL WORKER RELEASE");
    return Promise.resolve()
      .then(() => outgoing.deactivate())
      .then(() => {
        resynthesisReleasePending = false;
        elements.modelSelect.disabled = false;
        elements.advancedControls.inert = false;
        elements.resynthesisTools.inert = false;
        return selectModel(modelId, {
          log,
          preserveTime,
          releasedModel: outgoing,
        });
      })
      .catch((error) => {
        // Keep the switch blocked when device release could not be confirmed.
        const message = error?.message || String(error);
        resynthesisReleaseError = message;
        elements.modelSelect.value = outgoing.id;
        elements.renderState.textContent = "RELEASE UNCONFIRMED";
        elements.renderState.classList.remove("is-processing");
        terminal("NEURAL RELEASE", message, "warning");
        setStatus(
          `Neural worker release unconfirmed: ${message}. Reload before allocating another model.`,
        );
        return false;
      });
  }

  if (currentModel) {
    if (currentModel !== releasedModel && currentModel.deactivate)
      currentModel.deactivate();
    else currentModel.cancel?.();
    modelParameterState.set(currentModel.id, deepClone(currentParameters));
    modelLfoState.set(currentModel.id, deepClone(currentLfoState));
  }
  renderer.invalidate();

  registry.neuronPreviews.cancelBackgroundPreviews();
  currentModel = nextModel;
  playback.sync();
  currentParameters = sanitizedStoredParameters(
    currentModel,
    modelParameterState.get(currentModel.id),
  );
  currentLfoState = sanitizedLfoState(
    currentModel,
    modelLfoState.get(currentModel.id),
  );
  modelParameterState.set(currentModel.id, deepClone(currentParameters));
  modelLfoState.set(currentModel.id, deepClone(currentLfoState));
  if (!preserveTime) {
    animationEpoch = performance.now();
    lastTimeSeconds = 0;
    frameCounter = 0;
  }
  latestRender = null;
  canvasMetrics.reset();
  invalidateCurrentRun();

  elements.modelSelect.value = currentModel.id;
  const advancedSummary = elements.advancedControls.querySelector("summary");
  if (advancedSummary) advancedSummary.textContent = "MODEL CONTROLS";
  const capture = captureCapabilities(currentModel);
  elements.inputActions.hidden =
    !capture.savedRun && currentModel.supportsRandomize === false;
  elements.randomizeAll.hidden = currentModel.supportsRandomize === false;
  elements.runExperiment.disabled = !capture.savedRun;
  elements.runExperiment.title = capture.savedRun
    ? "Save parameters and a preview"
    : currentModel.captureDisabledReason ||
      "Simulation state is not serialized; use PNG for a snapshot";
  elements.advancedControls.open = true;
  elements.captureNote.disabled = !capture.savedRun;
  elements.saveGif.disabled = !capture.gif;
  elements.saveImage.disabled = !capture.png;
  elements.toggleAnimation.disabled = false;
  elements.modelFamily.textContent = `MODEL FAMILY: ${currentModel.family}`;
  elements.modelBackend.textContent = `ARCHITECTURE: ${currentModel.backend}`;
  elements.modelDescription.textContent = currentModel.description;
  renderModelTechnicalInfo(elements, currentModel);
  elements.canvas.style.imageRendering = currentModel.pixelated
    ? "pixelated"
    : "auto";
  elements.activeRoute.textContent = "ROUTE " + currentModel.name.toUpperCase();
  renderParameterControls();
  updateFractalTools();
  resynthesisController.update();
  growthController.update();
  corticalController?.update();
  domeController?.update();
  updateAudioUi();
  resizeLiveCanvas({ render: false });

  setStatus(`${currentModel.name} LOADING`);

  renderCurrentFrame({ forceAnalysis: true, timeSeconds: lastTimeSeconds });
  updateAnimationButton();
  applyPanelVisibility({ render: false });
  updateResourceStatus();
  if (log) terminal("MODEL", `${currentModel.name} / ${currentModel.backend}`);
  return true;
}

function randomizedValue(definition) {
  if (definition.key === "seed") return randomSeed();
  if (definition.key === "grain") {
    const minimum = Number(definition.min);
    const maximum = Math.min(Number(definition.max), 0.03);
    const step = Number(definition.step) || 0.01;
    const steps = Math.max(0, Math.round((maximum - minimum) / step));
    return Number(
      (minimum + Math.floor(Math.random() * (steps + 1)) * step).toFixed(
        Math.max(0, precisionFromStep(step)),
      ),
    );
  }
  if (definition.key === "ghosting") {
    const minimum = Number(definition.min);
    const maximum = Math.min(Number(definition.max), 0.22);
    const step = Number(definition.step) || 0.01;
    const steps = Math.max(0, Math.round((maximum - minimum) / step));
    return Number(
      (minimum + Math.floor(Math.random() * (steps + 1)) * step).toFixed(
        Math.max(0, precisionFromStep(step)),
      ),
    );
  }
  if (definition.type === "select") {
    return definition.options[
      Math.floor(Math.random() * definition.options.length)
    ].value;
  }
  if (definition.type === "color") {
    const presets = definition.presets || [
      { value: "#00f0ff" },
      { value: "#ff00a0" },
      { value: "#ffb800" },
      { value: "#00ff66" },
      { value: "#9d4edd" },
      { value: "#ffffff" },
    ];
    const pick = presets[Math.floor(Math.random() * presets.length)];
    return typeof pick === "object" ? pick.value : pick;
  }
  const minimum = Number(definition.min);
  const maximum = Number(definition.max);
  const step = Number(definition.step) || 1;
  const steps = Math.max(1, Math.round((maximum - minimum) / step));
  const value = minimum + Math.floor(Math.random() * (steps + 1)) * step;
  return Number(value.toFixed(Math.max(0, precisionFromStep(step))));
}

async function randomizeParameters() {
  if (currentModel.supportsRandomize === false) return;
  const constrained = typeof currentModel.randomizeParameters === "function";
  const attempts =
    constrained && typeof currentModel.isInteresting === "function" ? 8 : 1;
  let accepted = false;
  let acceptedAttempt = 1;

  setStatus(
    constrained
      ? "SEARCHING INTERESTING PARAMETER SPACE"
      : "RANDOMIZING PARAMETERS",
  );
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    acceptedAttempt = attempt;
    const nextParameters = constrained
      ? currentModel.randomizeParameters(Math.random)
      : Object.fromEntries(
          currentModel.controls.map((definition) => [
            definition.key,
            randomizedValue(definition),
          ]),
        );

    applyParameterSet(nextParameters, {
      render: false,
      message: "PARAMETERS RANDOMIZED - SAVE WHEN READY",
    });
    const result = await renderCurrentFrame({
      forceAnalysis: true,
      exact: true,
    });
    const metrics = result?.commonMetrics || result?.metrics;
    if (!currentModel.isInteresting || currentModel.isInteresting(metrics)) {
      accepted = true;
      acceptedAttempt = attempt;
      break;
    }
  }

  modelParameterState.set(currentModel.id, deepClone(currentParameters));
  invalidateCurrentRun("PARAMETERS RANDOMIZED - SAVE WHEN READY");
  updateEffectiveControlReadouts(effectiveParametersAt(lastTimeSeconds));
  terminal(
    "INPUT",
    constrained
      ? `${accepted ? "interesting" : "best available"} constrained state selected after ${acceptedAttempt} attempt${acceptedAttempt === 1 ? "" : "s"}`
      : "all base parameters randomized",
  );
  setStatus(
    accepted || !constrained
      ? "PARAMETERS RANDOMIZED"
      : "RANDOMIZED STATE ACCEPTED",
  );
}

function updateLivePerformance(now, renderMilliseconds) {
  smoothedRenderMs =
    smoothedRenderMs * 0.88 +
    Math.max(0.1, Number(renderMilliseconds) || 0.1) * 0.12;
  fpsFrameCount += 1;
  const elapsed = now - fpsWindowStartedAt;
  if (elapsed >= 750) {
    reportedFps = Math.round((fpsFrameCount * 1000) / elapsed);
    fpsFrameCount = 0;
    fpsWindowStartedAt = now;
  }

  const performanceText = reportedFps
    ? reportedFps + " FPS · " + smoothedRenderMs.toFixed(1) + " ms"
    : "0 FPS · " + smoothedRenderMs.toFixed(1) + " ms";
  elements.liveFps.textContent = performanceText;
  elements.liveFps.title = "Approximate display rate and renderer time";

  if (
    document.fullscreenElement === elements.outputPanel &&
    !hqGallery.isActive() &&
    now - lastLiveResizeAt >= 1500
  ) {
    const previousScale = liveResolutionScale;
    if (smoothedRenderMs > 22 && liveResolutionScale > 0.56)
      liveResolutionScale = Math.max(0.55, liveResolutionScale * 0.82);
    else if (smoothedRenderMs < 9 && liveResolutionScale < 0.99)
      liveResolutionScale = Math.min(1, liveResolutionScale / 0.82);
    if (Math.abs(previousScale - liveResolutionScale) > 0.01)
      resizeLiveFullscreenCanvas();
    lastLiveResizeAt = now;
  }
}

function renderCurrentFrame(request) {
  return renderer.render(request);
}

function modelNeedsAnimation() {
  if (!playback.isActive() || !currentModel?.available) return false;
  if (
    rhythmController.status === "active" &&
    (hasActiveAudioRoute(currentModel.id) ||
      currentModel.id === "cortical-dream-dome")
  )
    return true;
  if (currentModel.usesInternalClock) return false;
  if (hasActiveLfo(currentLfoState)) return true;
  const effective = effectiveParametersAt(lastTimeSeconds);
  return Boolean(currentModel.isDynamic?.(effective));
}

function animationLoop(timestamp) {
  rhythmController.update(timestamp);
  if (currentView === "lab") {
    const kickActive =
      rhythmController.status === "active" &&
      timestamp - rhythmController.lastKickHitTimestamp < 100;
    for (const control of controlElements.values()) {
      if (
        control.modulationDrawer &&
        !control.modulationPanel.hidden &&
        control.sectionElement?.open !== false
      )
        control.modulationDrawer.updateKick(kickActive);
    }
  }
  drawAudioMeter();
  if (currentView === "lab") {
    visualizerOverlay.update(timestamp, rhythmController, elements.canvas);
  } else if (
    visualizerOverlay.enabled &&
    visualizerOverlay.canvas &&
    !visualizerOverlay.canvas.hidden
  ) {
    visualizerOverlay.canvas.hidden = true;
  }
  if (currentModel.id === "neural-growth") {
    growthController.onAudioFrame(
      rhythmController.getLevels(),
      timestamp,
      () => effectiveParametersAt(lastTimeSeconds),
      currentView === "lab" &&
        playback.isActive() &&
        !document.hidden &&
        !gifEncoding &&
        !hqRendering,
    );
  }
  if (currentView === "lab" && currentModel.id === "cortical-dream-dome") {
    domeController.onAudioFrame?.(
      rhythmController.getLevels(),
      timestamp,
      rhythmController,
    );
  }
  const siteActive = elements.site.classList.contains("is-visible");
  const canRender =
    siteActive &&
    playback.isActive() &&
    currentView === "lab" &&
    !gifEncoding &&
    !hqRendering &&
    modelNeedsAnimation();
  const fallback = currentModel?.backend.includes("FALLBACK");
  const acceleratedFractal = isFractalRoute() && !fallback;
  const fallbackPenalty = fallback ? 35 : 0;
  const adaptiveCost = acceleratedFractal ? smoothedRenderMs * 1.05 : 0;
  const viewportRate =
    currentModel.id === "neural-resynthesis"
      ? Number(currentParameters.viewportFps ?? 30)
      : null;
  const frameInterval = Math.max(
    qualityProfile.frameInterval + fallbackPenalty,
    adaptiveCost,
    viewportRate === null
      ? 0
      : viewportRate > 0
        ? 1000 / viewportRate
        : Infinity,
  );
  if (
    canRender &&
    !renderer.getPending() &&
    timestamp - lastRenderedAt >= frameInterval
  ) {
    lastRenderedAt = timestamp;
    lastTimeSeconds = (timestamp - animationEpoch) / 1000;
    renderCurrentFrame({
      timeSeconds: lastTimeSeconds,
      advanceSimulation: true,
    });
  }
  animationHandle = requestAnimationFrame(animationLoop);
}

function updateAnimationButton() {
  elements.toggleAnimation.textContent = `CLOCK: ${animationEnabled ? "ON" : "OFF"}`;
  elements.toggleAnimation.classList.toggle("is-active", animationEnabled);
  elements.toggleAnimation.setAttribute(
    "aria-pressed",
    String(animationEnabled),
  );
}

function setAnimation(enabled, { log = true } = {}) {
  const next = Boolean(enabled);
  if (next === animationEnabled) {
    playback.sync();
    return;
  }
  animationEnabled = next;
  playback.sync();
  resizeLiveCanvas({ render: false });
  if (animationEnabled) {
    animationEpoch = performance.now() - lastTimeSeconds * 1000;
  }
  renderCurrentFrame({ forceAnalysis: true, timeSeconds: lastTimeSeconds });
  updateAnimationButton();
  if (log)
    terminal(
      "CLOCK",
      animationEnabled
        ? "enabled; motion and LFOs may advance"
        : "paused; all time-based modulation is frozen",
    );
  setStatus(animationEnabled ? "Playing" : "Paused");
}

function updateResourceStatus() {
  const memory = capabilities.memoryGb
    ? `${capabilities.memoryGb} GB`
    : "MEMORY N/A";
  const autoText =
    qualityProfile.requestedMode === "auto"
      ? `AUTO>${qualityProfile.mode.toUpperCase()}`
      : qualityProfile.mode.toUpperCase();
  elements.resourceStatus.textContent = `${autoText} ${qualityProfile.size} / ${registry.rendererSummary()} / ${capabilities.threads} THREADS / ${memory}`;
}

function applyQuality(mode, { render = true, log = true } = {}) {
  const allowed = new Set(qualityOptions().map((option) => option.value));
  qualityMode = allowed.has(mode) ? mode : "auto";
  qualityProfile = resolveQuality(qualityMode, capabilities);
  saveQualityMode(qualityMode);
  elements.qualitySelect.value = qualityMode;
  if (
    document.fullscreenElement === elements.outputPanel &&
    !hqGallery.isActive()
  ) {
    liveResolutionScale = 1;
  }
  resizeLiveCanvas({ render: false });
  updateResourceStatus();
  invalidateCurrentRun("QUALITY CHANGED - SAVE WHEN READY");
  if (render) renderCurrentFrame({ forceAnalysis: true });
  if (log)
    terminal(
      "QUALITY",
      `${qualityMode.toUpperCase()} -> ${qualityProfile.size} x ${qualityProfile.size}`,
    );
}

function makeThumbnail() {
  const size = 220;
  const thumbnail = document.createElement("canvas");
  thumbnail.width = size;
  thumbnail.height = size;
  const thumbnailContext = thumbnail.getContext("2d", { alpha: false });
  thumbnailContext.fillStyle = "#000";
  thumbnailContext.fillRect(0, 0, size, size);
  thumbnailContext.imageSmoothingEnabled = true;
  thumbnailContext.imageSmoothingQuality = "high";
  const srcWidth = elements.canvas.width || size;
  const srcHeight = elements.canvas.height || size;
  const crop = Math.min(srcWidth, srcHeight);
  const sx = Math.max(0, (srcWidth - crop) * 0.5);
  const sy = Math.max(0, (srcHeight - crop) * 0.5);
  thumbnailContext.drawImage(
    elements.canvas,
    sx,
    sy,
    crop,
    crop,
    0,
    0,
    size,
    size,
  );
  return thumbnail.toDataURL("image/jpeg", 0.72);
}

function materializeVisibleParameters(parameters) {
  return sanitizedStoredParameters(currentModel, { ...parameters });
}

async function saveCurrentRun() {
  if (
    !currentModel?.available ||
    !captureCapabilities(currentModel).savedRun ||
    currentView !== "lab"
  ) {
    setStatus(
      currentModel?.statefulSimulation
        ? "USE PNG FOR A SIMULATION SNAPSHOT; SAVED RUNS DO NOT STORE GRID STATE"
        : "CHOOSE A MODEL ROUTE FIRST",
    );
    return null;
  }
  elements.renderState.textContent = "SAVING RUN";
  elements.renderState.classList.add("is-processing");
  const renderResult = await renderCurrentFrame({
    forceAnalysis: true,
    timeSeconds: lastTimeSeconds,
    exact: true,
  });
  if (!renderResult) return null;

  const record = ExperimentStore.add({
    modelId: currentModel.id,
    modelName: currentModel.name,
    modelFamily: currentModel.family,
    backend: renderResult.backend,
    parameters: deepClone(currentParameters),
    effectiveParameters: deepClone(
      materializeVisibleParameters(renderResult.effectiveParameters),
    ),
    modulation: deepClone(currentLfoState),
    audioModulation: deepClone(audioMatrixForModel(currentModel.id)),
    animationRunning: Boolean(animationEnabled),
    frameTimeSeconds: Number(lastTimeSeconds.toFixed(5)),
    qualityMode,
    qualityResolvedMode: qualityProfile.mode,
    qualityResolution: qualityProfile.size,
    metrics: deepClone(renderResult.metrics),
    modelMetrics: deepClone(renderResult.modelMetrics),
    thumbnail: makeThumbnail(),
    note: elements.captureNote.value.trim(),
  });

  elements.runId.textContent = record.id;
  const persistent = ExperimentStore.isPersistent();
  elements.captureStatus.textContent = `${record.id} ${persistent ? "SAVED LOCALLY" : "SESSION ONLY"}`;
  elements.captureStatus.classList.add("is-saved");
  elements.captureNote.value = record.note || "";
  elements.renderState.textContent = "RUN SAVED";
  elements.renderState.classList.remove("is-processing");
  terminal(
    "SAVED",
    `${record.id} / ${record.modelName} / ${record.qualityResolution}px`,
  );
  archiveController.render();
  setStatus(persistent ? "Frame saved" : "Frame saved for this session");
  return record;
}

function applyPanelVisibility({ render = true } = {}) {
  const definitions = [
    ["input", elements.inputPanel, elements.toggleInput],
    ["terminal", elements.terminalPanel, elements.toggleTerminal],
  ];

  definitions.forEach(([key, panel, button]) => {
    const visible = panelVisibility[key] !== false;
    panel?.classList.toggle("is-panel-hidden", !visible);
    button?.classList.toggle("is-active", visible);
    button?.setAttribute("aria-pressed", String(visible));
    if (button) button.title = `${visible ? "Hide" : "Show"} ${key} panel`;
  });

  elements.labGrid.classList.toggle("is-input-hidden", !panelVisibility.input);
  elements.labGrid.classList.toggle(
    "is-terminal-hidden",
    !panelVisibility.terminal,
  );
  savePanelVisibility();
  if (render)
    window.setTimeout(() => renderCurrentFrame({ forceAnalysis: true }), 30);
}

function togglePanel(key) {
  if (!(key in panelVisibility)) return;
  panelVisibility[key] = !panelVisibility[key];
  applyPanelVisibility();
  const label = key.toUpperCase();
  terminal(
    "LAYOUT",
    `${label} panel ${panelVisibility[key] ? "shown" : "hidden"}`,
  );
  setStatus(`${label} PANEL ${panelVisibility[key] ? "SHOWN" : "HIDDEN"}`);
}

const MAX_LIVE_FULLSCREEN_PIXELS = 1920 * 1080;

function fullscreenLiveDimensions() {
  const bounds = elements.outputStage.getBoundingClientRect();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const effectiveDpr =
    currentModel.id === "neural-growth" && playback.isActive()
      ? Math.min(1.5, dpr)
      : dpr;
  const physicalWidth = Math.round((bounds.width || 1280) * effectiveDpr);
  const physicalHeight = Math.round((bounds.height || 720) * effectiveDpr);
  const aspect = Math.max(
    0.2,
    (bounds.width || 1) / Math.max(1, bounds.height || 1),
  );
  const screenLongEdge = Math.max(physicalWidth, physicalHeight);
  const profileScale = {
    economy: 0.5,
    standard: 0.75,
    high: 1.0,
    ultra: 1.0,
    extreme: 1.0,
  };
  const scale = profileScale[qualityProfile.mode] ?? 1.0;
  const baseEdge = Math.round(screenLongEdge * scale);
  const resolutionScale =
    currentModel.id === "neural-growth" && !playback.isActive()
      ? 1
      : liveResolutionScale;
  const longEdge = Math.max(
    512,
    Math.min(
      capabilities.maxTextureSize || 2048,
      Math.round(baseEdge * resolutionScale),
    ),
  );
  if (aspect >= 1)
    return {
      width: longEdge,
      height: Math.max(1, Math.round(longEdge / aspect)),
    };
  return {
    width: Math.max(1, Math.round(longEdge * aspect)),
    height: longEdge,
  };
}

function resizeLiveFullscreenCanvas({ render = true } = {}) {
  if (
    document.fullscreenElement !== elements.outputPanel ||
    hqGallery.isActive()
  )
    return;
  resizeLiveCanvas({ render });
}

function resizeLiveCanvas({ render = true } = {}) {
  // Export and exclusive-compute suspensions must retain the captured viewport.
  if (
    hqGallery.isActive() ||
    hqRendering ||
    gifEncoding ||
    playback.isSuspended()
  )
    return;
  const isFullscreen = document.fullscreenElement === elements.outputPanel;
  let { width, height } = isFullscreen
    ? fullscreenLiveDimensions()
    : { width: qualityProfile.size, height: qualityProfile.size };
  if (currentModel.id === "neural-growth" && playback.isActive()) {
    if (isFullscreen) {
      // Fullscreen keeps rectangular fill under a 2.07M-pixel fill-rate cap.
      const area = width * height;
      if (area > MAX_LIVE_FULLSCREEN_PIXELS) {
        const scale = Math.sqrt(MAX_LIVE_FULLSCREEN_PIXELS / area);
        width = Math.max(1, Math.round(width * scale));
        height = Math.max(1, Math.round(height * scale));
      }
    } else {
      // Windowed display pixels stay square and independent of the NCA grid.
      const maxEdge = Math.min(768, qualityProfile.size);
      const scale = Math.min(1, maxEdge / Math.max(width, height));
      width = Math.max(1, Math.round(width * scale));
      height = Math.max(1, Math.round(height * scale));
    }
  }
  if (elements.canvas.width === width && elements.canvas.height === height)
    return;
  elements.outputResolution.textContent = width + " × " + height;
  elements.canvas.width = width;
  elements.canvas.height = height;
  if (render) renderCurrentFrame({ forceAnalysis: true });
}

async function toggleFullscreen() {
  try {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else {
      await elements.outputPanel.requestFullscreen();
    }
  } catch (error) {
    terminal(
      "FULLSCREEN",
      error instanceof Error ? error.message : String(error),
      "warning",
    );
    setStatus("FULLSCREEN NOT AVAILABLE");
  }
}

function updateFullscreenUi() {
  const active = document.fullscreenElement === elements.outputPanel;
  elements.toggleFullscreen.classList.toggle("is-active", active);
  elements.toggleFullscreen.textContent = active ? "EXIT" : "FULL";
  elements.toggleFullscreen.setAttribute("aria-pressed", String(active));
  if (active) {
    requestAnimationFrame(() => resizeLiveFullscreenCanvas());
    window.setTimeout(() => resizeLiveFullscreenCanvas(), 40);
  } else {
    if (hqGallery.isActive()) hqGallery.closeViewer({ exitFullscreen: false });
    liveResolutionScale = 1;
    resizeLiveCanvas();
  }
  setStatus(
    active
      ? hqGallery.isActive()
        ? "HQ VERSION FULLSCREEN"
        : "OUTPUT FULLSCREEN"
      : "FULLSCREEN CLOSED",
  );
}

function navigate(view, updateHash = true) {
  return navigation.navigate(view, updateHash);
}

async function restoreRun(record) {
  if (
    resynthesisReleasePending ||
    gifEncoding ||
    hqRendering ||
    playback.isSuspended()
  )
    return;
  if (["digiface-vae", "inception-dream"].includes(record?.modelId)) {
    const replacement = registry.get("neural-resynthesis");
    const safeParameters = defaultParameters(replacement);
    const safeLfoState = defaultLfoState(replacement);
    replacement.reset();
    // selectModel saves the outgoing route, including a same-model restore.
    if (currentModel === replacement) {
      currentParameters = deepClone(safeParameters);
      currentLfoState = deepClone(safeLfoState);
    }
    modelParameterState.set(replacement.id, safeParameters);
    modelLfoState.set(replacement.id, safeLfoState);
    restoreAudioMatrix(replacement.id, {});
    setAnimation(false, { log: false });
    if (!(await selectModel(replacement.id, { log: false }))) return;
    navigate("lab");
    const message =
      "This retired model now opens Neural Re-Synthesis with safe defaults. Your saved image and record are preserved.";
    resynthesisController.explain(message);
    terminal("RESTORE", message);
    setStatus("Retired model opened in Neural Re-Synthesis with safe defaults");
    return;
  }
  const model = registry.get(record?.modelId);
  if (!model?.available) {
    const label = record?.modelName || record?.modelId || "Saved model";
    terminal("RESTORE", `${label} is no longer available`, "warning");
    setStatus(`${label} is unavailable; use Texture Trainer`);
    navigate("experiments");
    return;
  }
  if (record.qualityMode)
    applyQuality(record.qualityMode, { render: false, log: false });
  if (!(await selectModel(record.modelId, { log: false, preserveTime: true })))
    return;
  currentParameters = sanitizedStoredParameters(
    currentModel,
    record.parameters || record.effectiveParameters,
  );
  currentLfoState = sanitizedLfoState(currentModel, record.modulation);
  modelParameterState.set(currentModel.id, deepClone(currentParameters));
  modelLfoState.set(currentModel.id, deepClone(currentLfoState));
  restoreAudioMatrix(
    currentModel.id,
    currentModel.migrateAudioRoutes?.(record.audioModulation) ??
      record.audioModulation,
    currentModel.controls
      .filter((definition) => supportsModulation(currentModel, definition))
      .map(({ key }) => key),
  );
  lastTimeSeconds = Number(record.frameTimeSeconds || 0);
  animationEpoch = performance.now() - lastTimeSeconds * 1000;
  const hasLfo = hasActiveLfo(currentLfoState);
  const hasAudio = hasActiveAudioRoute(currentModel.id);
  const hasInputAudio = hasAudio;
  const shouldAnimate = hasLfo || hasAudio || Boolean(record.animationRunning);
  setAnimation(shouldAnimate, { log: false });
  renderParameterControls();
  navigate("lab");
  renderCurrentFrame({ forceAnalysis: true, timeSeconds: lastTimeSeconds });
  elements.runId.textContent = record.id;
  elements.captureStatus.textContent = `${record.id} RESTORED`;
  elements.captureStatus.classList.add("is-saved");
  elements.captureNote.value = record.note || "";
  const modulationNotes = [];
  if (hasLfo) modulationNotes.push("LFOs active");
  if (hasInputAudio) modulationNotes.push("Audio reactive");
  const modSummary = modulationNotes.length
    ? ` (${modulationNotes.join(", ")})`
    : "";
  terminal("RESTORE", `${record.id} / ${record.modelName}${modSummary}`);
  if (hasInputAudio && rhythmController.status !== "active") {
    terminal(
      "AUDIO",
      "Restored run has audio-reactive parameters. Click [AUDIO: OFF] to connect audio input.",
    );
  }
  setStatus(`${record.id} RESTORED`);
}

function isTypingTarget(target) {
  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement ||
    target?.isContentEditable
  );
}

function attachEvents() {
  document.querySelectorAll("[data-open-model]").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      navigate("lab");
      selectModel(link.dataset.openModel);
    });
  });

  elements.brandHome.addEventListener("click", () => navigate("lab"));
  document.getElementById("reset-parameters").addEventListener("click", () => {
    if (
      resynthesisReleasePending ||
      gifEncoding ||
      hqRendering ||
      playback.isSuspended()
    )
      return;
    currentParameters = defaultParameters(currentModel);
    currentLfoState = defaultLfoState(currentModel);
    modelParameterState.set(currentModel.id, deepClone(currentParameters));
    modelLfoState.set(currentModel.id, deepClone(currentLfoState));
    restoreAudioMatrix(currentModel.id, {});
    // selectModel uses the original state application and render path.
    Promise.resolve(
      selectModel(currentModel.id, { log: false, preserveTime: true }),
    ).then((selected) => {
      if (selected) setStatus("Parameters reset");
    });
  });
  elements.navItems.forEach((button) =>
    button.addEventListener("click", (event) => {
      event.preventDefault();
      navigate(button.dataset.view);
    }),
  );
  elements.qualitySelect.addEventListener("change", () =>
    applyQuality(elements.qualitySelect.value),
  );
  elements.toggleInput.addEventListener("click", () => togglePanel("input"));
  elements.toggleTerminal.addEventListener("click", () =>
    togglePanel("terminal"),
  );
  elements.toggleFullscreen.addEventListener("click", toggleFullscreen);
  elements.toggleAudioInput.addEventListener("click", () =>
    toggleAudioInput(setAnimation, terminal, setStatus, renderCurrentFrame),
  );
  initVisualizerUi(visualizerOverlay, elements, terminal, setStatus);
  elements.classicFractalView.addEventListener("change", () =>
    applyClassicFractalView(elements.classicFractalView.value),
  );
  elements.canvas.addEventListener("pointerdown", startCanvasGesture);
  elements.canvas.addEventListener("pointermove", moveCanvasGesture);
  ["pointerup", "pointercancel"].forEach((type) =>
    elements.canvas.addEventListener(type, endCanvasGesture),
  );
  elements.canvas.addEventListener("contextmenu", (event) => {
    if (supportsCanvasExploration()) event.preventDefault();
  });
  elements.canvas.addEventListener("wheel", zoomCanvasWithWheel, {
    passive: false,
  });
  elements.hqViewerDownload.addEventListener("click", () =>
    hqGallery.downloadActive(),
  );
  elements.hqViewerClose.addEventListener("click", () =>
    hqGallery.closeViewer(),
  );
  document.addEventListener("visibilitychange", () => {
    playback.sync();
    if (!document.hidden && currentView === "lab")
      renderCurrentFrame({ forceAnalysis: true });
  });
  document.addEventListener("fullscreenchange", updateFullscreenUi);
  window.addEventListener("resize", () => {
    if (
      document.fullscreenElement === elements.outputPanel &&
      !hqGallery.isActive()
    ) {
      window.setTimeout(() => resizeLiveFullscreenCanvas(), 80);
    }
  });
  elements.modelSelect.addEventListener("change", () =>
    selectModel(elements.modelSelect.value),
  );
  elements.runExperiment.addEventListener("click", saveCurrentRun);
  elements.randomizeAll.addEventListener("click", randomizeParameters);
  elements.toggleAnimation.addEventListener("click", () =>
    setAnimation(!animationEnabled),
  );
  elements.saveImage.addEventListener("click", savePng);
  elements.saveGif.addEventListener("click", saveGif);

  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      saveCurrentRun();
      return;
    }
    if (isTypingTarget(event.target)) return;
    if (event.key.toLowerCase() === "f") {
      event.preventDefault();
      toggleFullscreen();
      return;
    }
    if (event.key === " ") {
      event.preventDefault();
      setAnimation(!animationEnabled);
      return;
    }
    if (event.key.toLowerCase() === "k") {
      if (currentModel.id === "neural-growth") {
        event.preventDefault();
        currentModel.triggerRipple?.(
          currentModel.simulationSize / 2,
          currentModel.simulationSize / 2,
        );
        growthController.schedulePausedRender();
      }
      return;
    }
  });

  window.addEventListener("hashchange", () => {
    navigate(window.location.hash.slice(1), false);
  });
}

function initializeQualityControls() {
  elements.qualitySelect.replaceChildren();
  qualityOptions().forEach((entry) => {
    const option = document.createElement("option");
    option.value = entry.value;
    option.textContent =
      {
        auto: "Auto",
        economy: "384px",
        standard: "512px",
        high: "768px",
        ultra: "1024px",
        extreme: "Full",
      }[entry.value] || entry.label;
    option.title = entry.label;
    elements.qualitySelect.append(option);
  });
  applyQuality(qualityMode, { render: false, log: false });
}

function initialize() {
  initializeWorkbenchShell(elements);
  initializeQualityControls();
  initializeFractalToolOptions();
  ncaTrainerController.initialize();
  refreshModelOptions(currentModel.id);
  currentParameters = defaultParameters(currentModel);
  currentLfoState = defaultLfoState(currentModel);
  modelParameterState.set(currentModel.id, deepClone(currentParameters));
  modelLfoState.set(currentModel.id, deepClone(currentLfoState));
  selectModel(currentModel.id, { log: false });
  const hashView = window.location.hash.slice(1);
  if (hashView) navigate(resolveView(hashView), false);
  archiveController.initialize();
  hqGallery.render();
  updateAnimationButton();
  if (window.matchMedia("(max-width: 800px)").matches)
    panelVisibility.input = false;
  applyPanelVisibility({ render: false });
  updateResourceStatus();
  rhythmController.subscribe(() => {
    updateAudioUi();
    controlElements.forEach((control) =>
      control.modulationDrawer?.syncSettings(),
    );
  });
  updateAudioUi();

  terminal("", "Ready");
  attachEvents();
  animationHandle = requestAnimationFrame(animationLoop);
}

initialize();

window.addEventListener("beforeunload", () => {
  currentModel?.cancel?.();
  registry.dispose();
  rhythmController.stop();
  cancelAnimationFrame(animationHandle);
  ncaTrainerController.dispose();
  archiveController.dispose();
  hqGallery.dispose();
  growthController.dispose();
  resynthesisController.dispose();
  previewGallery?.dispose();
});
