import {
  licenseGroup,
  resolveFullResImageUrl,
  searchCommons,
} from "../core/commons-search.js";
import { NcaTrainerStore } from "../core/nca-trainer-store.js";
import { clamp, downloadBlob, sanitizeModelName } from "../core/utils.js";
import { validateCheckpoint } from "../models/neural-growth/reference.js";
import { TextureNcaRuntime } from "../models/neural-growth/runtime.js";
import {
  computePixelVariance,
  DEFAULT_CONTINUE_STEPS,
  DEFAULT_TRAINING_GRID_SIZE,
  DEFAULT_TRAINING_STEPS,
  runNcaTrainingSession,
} from "../training/nca-trainer.js";
import { displayMessage } from "../ui/messages.js";
import { terminal } from "../ui/terminal.js";
import { updateRangeProgress } from "../ui/workbench-shell.js";

const VALID_GRID_SIZES = new Set([32, 48]);
const VALID_STEP_BUDGETS = new Set([150, 250, 400]);
const OFFLINE_CLI_COMMAND =
  "pip install torch torchvision pillow numpy\npython train_texture_nca.py --target texture.png --out custom.json";
const OFFLINE_AMD_HINT =
  "# AMD Linux: install ROCm PyTorch wheels; use --device rocm. RX 6700 XT: add --amd-gfx-override 10.3.0.";
const MAX_UPLOAD_BYTES = 12 * 1024 * 1024;
const CROP_VIEWPORT_SIZE = 256;
export const DEFAULT_STARTING_WEIGHTS = "membrane-field";
export const TRAINER_STARTING_WEIGHTS = Object.freeze({
  "membrane-field":
    "./models/neural-growth/organic-structures/membrane-field.json",
  "filament-network":
    "./models/neural-growth/organic-structures/filament-network.json",
  "xeno-reef": "./models/neural-growth/organic-structures/xeno-reef.json",
});

export async function loadTrainerInitialCheckpoint(
  choice = DEFAULT_STARTING_WEIGHTS,
  { signal, fetchImpl = globalThis.fetch } = {},
) {
  if (choice === "scratch") return null;
  if (!Object.hasOwn(TRAINER_STARTING_WEIGHTS, choice)) {
    throw new Error(
      "Unknown starting weights. Choose a shipped checkpoint or From scratch.",
    );
  }
  try {
    const response = await fetchImpl(TRAINER_STARTING_WEIGHTS[choice], {
      signal,
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const checkpoint = await response.json();
    validateCheckpoint(checkpoint);
    return checkpoint;
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error(
      `Could not load starting weights (${choice}): ${error.message || error}`,
    );
  }
}

export const TRAINER_ENGINE_SPECS = Object.freeze({
  "pyramid-patch-ot": Object.freeze({
    label: "Pyramid Patch OT",
    description:
      "Built-in zero-download μNCA-style multi-scale patch optimal transport with cached target sorts for fast 32×32 organic drafts.",
  }),
  mobilenet: Object.freeze({
    label: "Perceptual CNN (MobileNet)",
    description:
      "Slower per step in the browser. Opt-in external download from Google's public TF.js CDN, cached locally in this browser.",
  }),
  "fast-random-gram": Object.freeze({
    label: "Fast Random Gram",
    description:
      "Fastest built-in option: lightweight multi-scale random filter Gram statistics with lowest memory and WebGL overhead.",
  }),
});

/**
 * Computes a square crop rectangle strictly clamped within the source image
 * bounds at any zoom level so edges never expose out-of-bounds margins.
 */
export function computeCropRect({
  sourceWidth,
  sourceHeight,
  zoom = 1,
  centerX = 0.5,
  centerY = 0.5,
  viewportSize = CROP_VIEWPORT_SIZE,
}) {
  const width = Math.max(1, Number(sourceWidth) || 1);
  const height = Math.max(1, Number(sourceHeight) || 1);
  const safeZoom = clamp(
    Number.isFinite(Number(zoom)) ? Number(zoom) : 1,
    1,
    6,
  );
  const baseSide = Math.min(width, height);
  const side = Math.min(baseSide, Math.max(1, baseSide / safeZoom));
  const half = side * 0.5;
  const maxSx = Math.max(0, width - side);
  const maxSy = Math.max(0, height - side);
  const normX = clamp(
    Number.isFinite(Number(centerX)) ? Number(centerX) : 0.5,
    0,
    1,
  );
  const normY = clamp(
    Number.isFinite(Number(centerY)) ? Number(centerY) : 0.5,
    0,
    1,
  );
  const rawSx = normX * width - half;
  const rawSy = normY * height - half;
  const sx = clamp(rawSx, 0, maxSx);
  const sy = clamp(rawSy, 0, maxSy);
  const safeSide = Math.min(side, width - sx, height - sy);
  const cx = sx + safeSide * 0.5;
  const cy = sy + safeSide * 0.5;
  return {
    sx,
    sy,
    side: safeSide,
    cx,
    cy,
    centerX: cx / width,
    centerY: cy / height,
    displayScale: viewportSize / safeSide,
  };
}

function formatByteName(name) {
  return (
    String(name || "texture")
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48) || "texture"
  );
}

function formatFileSize(bytes) {
  const numeric = Number(bytes) || 0;
  if (!numeric) return "";
  if (numeric >= 1024 * 1024) {
    return ` · ${(numeric / (1024 * 1024)).toFixed(1)} MB`;
  }
  return ` · ${Math.max(1, Math.round(numeric / 1024))} KB`;
}

async function decodeImageFile(file) {
  if (!file || !String(file.type || "").startsWith("image/")) {
    throw new Error("Only PNG, JPG, or WebP image files are supported.");
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(`${file.name} exceeds the 12 MB upload limit.`);
  }
  if (typeof createImageBitmap === "function") {
    try {
      const bitmap = await createImageBitmap(file);
      const width = bitmap.width || 1;
      const height = bitmap.height || 1;
      return {
        image: bitmap,
        width,
        height,
        cleanup: () => bitmap.close?.(),
      };
    } catch {
      // Fall back to HTMLImageElement decoding below.
    }
  }
  const url = URL.createObjectURL(file);
  try {
    const image = await new Promise((resolve, reject) => {
      const element = new Image();
      element.onload = () => resolve(element);
      element.onerror = () =>
        reject(new Error(`Could not decode ${file.name}.`));
      element.src = url;
    });
    const width = image.naturalWidth || image.width || 1;
    const height = image.naturalHeight || image.height || 1;
    return {
      image,
      width,
      height,
      cleanup: () => {
        image.src = "";
        URL.revokeObjectURL(url);
      },
    };
  } catch (error) {
    URL.revokeObjectURL(url);
    throw error;
  }
}

function loadRemoteImage(url, { signal } = {}) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.referrerPolicy = "no-referrer";
    let settled = false;
    const cleanupListeners = () => {
      signal?.removeEventListener("abort", onAbort);
    };
    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanupListeners();
      image.src = "";
      reject(new DOMException("Aborted", "AbortError"));
    };
    if (signal?.aborted) {
      onAbort();
      return;
    }
    signal?.addEventListener("abort", onAbort, { once: true });
    image.onload = () => {
      if (settled) return;
      settled = true;
      cleanupListeners();
      const width = image.naturalWidth || image.width || 0;
      const height = image.naturalHeight || image.height || 0;
      if (!width || !height) {
        reject(new Error("Loaded remote image has empty dimensions."));
        return;
      }
      resolve({
        image,
        width,
        height,
        cleanup: () => {
          image.src = "";
        },
      });
    };
    image.onerror = () => {
      if (settled) return;
      settled = true;
      cleanupListeners();
      reject(new Error(`Could not load remote image with CORS from ${url}.`));
    };
    image.src = url;
  });
}

export function createNcaTrainerController({
  elements,
  store = NcaTrainerStore,
  openInLab,
  onCheckpointsChanged,
  onCheckpointDeleted,
  setStatus,
  formatArchiveTime,
  withExclusiveCompute,
  trainingEngineFactory = runNcaTrainingSession,
  loadInitialCheckpoint = loadTrainerInitialCheckpoint,
  runtimeFactory = (options) => new TextureNcaRuntime(options),
  clipboardWrite = null,
  maxIterations = DEFAULT_TRAINING_STEPS,
  previewInterval = 25,
}) {
  let sourceImage = null;
  let sourceWidth = 0;
  let sourceHeight = 0;
  let sourceMeta = null;
  let sourceCleanup = null;
  let cropZoom = 1;
  let cropCenterX = 0.5;
  let cropCenterY = 0.5;
  let dragState = null;

  let checkpoints = [];
  let activeCheckpointId = null;
  let activeTrainingSession = null;
  let trainingBusy = false;
  let disposed = false;
  let lastTrainingRun = null;
  let lossHistory = [];
  let commonsAbortController = null;
  let commonsSelectionAbortController = null;
  let copyFeedbackTimer = null;
  const copyResetLabel =
    elements.trainerCopyCli?.textContent?.trim() || "Copy command";
  const eventController = new AbortController();
  const patchWorkCanvas = document.createElement("canvas");
  const livePreviewWorkCanvas = document.createElement("canvas");

  function releaseSource() {
    sourceCleanup?.();
    sourceCleanup = null;
    sourceImage = null;
    sourceWidth = 0;
    sourceHeight = 0;
  }

  function currentGridSize() {
    const value = Number(elements.trainerGridSize?.value);
    return VALID_GRID_SIZES.has(value) ? value : DEFAULT_TRAINING_GRID_SIZE;
  }

  function currentStepBudget() {
    const value = Number(elements.trainerStepBudget?.value);
    return VALID_STEP_BUDGETS.has(value) ? value : maxIterations;
  }

  function clearContinuation() {
    const countTensors = lastTrainingRun?.trainingState?.trainer?.getTensorCount;
    lastTrainingRun?.trainingState?.dispose();
    lastTrainingRun = null;
    updateTelemetry({ tensors: countTensors?.() ?? globalThis.tf?.memory?.().numTensors ?? 0 });
    updateCheckpointActionButtons();
  }

  function currentEngineId() {
    const id = elements.trainerLossEngine?.value || "pyramid-patch-ot";
    return Object.hasOwn(TRAINER_ENGINE_SPECS, id) ? id : "pyramid-patch-ot";
  }

  function currentEngineSpec() {
    return TRAINER_ENGINE_SPECS[currentEngineId()];
  }

  function getActiveCheckpoint() {
    if (!checkpoints.length) return null;
    return (
      checkpoints.find((entry) => entry.id === activeCheckpointId) ||
      checkpoints[0]
    );
  }

  function setTrainerStatus(text) {
    if (elements.trainerStatus) {
      elements.trainerStatus.textContent = displayMessage(text);
    }
  }

  function updateTelemetry({
    status,
    backend,
    gridSize = currentGridSize(),
    engine = currentEngineSpec().label,
    step,
    loss,
    stepMs,
    elapsedSeconds,
    tensors,
  } = {}) {
    if (status !== undefined && elements.trainerStatStatus) {
      elements.trainerStatStatus.textContent = status;
    }
    if (backend !== undefined && elements.trainerStatBackend) {
      elements.trainerStatBackend.textContent = backend;
    }
    if (elements.trainerStatGrid) {
      elements.trainerStatGrid.textContent = `${gridSize} × ${gridSize}`;
    }
    if (elements.trainerStatEngine) {
      elements.trainerStatEngine.textContent = engine;
    }
    if (step !== undefined && elements.trainerStatStep) {
      elements.trainerStatStep.textContent = String(step);
    }
    if (loss !== undefined && elements.trainerStatLoss) {
      elements.trainerStatLoss.textContent = Number.isFinite(loss)
        ? loss.toFixed(5)
        : "—";
    }
    if (stepMs !== undefined && elements.trainerStatStepMs) {
      elements.trainerStatStepMs.textContent = Number.isFinite(stepMs)
        ? `${stepMs.toFixed(1)} ms`
        : "—";
    }
    if (elapsedSeconds !== undefined && elements.trainerStatElapsed) {
      elements.trainerStatElapsed.textContent = Number.isFinite(elapsedSeconds)
        ? `${elapsedSeconds.toFixed(1)} s`
        : "0.0 s";
    }
    if (tensors !== undefined && elements.trainerStatTensors) {
      elements.trainerStatTensors.textContent = String(tensors);
    }
  }

  function updateEngineNote() {
    const spec = currentEngineSpec();
    const strong = elements.trainerEngineNote?.querySelector("strong");
    const paragraph = elements.trainerEngineNote?.querySelector("p");
    if (strong) strong.textContent = spec.label;
    if (paragraph) paragraph.textContent = spec.description;
    updateTelemetry({
      backend: globalThis.tf?.getBackend?.()?.toUpperCase() || "Standby",
      tensors: globalThis.tf?.memory?.().numTensors ?? 0,
    });
  }

  function computeCropRegion() {
    if (!sourceImage || !sourceWidth || !sourceHeight) return null;
    const region = computeCropRect({
      sourceWidth,
      sourceHeight,
      zoom: cropZoom,
      centerX: cropCenterX,
      centerY: cropCenterY,
      viewportSize: CROP_VIEWPORT_SIZE,
    });
    cropCenterX = region.centerX;
    cropCenterY = region.centerY;
    return region;
  }

  function renderCropCanvas() {
    const canvas = elements.trainerCropCanvas;
    if (!canvas) return;
    const context = canvas.getContext("2d", { alpha: false });
    context.fillStyle = "#06070a";
    context.fillRect(0, 0, canvas.width, canvas.height);

    const hasSource = Boolean(sourceImage);
    canvas.classList.toggle("is-empty", !hasSource);
    if (elements.trainerCropZoom) {
      elements.trainerCropZoom.disabled = !hasSource || trainingBusy;
      elements.trainerCropZoom.value = String(cropZoom);
      updateRangeProgress(elements.trainerCropZoom);
    }
    if (elements.trainerCropZoomOutput) {
      elements.trainerCropZoomOutput.textContent = `${cropZoom.toFixed(2)}×`;
    }
    if (elements.trainerCropReset) {
      elements.trainerCropReset.disabled = !hasSource || trainingBusy;
    }

    if (!hasSource) {
      context.strokeStyle = "#1a1f29";
      context.lineWidth = 1;
      for (let step = 32; step < canvas.width; step += 32) {
        context.beginPath();
        context.moveTo(step, 0);
        context.lineTo(step, canvas.height);
        context.moveTo(0, step);
        context.lineTo(canvas.width, step);
        context.stroke();
      }
      context.fillStyle = "#7a808e";
      context.font = "11px monospace";
      context.textAlign = "center";
      context.fillText(
        "Upload or select an image",
        canvas.width / 2,
        canvas.height / 2,
      );
      return;
    }

    const region = computeCropRegion();
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.drawImage(
      sourceImage,
      region.sx,
      region.sy,
      region.side,
      region.side,
      0,
      0,
      canvas.width,
      canvas.height,
    );

    context.strokeStyle = "rgba(255, 255, 255, 0.2)";
    context.lineWidth = 1;
    for (let i = 1; i <= 2; i += 1) {
      const offset = Math.round((canvas.width * i) / 3) + 0.5;
      context.beginPath();
      context.moveTo(offset, 0);
      context.lineTo(offset, canvas.height);
      context.moveTo(0, offset);
      context.lineTo(canvas.width, offset);
      context.stroke();
    }

    context.strokeStyle = "#38bdf8";
    context.lineWidth = 1;
    context.strokeRect(0.5, 0.5, canvas.width - 1, canvas.height - 1);
  }

  function extractTargetPatch() {
    const preview = elements.trainerPatchPreview;
    const patchSize = Math.max(128, currentGridSize());
    if (!sourceImage) {
      if (preview) {
        const ctx = preview.getContext("2d", { alpha: false });
        ctx.fillStyle = "#050506";
        ctx.fillRect(0, 0, preview.width, preview.height);
        ctx.fillStyle = "#525666";
        ctx.font = "10px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Empty", preview.width / 2, preview.height / 2 + 3);
      }
      if (elements.trainerPatchMeta) {
        elements.trainerPatchMeta.textContent = "No target patch";
      }
      return null;
    }

    const region = computeCropRegion();
    patchWorkCanvas.width = patchSize;
    patchWorkCanvas.height = patchSize;
    const workContext = patchWorkCanvas.getContext("2d", {
      alpha: false,
      willReadFrequently: true,
    });
    workContext.imageSmoothingEnabled = true;
    workContext.imageSmoothingQuality = "high";
    workContext.drawImage(
      sourceImage,
      region.sx,
      region.sy,
      region.side,
      region.side,
      0,
      0,
      patchSize,
      patchSize,
    );

    const imageData = workContext.getImageData(0, 0, patchSize, patchSize);
    const pixels = new Float32Array(patchSize * patchSize * 3);
    for (let i = 0; i < patchSize * patchSize; i += 1) {
      pixels[i * 3] = imageData.data[i * 4] / 255;
      pixels[i * 3 + 1] = imageData.data[i * 4 + 1] / 255;
      pixels[i * 3 + 2] = imageData.data[i * 4 + 2] / 255;
    }

    if (preview) {
      const ctx = preview.getContext("2d", { alpha: false });
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, preview.width, preview.height);
      ctx.drawImage(patchWorkCanvas, 0, 0, preview.width, preview.height);
    }
    if (elements.trainerPatchMeta) {
      elements.trainerPatchMeta.textContent = `${patchSize} × ${patchSize} px patch ready`;
    }

    return {
      width: patchSize,
      height: patchSize,
      imageData,
      pixels,
      dataUrl: patchWorkCanvas.toDataURL("image/png"),
      name: sourceMeta?.title || "target",
    };
  }

  function renderCropAndPatch() {
    renderCropCanvas();
    extractTargetPatch();
  }

  function drawLivePreview(source = null) {
    const canvas = elements.trainerLivePreview;
    if (!canvas) return;
    const context = canvas.getContext("2d", { alpha: false });
    context.fillStyle = "#050506";
    context.fillRect(0, 0, canvas.width, canvas.height);
    if (source) {
      context.imageSmoothingEnabled = false;
      context.drawImage(source, 0, 0, canvas.width, canvas.height);
      return;
    }
    context.fillStyle = "#625c66";
    context.font = "10px monospace";
    context.textAlign = "center";
    context.fillText("Preview idle", canvas.width / 2, canvas.height / 2 + 3);
  }

  function drawLossChart(history = lossHistory) {
    const chart = elements.trainerLossChart;
    if (!chart) return;
    const context = chart.getContext("2d", { alpha: false });
    context.fillStyle = "#050506";
    context.fillRect(0, 0, chart.width, chart.height);
    context.strokeStyle = "#222630";
    context.lineWidth = 1;
    for (let line = 1; line < 4; line += 1) {
      const y = 12 + line * ((chart.height - 28) / 4);
      context.beginPath();
      context.moveTo(14, y);
      context.lineTo(chart.width - 10, y);
      context.stroke();
    }
    const values = history
      .map((entry) => Number(entry.loss))
      .filter(Number.isFinite);
    if (values.length < 2) {
      context.fillStyle = "#625c66";
      context.font = "11px monospace";
      context.textAlign = "center";
      context.fillText(
        values.length
          ? `LOSS ${values[0].toFixed(5)}`
          : "No training history yet",
        chart.width / 2,
        chart.height / 2 + 3,
      );
      return;
    }
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = Math.max(1e-6, max - min);
    const left = 16;
    const right = chart.width - 12;
    const top = 12;
    const bottom = chart.height - 20;
    context.strokeStyle = "#38bdf8";
    context.lineWidth = 2;
    context.beginPath();
    values.forEach((value, index) => {
      const x =
        left + (index / Math.max(1, values.length - 1)) * (right - left);
      const y = bottom - ((value - min) / span) * (bottom - top);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
    context.fillStyle = "#7a808e";
    context.font = "9px monospace";
    context.textAlign = "left";
    context.fillText(`START ${values[0].toFixed(4)}`, left, chart.height - 6);
    context.textAlign = "right";
    context.fillText(
      `BEST ${Math.min(...values).toFixed(4)}`,
      right,
      chart.height - 6,
    );
  }

  function applyLoadedSource(image, meta) {
    clearContinuation();
    releaseSource();
    sourceImage = image;
    sourceWidth = meta.width;
    sourceHeight = meta.height;
    sourceMeta = meta;
    sourceCleanup = meta.cleanup || null;
    cropZoom = 1;
    cropCenterX = 0.5;
    cropCenterY = 0.5;
    if (elements.trainerSourceMeta) {
      const fallbackTag = meta.fallback ? " · thumbnail fallback" : "";
      elements.trainerSourceMeta.textContent = `${meta.title} (${meta.width} × ${meta.height} px${fallbackTag})`;
    }
    renderCropAndPatch();
    updateTelemetry({
      status: "Patch ready",
      step: 0,
      loss: NaN,
      elapsedSeconds: 0,
    });
    setTrainerStatus(
      `Loaded ${meta.title} (${meta.width} × ${meta.height} px). Drag the cropper or adjust zoom to choose your square patch.`,
    );
    setStatus("Target image loaded");
  }

  async function handleLocalUpload(file) {
    if (!file) return;
    commonsSelectionAbortController?.abort();
    commonsSelectionAbortController = null;
    try {
      const decoded = await decodeImageFile(file);
      applyLoadedSource(decoded.image, {
        title: file.name,
        width: decoded.width,
        height: decoded.height,
        license: "User provided",
        cleanup: decoded.cleanup,
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setTrainerStatus(`Upload failed: ${message}`);
      terminal("Trainer upload", message, "warning");
      setStatus("Image upload failed");
    } finally {
      if (elements.trainerImageUpload) {
        elements.trainerImageUpload.value = "";
      }
    }
  }

  function updateCheckpointActionButtons() {
    const active = getActiveCheckpoint();
    if (elements.trainerContinue) {
      elements.trainerContinue.disabled =
        trainingBusy ||
        !lastTrainingRun ||
        active?.id !== lastTrainingRun.resumeState.id;
    }
    if (elements.trainerExportJson) {
      elements.trainerExportJson.disabled = !active || trainingBusy;
    }
    if (elements.trainerOpenLab) {
      elements.trainerOpenLab.disabled = !active || trainingBusy;
    }
  }

  function exportCheckpointRecord(record) {
    if (!record) return;
    const json = store.exportCheckpointJson(record);
    const filename = `${formatByteName(record.name)}.nca-checkpoint.json`;
    downloadBlob(new Blob([json], { type: "application/json" }), filename);
    terminal("Checkpoint export", `${filename} written`);
    setStatus("Checkpoint JSON exported");
  }

  function renderCheckpointList() {
    const container = elements.trainerCheckpointList;
    if (!container) return;
    container.replaceChildren();
    if (elements.trainerCheckpointsCount) {
      elements.trainerCheckpointsCount.textContent = `${checkpoints.length} saved`;
    }
    updateCheckpointActionButtons();

    if (!checkpoints.length) {
      const empty = document.createElement("div");
      empty.className = "trainer-checkpoint-empty";
      empty.textContent =
        "No custom NCA checkpoints saved yet. Train a texture or import a checkpoint JSON.";
      container.append(empty);
      return;
    }

    const active = getActiveCheckpoint();
    for (const record of checkpoints) {
      const card = document.createElement("article");
      card.className = "trainer-checkpoint-card";
      if (active && active.id === record.id) {
        card.classList.add("is-selected");
      }
      card.dataset.checkpointId = record.id;

      const referenceThumbnail = record.thumbnailDataUrl || record.thumbnail;
      const thumbnail = record.previewThumbnailDataUrl || referenceThumbnail;
      const thumbnails = document.createElement("div");
      thumbnails.className = "trainer-checkpoint-thumbnails";
      if (thumbnail) {
        const img = document.createElement("img");
        img.className = "trainer-checkpoint-thumb";
        img.src = thumbnail;
        img.alt = `${record.name} ${record.previewThumbnailDataUrl ? "Lab preview" : "target patch (legacy)"}`;
        thumbnails.append(img);
        if (record.previewThumbnailDataUrl && referenceThumbnail) {
          const reference = document.createElement("img");
          reference.className = "trainer-checkpoint-reference";
          reference.src = referenceThumbnail;
          reference.alt = `${record.name} target patch`;
          reference.title = "Target reference patch";
          thumbnails.append(reference);
        }
      } else {
        const badge = document.createElement("div");
        badge.className =
          "trainer-checkpoint-thumb trainer-checkpoint-thumb--empty";
        badge.textContent = "NCA";
        thumbnails.append(badge);
      }
      card.append(thumbnails);

      const body = document.createElement("div");
      body.className = "trainer-checkpoint-body";

      const title = document.createElement("h4");
      title.textContent = record.name;

      const meta = document.createElement("p");
      meta.className = "trainer-checkpoint-meta";
      const engineLabel =
        TRAINER_ENGINE_SPECS[record.engine]?.label ||
        record.engine ||
        "Imported";
      const dateText = formatArchiveTime
        ? formatArchiveTime(record.createdAt)
        : String(record.createdAt || "").slice(0, 10);
      meta.textContent = `${record.gridSize || 64}×${record.gridSize || 64} · ${engineLabel} · ${dateText}`;

      const actions = document.createElement("div");
      actions.className = "trainer-checkpoint-card__actions";

      const exportBtn = document.createElement("button");
      exportBtn.type = "button";
      exportBtn.className = "mini-button";
      exportBtn.textContent = "Export";
      exportBtn.addEventListener("click", () => {
        activeCheckpointId = record.id;
        renderCheckpointList();
        exportCheckpointRecord(record);
      });

      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "mini-button mini-button--highlight";
      openBtn.textContent = "Open in Lab";
      openBtn.addEventListener("click", () => {
        activeCheckpointId = record.id;
        renderCheckpointList();
        openInLab?.(record);
      });

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "mini-button text-button--danger";
      deleteBtn.textContent = "Delete";
      deleteBtn.addEventListener("click", () =>
        deleteCheckpointRecord(record.id),
      );

      actions.append(exportBtn, openBtn, deleteBtn);
      body.append(title, meta, actions);
      card.append(body);
      container.append(card);
    }
  }

  async function refreshCheckpoints() {
    checkpoints = await store.listCheckpoints();
    if (!checkpoints.some((entry) => entry.id === activeCheckpointId)) {
      activeCheckpointId = checkpoints[0]?.id || null;
    }
    renderCheckpointList();
    onCheckpointsChanged?.(checkpoints);
    return checkpoints;
  }

  async function deleteCheckpointRecord(id) {
    if (trainingBusy) return;
    await store.deleteCheckpoint(id);
    if (lastTrainingRun?.resumeState.id === id) clearContinuation();
    if (activeCheckpointId === id) {
      activeCheckpointId = null;
    }
    onCheckpointDeleted?.(id);
    await refreshCheckpoints();
    setTrainerStatus("Checkpoint deleted from local storage.");
    terminal("Checkpoint", `${id} deleted`, "warning");
    setStatus("Checkpoint deleted");
  }

  async function importCheckpointFile(file) {
    if (!file || trainingBusy) return;
    try {
      const text = await file.text();
      const saved = await importCheckpointText(text);
      updateTelemetry({
        status: "Checkpoint imported",
        gridSize: saved.gridSize,
      });
      setTrainerStatus(
        `${saved.name} imported and saved locally. Click Open in Lab to run it in Neural Growth.`,
      );
      terminal(
        "Checkpoint import",
        `${saved.name} (${saved.id}) validated and stored`,
      );
      setStatus("Checkpoint imported");
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setTrainerStatus(`Import failed: ${message}`);
      terminal("Checkpoint import", message, "warning");
      setStatus("Checkpoint import failed");
    } finally {
      if (elements.trainerImportJson) {
        elements.trainerImportJson.value = "";
      }
    }
  }

  function setTrainingUiBusy(busy) {
    trainingBusy = Boolean(busy);
    if (elements.trainerStart) elements.trainerStart.disabled = trainingBusy;
    if (elements.trainerPause) {
      elements.trainerPause.disabled = !trainingBusy;
      if (!trainingBusy) elements.trainerPause.textContent = "Pause";
    }
    if (elements.trainerStop) elements.trainerStop.disabled = !trainingBusy;
    if (elements.trainerGridSize)
      elements.trainerGridSize.disabled = trainingBusy;
    if (elements.trainerStepBudget)
      elements.trainerStepBudget.disabled = trainingBusy;
    if (elements.trainerStartingWeights)
      elements.trainerStartingWeights.disabled = trainingBusy;
    if (elements.trainerImportJson)
      elements.trainerImportJson.disabled = trainingBusy;
    if (elements.trainerLossEngine)
      elements.trainerLossEngine.disabled = trainingBusy;
    if (elements.trainerImageUpload)
      elements.trainerImageUpload.disabled = trainingBusy;
    if (elements.trainerModelName)
      elements.trainerModelName.disabled = trainingBusy;
    renderCropCanvas();
    updateCheckpointActionButtons();
  }

  async function renderLivePreviewForCheckpoint(
    checkpoint,
    { final = false } = {},
  ) {
    livePreviewWorkCanvas.width = 128;
    livePreviewWorkCanvas.height = 128;
    let runtime = null;
    try {
      const model = validateCheckpoint(checkpoint);
      runtime = runtimeFactory({
        model,
        size: 128,
        seed: model.startup?.seed ?? 17,
      });
      const totalSteps = final
        ? Math.min(128, model.startup?.previewSteps || 96)
        : 64;
      const bursts = 4;
      const chunk = Math.max(1, Math.floor(totalSteps / bursts));
      for (let b = 0; b < bursts; b += 1) {
        runtime.step(chunk);
        runtime.draw(livePreviewWorkCanvas);
        drawLivePreview(livePreviewWorkCanvas);
        if (b + 1 < bursts) {
          await new Promise((resolve) => {
            if (typeof globalThis.requestAnimationFrame === "function") {
              globalThis.requestAnimationFrame(() => resolve());
            } else {
              globalThis.setTimeout(resolve, 0);
            }
          });
        }
      }
      const ctx = livePreviewWorkCanvas.getContext("2d", {
        willReadFrequently: true,
      });
      const variance = ctx
        ? computePixelVariance(
            ctx.getImageData(
              0,
              0,
              livePreviewWorkCanvas.width,
              livePreviewWorkCanvas.height,
            ),
          )
        : null;
      return {
        canvas: livePreviewWorkCanvas,
        variance,
        dataUrl: livePreviewWorkCanvas.toDataURL("image/png"),
      };
    } catch (error) {
      terminal(
        "Trainer preview",
        `Preview unavailable: ${error instanceof Error ? error.message : String(error)}`,
        "warning",
      );
      return { canvas: null, variance: null };
    } finally {
      runtime?.dispose?.();
    }
  }

  async function startTraining() {
    return runTraining();
  }

  async function continueTraining() {
    if (
      !lastTrainingRun ||
      getActiveCheckpoint()?.id !== lastTrainingRun.resumeState.id
    ) {
      return false;
    }
    return runTraining(lastTrainingRun);
  }

  async function runTraining(continuation = null) {
    if (trainingBusy || disposed) return false;
    const patch = continuation?.patch || extractTargetPatch();
    if (!patch) {
      setTrainerStatus(
        "Load a target image and crop a texture patch before starting training.",
      );
      updateTelemetry({ status: "Waiting for patch" });
      setStatus("Load a target image first");
      return false;
    }

    const name = sanitizeModelName(
      continuation?.resumeState.name ||
        elements.trainerModelName?.value ||
        "Custom Texture",
    );
    if (elements.trainerModelName) elements.trainerModelName.value = name;
    const gridSize = continuation?.resumeState.size || currentGridSize();
    const engineId = continuation?.resumeState.engine || currentEngineId();
    const engineLabel = TRAINER_ENGINE_SPECS[engineId].label;
    const startStep = continuation?.resumeState.iteration || 0;

    if (typeof trainingEngineFactory !== "function") {
      setTrainerStatus("Training engine is unavailable.");
      return false;
    }

    if (!continuation) {
      clearContinuation();
      lossHistory = [];
    }
    drawLossChart(lossHistory);
    drawLivePreview();
    setTrainingUiBusy(true);
    if (elements.trainerProgress) elements.trainerProgress.value = 1;
    updateTelemetry({
      status: "Preparing",
      backend: "Probing…",
      gridSize,
      engine: engineLabel,
      step: startStep,
      loss: continuation?.resumeState.loss ?? NaN,
      stepMs: NaN,
      elapsedSeconds: 0,
    });
    setTrainerStatus(
      engineId === "mobilenet"
        ? "Preparing MobileNetV1 early feature extractor (downloads once, then cached offline)…"
        : `Initializing ${engineLabel} on ${gridSize}×${gridSize} grid…`,
    );
    setStatus("Initializing NCA training");

    const setupAbort = new AbortController();
    activeTrainingSession = { stop: () => setupAbort.abort() };
    try {
      const run = async () => {
        const initialCheckpoint = continuation
          ? null
          : await loadInitialCheckpoint(
              elements.trainerStartingWeights?.value ||
                DEFAULT_STARTING_WEIGHTS,
              { signal: setupAbort.signal },
            );
        if (disposed || setupAbort.signal.aborted)
          throw new DOMException("Aborted", "AbortError");
        return trainingEngineFactory({
          patch,
          gridSize,
          engine: engineId,
          name,
          maxIterations: currentStepBudget(),
          resumeState: continuation?.resumeState || null,
          initialCheckpoint,
          trainingState: continuation?.trainingState || null,
          retainTrainer: true,
          extraSteps: continuation ? DEFAULT_CONTINUE_STEPS : null,
          previewInterval,
          renderPreview: renderLivePreviewForCheckpoint,
          onStatus(message) {
            if (!message) return;
            setTrainerStatus(message);
            terminal("Trainer", message);
          },
          onProgress({
            stage,
            backend,
            step,
            loss,
            stepMs,
            elapsedSeconds,
            progress,
            tensors,
            statusText,
            leakWarning,
            previewCanvas,
          }) {
            if (Number.isFinite(loss)) {
              lossHistory.push({ step, loss });
              drawLossChart(lossHistory);
            }
            if (previewCanvas) drawLivePreview(previewCanvas);
            if (elements.trainerProgress && Number.isFinite(progress)) {
              elements.trainerProgress.value = clamp(progress, 1, 100);
            }
            const statusLabel =
              stage === "download"
                ? "Downloading"
                : stage === "prepare"
                  ? "Preparing"
                  : stage === "paused"
                    ? "Paused"
                    : "Training";
            updateTelemetry({
              status: statusLabel,
              backend:
                backend?.toUpperCase?.() ||
                globalThis.tf?.getBackend?.()?.toUpperCase() ||
                "TFJS",
              gridSize,
              engine: engineLabel,
              step,
              loss,
              stepMs,
              elapsedSeconds,
              tensors: tensors ?? globalThis.tf?.memory?.().numTensors ?? 0,
            });
            if (statusText) setTrainerStatus(statusText);
            if (leakWarning) terminal("Trainer memory", leakWarning, "warning");
          },
          setSession(session) {
            activeTrainingSession = session;
            if (disposed || setupAbort.signal.aborted) session.stop();
          },
        });
      };
      const result = withExclusiveCompute
        ? await withExclusiveCompute(run)
        : await run();

      if (disposed) {
        result?.trainingState?.dispose();
        return false;
      }

      if (result?.checkpoint) {
        lastTrainingRun = result.resumeState
          ? {
              patch,
              resumeState: result.resumeState,
              trainingState: result.trainingState,
            }
          : null;
        const saved = await store.saveCheckpoint({
          id: result.checkpoint.id,
          name: result.checkpoint.name,
          checkpoint: result.checkpoint,
          previewThumbnailDataUrl: result.previewDataUrl,
          thumbnailDataUrl: patch.dataUrl,
          engine: engineId,
          gridSize,
          step: result.step,
          loss: result.validation?.loss ?? result.loss,
        });
        activeCheckpointId = saved.id;
        await refreshCheckpoints();
        if (elements.trainerProgress) {
          elements.trainerProgress.value = result.stopped ? 0 : 100;
        }
        const statusText = result.collapsed
          ? "Low variance"
          : result.stopped
            ? "Stopped & saved"
            : "Ready";
        updateTelemetry({
          status: statusText,
          backend:
            result.backend?.toUpperCase?.() ||
            globalThis.tf?.getBackend?.()?.toUpperCase() ||
            "TFJS",
          gridSize,
          engine: engineLabel,
          step: result.step ?? 0,
          loss: result.loss ?? NaN,
          stepMs: result.stepMs ?? NaN,
          elapsedSeconds: result.elapsedSeconds ?? 0,
          tensors: globalThis.tf?.memory?.().numTensors ?? 0,
        });
        const selection = result.validation
          ? ` Using validated best ${result.validation.kind === "ema" ? "EMA" : "live"} checkpoint from step ${result.validation.iteration}.`
          : "";
        if (result.collapsed) {
          setTrainerStatus(
            `${saved.name} saved (${result.step} steps), but the 128×128 preview has low spatial variance (possible collapse). Try Pyramid Patch OT or train more steps.${selection}`,
          );
          terminal(
            "Trainer variance",
            `${saved.name} preview showed low spatial variance`,
            "warning",
          );
          setStatus("Checkpoint saved (low variance)");
        } else if (result.stopped) {
          setTrainerStatus(
            `${saved.name} stopped at step ${result.step} and saved locally. Click Open in Lab to inspect it in Neural Growth.${selection}`,
          );
          terminal("Trainer", `${saved.name} saved at step ${result.step}`);
          setStatus("Training stopped & checkpoint saved");
        } else {
          setTrainerStatus(
            `${saved.name} trained (${result.step} steps) and saved locally. Click Open in Lab to run it in Neural Growth.${selection}`,
          );
          terminal("Trainer", `${saved.name} completed (${result.step} steps)`);
          setStatus("Texture NCA checkpoint ready");
        }
      } else {
        clearContinuation();
        if (elements.trainerProgress) elements.trainerProgress.value = 0;
        updateTelemetry({
          status: "Stopped",
          gridSize,
          engine: engineLabel,
          step: 0,
          loss: NaN,
          stepMs: NaN,
          tensors: globalThis.tf?.memory?.().numTensors ?? 0,
        });
        setTrainerStatus("Training stopped before first checkpoint.");
        setStatus("Training stopped");
      }
      return true;
    } catch (error) {
      clearContinuation();
      if (elements.trainerProgress) elements.trainerProgress.value = 0;
      if (setupAbort.signal.aborted || disposed) {
        setTrainerStatus("Training cancelled before initialization completed.");
        updateTelemetry({ status: "Stopped" });
        setStatus("Training stopped");
        return false;
      }
      const message = error instanceof Error ? error.message : String(error);
      updateTelemetry({
        status: "Error",
        backend:
          globalThis.tf?.getBackend?.()?.toUpperCase?.() || "Unavailable",
        tensors: globalThis.tf?.memory?.().numTensors ?? 0,
      });
      setTrainerStatus(`Training error: ${message}`);
      terminal("Trainer", message, "warning");
      setStatus("Training error");
      return false;
    } finally {
      if (disposed) continuation?.trainingState?.dispose();
      updateTelemetry({ tensors: lastTrainingRun?.trainingState?.trainer?.getTensorCount?.() ?? globalThis.tf?.memory?.().numTensors ?? 0 });
      activeTrainingSession = null;
      setTrainingUiBusy(false);
    }
  }

  function pauseOrResumeTraining() {
    if (!activeTrainingSession) return;
    if (activeTrainingSession.isPaused?.()) {
      activeTrainingSession.resume?.();
      if (elements.trainerPause) elements.trainerPause.textContent = "Pause";
      updateTelemetry({ status: "Training" });
      setTrainerStatus("Resumed NCA training.");
      setStatus("Training resumed");
      return;
    }
    if (activeTrainingSession.pause?.()) {
      if (elements.trainerPause) elements.trainerPause.textContent = "Resume";
      updateTelemetry({ status: "Paused" });
      setTrainerStatus(
        "Training paused. Click Resume to continue or Stop Training to save the latest checkpoint.",
      );
      setStatus("Training paused");
    }
  }

  function stopTraining() {
    if (activeTrainingSession?.stop) {
      if (elements.trainerPause) {
        elements.trainerPause.disabled = true;
        elements.trainerPause.textContent = "Pause";
      }
      if (elements.trainerStop) elements.trainerStop.disabled = true;
      activeTrainingSession.stop();
      setTrainerStatus("Stopping training and preserving latest checkpoint…");
      setStatus("Stopping training");
      return;
    }
    setTrainerStatus("No active training run to stop.");
  }

  function licenseMatchesFilter(result, filter) {
    const group = licenseGroup(result.license);
    if (filter === "all") return true;
    if (filter === "reusable") return group !== "other";
    return group === filter;
  }

  async function selectCommonsResult(result, button) {
    commonsSelectionAbortController?.abort();
    commonsSelectionAbortController = new AbortController();
    const requestController = commonsSelectionAbortController;
    const originalLabel = button.textContent;
    button.disabled = true;
    button.textContent = "Upgrading…";
    if (elements.trainerSourceMeta) {
      elements.trainerSourceMeta.textContent = `${result.title} (Loading full-resolution image…)`;
    }
    if (elements.commonsStatus) {
      elements.commonsStatus.textContent = displayMessage(
        `Loading high-resolution image for ${result.title}…`,
      );
    }
    setTrainerStatus(`Loading high-resolution image for ${result.title}…`);
    updateTelemetry({ status: "Loading image" });
    setStatus("Upgrading texture resolution");

    try {
      let decoded = null;
      let usedFallback = false;
      let resolvedUrl = null;
      try {
        resolvedUrl = await resolveFullResImageUrl(result, {
          signal: requestController.signal,
        });
        decoded = await loadRemoteImage(resolvedUrl, {
          signal: requestController.signal,
        });
      } catch (highResError) {
        if (highResError?.name === "AbortError") throw highResError;
        if (!result.thumbnailUrl || resolvedUrl === result.thumbnailUrl) {
          throw highResError;
        }
        usedFallback = true;
        terminal(
          "Commons high-res",
          `high-res load failed for ${result.title}; falling back to search thumbnail`,
          "warning",
        );
        decoded = await loadRemoteImage(result.thumbnailUrl, {
          signal: requestController.signal,
        });
      }

      if (requestController !== commonsSelectionAbortController) {
        decoded.cleanup?.();
        return;
      }

      applyLoadedSource(decoded.image, {
        title: result.title,
        width: decoded.width,
        height: decoded.height,
        creator: result.artist,
        license: result.license,
        sourceUrl: result.descriptionUrl,
        cleanup: decoded.cleanup,
        fallback: usedFallback,
      });
      button.disabled = false;
      button.textContent = originalLabel;
      if (elements.commonsStatus) {
        elements.commonsStatus.textContent = displayMessage(
          usedFallback
            ? `${result.title} loaded using search thumbnail fallback (${decoded.width} × ${decoded.height} px).`
            : `${result.title} loaded at ${decoded.width} × ${decoded.height} px into the square cropper.`,
        );
      }
    } catch (error) {
      if (error?.name === "AbortError") {
        button.disabled = false;
        button.textContent = originalLabel;
        return;
      }
      button.disabled = false;
      button.textContent = originalLabel;
      if (elements.trainerSourceMeta && !sourceImage) {
        elements.trainerSourceMeta.textContent = "No image loaded";
      }
      updateTelemetry({ status: sourceImage ? "Patch ready" : "Idle" });
      if (elements.commonsStatus) {
        elements.commonsStatus.textContent = displayMessage(
          `Direct import failed: ${error instanceof Error ? error.message : String(error)}. Download from the source page and upload locally.`,
        );
      }
      setTrainerStatus("Could not load selected Wikimedia image.");
      terminal(
        "Commons import",
        "browser blocked direct image fetch; download locally and upload",
        "warning",
      );
    }
  }

  function renderCommonsResults(results, filter) {
    if (!elements.commonsResults) return 0;
    elements.commonsResults.replaceChildren();
    const filtered = results.filter((result) =>
      licenseMatchesFilter(result, filter),
    );
    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "commons-empty";
      empty.textContent = "No results match the selected license filter.";
      elements.commonsResults.append(empty);
      return 0;
    }
    for (const result of filtered) {
      const card = document.createElement("article");
      card.className = "commons-card";

      const image = document.createElement("img");
      image.src = result.thumbnailUrl;
      image.alt = result.title;
      image.loading = "lazy";
      image.referrerPolicy = "no-referrer";

      const body = document.createElement("div");
      body.className = "commons-card__body";

      const license = document.createElement("span");
      license.className = "commons-card__license";
      license.textContent = result.license;

      const title = document.createElement("h3");
      title.textContent = result.title;

      const creator = document.createElement("p");
      creator.textContent = result.artist || "Unknown creator";

      const dimensions = document.createElement("p");
      dimensions.className = "commons-card__meta";
      dimensions.textContent = `${result.width || "?"} × ${result.height || "?"} · ${result.mime || "image"}${formatFileSize(result.bytes)}`;

      const actions = document.createElement("div");
      actions.className = "commons-card__actions";

      const useBtn = document.createElement("button");
      useBtn.type = "button";
      useBtn.className = "mini-button mini-button--highlight";
      useBtn.textContent = "Use image";
      useBtn.addEventListener("click", () =>
        selectCommonsResult(result, useBtn),
      );

      const sourceLink = document.createElement("a");
      sourceLink.className = "mini-button";
      sourceLink.href = result.descriptionUrl;
      sourceLink.target = "_blank";
      sourceLink.rel = "noopener noreferrer";
      sourceLink.textContent = "Source";

      actions.append(useBtn, sourceLink);
      body.append(license, title, creator, dimensions, actions);
      card.append(image, body);
      elements.commonsResults.append(card);
    }
    return filtered.length;
  }

  async function runCommonsSearch(event) {
    event?.preventDefault();
    const query = elements.commonsInput?.value.trim() || "";
    if (!query) {
      if (elements.commonsStatus) {
        elements.commonsStatus.textContent = displayMessage(
          "Enter search terms.",
        );
      }
      return;
    }
    commonsAbortController?.abort();
    commonsAbortController = new AbortController();
    const requestController = commonsAbortController;
    if (elements.commonsButton) {
      elements.commonsButton.disabled = true;
      elements.commonsButton.textContent = "Searching";
    }
    if (elements.commonsStatus) {
      elements.commonsStatus.textContent = displayMessage(
        "Querying Wikimedia Commons and reading per-file license metadata.",
      );
    }
    try {
      const results = await searchCommons(query, {
        limit: 24,
        signal: requestController.signal,
      });
      if (requestController !== commonsAbortController) return;
      const count = renderCommonsResults(
        results,
        elements.commonsLicense?.value || "reusable",
      );
      if (elements.commonsStatus) {
        elements.commonsStatus.textContent = displayMessage(
          `${count} results displayed. Verify each source page before reuse.`,
        );
      }
      setStatus(`${count} open media results`);
    } catch (error) {
      if (error?.name === "AbortError") return;
      elements.commonsResults?.replaceChildren();
      if (elements.commonsStatus) {
        elements.commonsStatus.textContent = displayMessage(
          `Search failed: ${error instanceof Error ? error.message : String(error)} Internet access is required.`,
        );
      }
      terminal(
        "Commons search",
        error instanceof Error ? error.message : String(error),
        "warning",
      );
    } finally {
      if (
        requestController === commonsAbortController &&
        elements.commonsButton
      ) {
        elements.commonsButton.disabled = false;
        elements.commonsButton.textContent = "Search";
      }
    }
  }

  function attachEvents() {
    const options = { signal: eventController.signal };

    elements.trainerImageUpload?.addEventListener(
      "change",
      () => handleLocalUpload(elements.trainerImageUpload.files?.[0]),
      options,
    );

    elements.trainerCropCanvas?.addEventListener(
      "pointerdown",
      (event) => {
        if (trainingBusy || !sourceImage || event.button !== 0) return;
        clearContinuation();
        const rect = elements.trainerCropCanvas.getBoundingClientRect();
        dragState = {
          pointerId: event.pointerId,
          clientX: event.clientX,
          clientY: event.clientY,
          rectWidth: Math.max(1, rect.width),
          rectHeight: Math.max(1, rect.height),
        };
        elements.trainerCropCanvas.classList.add("is-dragging");
        try {
          elements.trainerCropCanvas.setPointerCapture(event.pointerId);
        } catch {
          // Synthetic pointer events in tests may lack capture support.
        }
      },
      options,
    );

    elements.trainerCropCanvas?.addEventListener(
      "pointermove",
      (event) => {
        if (
          !dragState ||
          dragState.pointerId !== event.pointerId ||
          !sourceImage
        ) {
          return;
        }
        const region = computeCropRegion();
        const canvasScaleX = CROP_VIEWPORT_SIZE / dragState.rectWidth;
        const canvasScaleY = CROP_VIEWPORT_SIZE / dragState.rectHeight;
        const dx = (event.clientX - dragState.clientX) * canvasScaleX;
        const dy = (event.clientY - dragState.clientY) * canvasScaleY;
        dragState.clientX = event.clientX;
        dragState.clientY = event.clientY;
        const nextCx = region.cx - dx / region.displayScale;
        const nextCy = region.cy - dy / region.displayScale;
        const clamped = computeCropRect({
          sourceWidth,
          sourceHeight,
          zoom: cropZoom,
          centerX: nextCx / sourceWidth,
          centerY: nextCy / sourceHeight,
        });
        cropCenterX = clamped.centerX;
        cropCenterY = clamped.centerY;
        renderCropAndPatch();
      },
      options,
    );

    const endDrag = (event) => {
      if (
        !dragState ||
        (event.pointerId !== undefined &&
          event.pointerId !== dragState.pointerId)
      ) {
        return;
      }
      dragState = null;
      elements.trainerCropCanvas?.classList.remove("is-dragging");
    };
    ["pointerup", "pointercancel", "lostpointercapture"].forEach((type) => {
      elements.trainerCropCanvas?.addEventListener(type, endDrag, options);
    });

    elements.trainerCropZoom?.addEventListener(
      "input",
      () => {
        clearContinuation();
        cropZoom = clamp(Number(elements.trainerCropZoom.value) || 1, 1, 6);
        renderCropAndPatch();
      },
      options,
    );

    elements.trainerCropReset?.addEventListener(
      "click",
      () => {
        clearContinuation();
        cropZoom = 1;
        cropCenterX = 0.5;
        cropCenterY = 0.5;
        renderCropAndPatch();
      },
      options,
    );

    elements.trainerGridSize?.addEventListener(
      "change",
      () => {
        clearContinuation();
        renderCropAndPatch();
        updateTelemetry();
      },
      options,
    );

    elements.trainerLossEngine?.addEventListener(
      "change",
      () => {
        clearContinuation();
        updateEngineNote();
        updateTelemetry();
      },
      options,
    );

    elements.trainerStartingWeights?.addEventListener(
      "change",
      clearContinuation,
      options,
    );

    elements.trainerStart?.addEventListener("click", startTraining, options);
    elements.trainerContinue?.addEventListener(
      "click",
      continueTraining,
      options,
    );
    elements.trainerPause?.addEventListener(
      "click",
      pauseOrResumeTraining,
      options,
    );
    elements.trainerStop?.addEventListener("click", stopTraining, options);

    elements.trainerImportJson?.addEventListener(
      "change",
      () => importCheckpointFile(elements.trainerImportJson.files?.[0]),
      options,
    );

    elements.trainerExportJson?.addEventListener(
      "click",
      () => exportCheckpointRecord(getActiveCheckpoint()),
      options,
    );

    elements.trainerOpenLab?.addEventListener(
      "click",
      () => {
        const active = getActiveCheckpoint();
        if (active) openInLab?.(active);
      },
      options,
    );

    elements.trainerCopyCli?.addEventListener(
      "click",
      () => void copyOfflineCommand(),
      options,
    );

    elements.commonsForm?.addEventListener("submit", runCommonsSearch, options);
    elements.commonsLicense?.addEventListener(
      "change",
      () => {
        if (elements.commonsResults?.childElementCount) runCommonsSearch();
      },
      options,
    );
  }

  function refreshPanels() {
    updateEngineNote();
    renderCropAndPatch();
    return refreshCheckpoints();
  }

  function initialize() {
    drawLivePreview();
    drawLossChart(lossHistory);
    attachEvents();
    void refreshPanels();
  }

  async function copyOfflineCommand() {
    const commandText = `${elements.trainerOfflineCli?.textContent?.trim() || OFFLINE_CLI_COMMAND}\n${OFFLINE_AMD_HINT}`;
    const write =
      typeof clipboardWrite === "function"
        ? clipboardWrite
        : navigator?.clipboard?.writeText
          ? (text) => navigator.clipboard.writeText(text)
          : null;
    if (!write) {
      setStatus("Select and copy the offline GPU command manually");
      return false;
    }
    try {
      await write(commandText);
      if (elements.trainerCopyCli) {
        elements.trainerCopyCli.textContent = "Copied!";
        clearTimeout(copyFeedbackTimer);
        copyFeedbackTimer = setTimeout(() => {
          copyFeedbackTimer = null;
          if (!disposed && elements.trainerCopyCli) {
            elements.trainerCopyCli.textContent = copyResetLabel;
          }
        }, 1800);
      }
      setStatus("Offline GPU command copied");
      return true;
    } catch {
      setStatus("Clipboard copy blocked; copy the command manually");
      return false;
    }
  }

  function dispose() {
    disposed = true;
    clearTimeout(copyFeedbackTimer);
    copyFeedbackTimer = null;
    eventController.abort();
    commonsAbortController?.abort();
    commonsSelectionAbortController?.abort();
    releaseSource();
    activeTrainingSession?.stop?.();
    activeTrainingSession = null;
    if (trainingBusy) lastTrainingRun = null;
    else clearContinuation();
  }

  async function importCheckpointText(text) {
    if (trainingBusy)
      throw new Error("Wait for training to finish before importing.");
    const checkpoint = store.importCheckpointJson(text);
    const render = () =>
      renderLivePreviewForCheckpoint(checkpoint, { final: true });
    const preview = withExclusiveCompute
      ? await withExclusiveCompute(render)
      : await render();
    const saved = await store.saveCheckpoint({
      id: checkpoint.id,
      name: checkpoint.name,
      checkpoint,
      engine: "imported",
      gridSize: checkpoint.startup?.gridSize || 128,
      previewThumbnailDataUrl: preview.dataUrl,
    });
    clearContinuation();
    activeCheckpointId = saved.id;
    await refreshCheckpoints();
    return saved;
  }

  return Object.freeze({
    initialize,
    refreshPanels,
    dispose,
    startTraining,
    continueTraining,
    getTargetPatch: extractTargetPatch,
    importCheckpointText,
  });
}
