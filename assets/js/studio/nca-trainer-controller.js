import { licenseGroup, searchCommons } from "../core/commons-search.js";
import { NcaTrainerStore } from "../core/nca-trainer-store.js";
import { clamp, downloadBlob, sanitizeModelName } from "../core/utils.js";
import { displayMessage } from "../ui/messages.js";
import { terminal } from "../ui/terminal.js";
import { updateRangeProgress } from "../ui/workbench-shell.js";

const VALID_GRID_SIZES = new Set([48, 64, 96]);
const MAX_SOURCE_EDGE = 1536;
const MAX_UPLOAD_BYTES = 12 * 1024 * 1024;
const CROP_VIEWPORT_SIZE = 256;
const CROP_BOX_SIZE = 192;
const CROP_BOX_MARGIN = (CROP_VIEWPORT_SIZE - CROP_BOX_SIZE) / 2;

export const TRAINER_ENGINE_SPECS = Object.freeze({
  "pyramid-patch-ot": Object.freeze({
    label: "Pyramid Patch OT",
    description:
      "Built-in zero-download μNCA-style multi-scale patch optimal transport using bundled TensorFlow.js.",
  }),
  mobilenet: Object.freeze({
    label: "Perceptual CNN (MobileNet)",
    description:
      "Opt-in external download from Google's public TF.js CDN, cached locally in this browser.",
  }),
  "fast-random-gram": Object.freeze({
    label: "Fast Random Gram",
    description:
      "Built-in lightweight multi-scale random filter Gram statistics fallback with low memory overhead.",
  }),
});

function formatByteName(name) {
  return (
    String(name || "texture")
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48) || "texture"
  );
}

async function decodeImageFile(file) {
  if (!file || !String(file.type || "").startsWith("image/")) {
    throw new Error("Only PNG, JPG, or WebP image files are supported.");
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(`${file.name} exceeds the 12 MB upload limit.`);
  }
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    const url = URL.createObjectURL(file);
    try {
      bitmap = await new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () =>
          reject(new Error(`Could not decode ${file.name}.`));
        image.src = url;
      });
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const originalWidth = bitmap.width || 1;
  const originalHeight = bitmap.height || 1;
  const scale = Math.min(
    1,
    MAX_SOURCE_EDGE / Math.max(originalWidth, originalHeight),
  );
  const width = Math.max(1, Math.round(originalWidth * scale));
  const height = Math.max(1, Math.round(originalHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { alpha: false });
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, width, height);
  if (typeof bitmap.close === "function") bitmap.close();
  return { canvas, originalWidth, originalHeight };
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
  trainingEngineFactory = null,
}) {
  let sourceCanvas = null;
  let sourceMeta = null;
  let cropZoom = 1;
  let cropCenterX = 0.5;
  let cropCenterY = 0.5;
  let dragState = null;

  let checkpoints = [];
  let activeCheckpointId = null;
  let activeTrainingSession = null;
  let trainingBusy = false;
  let lossHistory = [];
  let commonsAbortController = null;
  const eventController = new AbortController();
  const patchWorkCanvas = document.createElement("canvas");

  function currentGridSize() {
    const value = Number(elements.trainerGridSize?.value);
    return VALID_GRID_SIZES.has(value) ? value : 64;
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
    if (!sourceCanvas) return null;
    const width = sourceCanvas.width;
    const height = sourceCanvas.height;
    const baseSide = Math.min(width, height);
    const side = Math.max(1, baseSide / cropZoom);
    const half = side * 0.5;
    const cx = clamp(cropCenterX * width, half, width - half);
    const cy = clamp(cropCenterY * height, half, height - half);
    cropCenterX = cx / width;
    cropCenterY = cy / height;
    return {
      sx: cx - half,
      sy: cy - half,
      side,
      cx,
      cy,
      displayScale: CROP_BOX_SIZE / side,
    };
  }

  function renderCropCanvas() {
    const canvas = elements.trainerCropCanvas;
    if (!canvas) return;
    const context = canvas.getContext("2d", { alpha: false });
    context.fillStyle = "#06070a";
    context.fillRect(0, 0, canvas.width, canvas.height);

    const hasSource = Boolean(sourceCanvas);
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
    const scale = region.displayScale;
    const drawX = canvas.width * 0.5 - region.cx * scale;
    const drawY = canvas.height * 0.5 - region.cy * scale;
    const drawW = sourceCanvas.width * scale;
    const drawH = sourceCanvas.height * scale;

    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.drawImage(sourceCanvas, drawX, drawY, drawW, drawH);

    // Dim outside the square selection box while keeping context visible.
    context.fillStyle = "rgba(0, 0, 0, 0.58)";
    context.fillRect(0, 0, canvas.width, CROP_BOX_MARGIN);
    context.fillRect(
      0,
      CROP_BOX_MARGIN + CROP_BOX_SIZE,
      canvas.width,
      CROP_BOX_MARGIN,
    );
    context.fillRect(0, CROP_BOX_MARGIN, CROP_BOX_MARGIN, CROP_BOX_SIZE);
    context.fillRect(
      CROP_BOX_MARGIN + CROP_BOX_SIZE,
      CROP_BOX_MARGIN,
      CROP_BOX_MARGIN,
      CROP_BOX_SIZE,
    );

    context.strokeStyle = "rgba(255, 255, 255, 0.16)";
    context.lineWidth = 1;
    for (let i = 1; i <= 2; i += 1) {
      const offset = CROP_BOX_MARGIN + (CROP_BOX_SIZE * i) / 3;
      context.beginPath();
      context.moveTo(offset, CROP_BOX_MARGIN);
      context.lineTo(offset, CROP_BOX_MARGIN + CROP_BOX_SIZE);
      context.moveTo(CROP_BOX_MARGIN, offset);
      context.lineTo(CROP_BOX_MARGIN + CROP_BOX_SIZE, offset);
      context.stroke();
    }

    context.strokeStyle = "#38bdf8";
    context.lineWidth = 1.5;
    context.strokeRect(
      CROP_BOX_MARGIN,
      CROP_BOX_MARGIN,
      CROP_BOX_SIZE,
      CROP_BOX_SIZE,
    );
  }

  function extractTargetPatch() {
    const preview = elements.trainerPatchPreview;
    const gridSize = currentGridSize();
    if (!sourceCanvas) {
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
    patchWorkCanvas.width = gridSize;
    patchWorkCanvas.height = gridSize;
    const workContext = patchWorkCanvas.getContext("2d", {
      alpha: false,
      willReadFrequently: true,
    });
    workContext.imageSmoothingEnabled = true;
    workContext.imageSmoothingQuality = "high";
    workContext.drawImage(
      sourceCanvas,
      region.sx,
      region.sy,
      region.side,
      region.side,
      0,
      0,
      gridSize,
      gridSize,
    );

    const imageData = workContext.getImageData(0, 0, gridSize, gridSize);
    const pixels = new Float32Array(gridSize * gridSize * 3);
    for (let i = 0; i < gridSize * gridSize; i += 1) {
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
      elements.trainerPatchMeta.textContent = `${gridSize} × ${gridSize} px patch ready`;
    }

    return {
      width: gridSize,
      height: gridSize,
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

  function applyLoadedSource(canvas, meta) {
    sourceCanvas = canvas;
    sourceMeta = meta;
    cropZoom = 1;
    cropCenterX = 0.5;
    cropCenterY = 0.5;
    if (elements.trainerSourceMeta) {
      elements.trainerSourceMeta.textContent = `${meta.title} (${meta.originalWidth} × ${meta.originalHeight})`;
    }
    renderCropAndPatch();
    updateTelemetry({
      status: "Patch ready",
      step: 0,
      loss: NaN,
      elapsedSeconds: 0,
    });
    setTrainerStatus(
      `Loaded ${meta.title}. Drag the cropper or adjust zoom to choose your square patch.`,
    );
    setStatus("Target image loaded");
  }

  async function handleLocalUpload(file) {
    if (!file) return;
    try {
      const decoded = await decodeImageFile(file);
      applyLoadedSource(decoded.canvas, {
        title: file.name,
        originalWidth: decoded.originalWidth,
        originalHeight: decoded.originalHeight,
        license: "User provided",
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

      if (record.thumbnail) {
        const img = document.createElement("img");
        img.className = "trainer-checkpoint-thumb";
        img.src = record.thumbnail;
        img.alt = `${record.name} target patch`;
        card.append(img);
      } else {
        const badge = document.createElement("div");
        badge.className =
          "trainer-checkpoint-thumb trainer-checkpoint-thumb--empty";
        badge.textContent = "NCA";
        card.append(badge);
      }

      const body = document.createElement("div");
      body.className = "trainer-checkpoint-body";

      const title = document.createElement("h4");
      title.textContent = record.name;

      const meta = document.createElement("p");
      meta.className = "trainer-checkpoint-meta";
      const engineLabel =
        TRAINER_ENGINE_SPECS[record.engine]?.label || record.engine || "Imported";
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
      deleteBtn.addEventListener("click", () => deleteCheckpointRecord(record.id));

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
    await store.deleteCheckpoint(id);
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
    if (!file) return;
    try {
      const text = await file.text();
      const checkpoint = store.importCheckpointJson(text);
      const saved = await store.saveCheckpoint({
        id: checkpoint.id,
        name: checkpoint.name,
        checkpoint,
        engine: "imported",
        gridSize: checkpoint.startup?.gridSize || 64,
        thumbnail: "",
      });
      activeCheckpointId = saved.id;
      await refreshCheckpoints();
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
    if (elements.trainerStop) elements.trainerStop.disabled = !trainingBusy;
    if (elements.trainerGridSize)
      elements.trainerGridSize.disabled = trainingBusy;
    if (elements.trainerLossEngine)
      elements.trainerLossEngine.disabled = trainingBusy;
    if (elements.trainerImageUpload)
      elements.trainerImageUpload.disabled = trainingBusy;
    renderCropCanvas();
    updateCheckpointActionButtons();
  }

  async function startTraining() {
    if (trainingBusy) return false;
    const patch = extractTargetPatch();
    if (!patch) {
      setTrainerStatus(
        "Load a target image and crop a texture patch before starting training.",
      );
      updateTelemetry({ status: "Waiting for patch" });
      setStatus("Load a target image first");
      return false;
    }

    const name = sanitizeModelName(
      elements.trainerModelName?.value || "Custom Texture",
    );
    if (elements.trainerModelName) elements.trainerModelName.value = name;
    const gridSize = currentGridSize();
    const engineId = currentEngineId();
    const engineLabel = currentEngineSpec().label;

    if (typeof trainingEngineFactory !== "function") {
      updateTelemetry({
        status: "Patch ready (Phase 1)",
        gridSize,
        engine: engineLabel,
        step: 0,
        loss: NaN,
        elapsedSeconds: 0,
      });
      setTrainerStatus(
        `Target patch (${gridSize}×${gridSize}) validated with ${engineLabel}. Live TensorFlow.js training engines will attach in Phase 2 — you can import or open a checkpoint JSON now.`,
      );
      terminal(
        "Trainer",
        `${name} · ${gridSize}×${gridSize} · ${engineLabel} patch validated (Phase 1 scaffold)`,
      );
      setStatus("Target patch validated");
      return true;
    }

    // Phase 2 live TF.js training hook
    lossHistory = [];
    drawLossChart(lossHistory);
    setTrainingUiBusy(true);
    if (elements.trainerProgress) elements.trainerProgress.value = 1;
    updateTelemetry({
      status: "Starting",
      gridSize,
      engine: engineLabel,
      step: 0,
      loss: NaN,
      elapsedSeconds: 0,
    });

    try {
      const run = () =>
        trainingEngineFactory({
          patch,
          gridSize,
          engine: engineId,
          name,
          onProgress({ step, loss, elapsedSeconds, progress, tensors, previewCanvas }) {
            if (Number.isFinite(loss)) {
              lossHistory.push({ step, loss });
              drawLossChart(lossHistory);
            }
            if (previewCanvas) drawLivePreview(previewCanvas);
            if (elements.trainerProgress && Number.isFinite(progress)) {
              elements.trainerProgress.value = clamp(progress, 0, 100);
            }
            updateTelemetry({
              status: "Training",
              backend: globalThis.tf?.getBackend?.()?.toUpperCase() || "TFJS",
              gridSize,
              engine: engineLabel,
              step,
              loss,
              elapsedSeconds,
              tensors: tensors ?? globalThis.tf?.memory?.().numTensors ?? 0,
            });
          },
          setSession(session) {
            activeTrainingSession = session;
          },
        });
      const result = withExclusiveCompute
        ? await withExclusiveCompute(run)
        : await run();
      if (result?.checkpoint) {
        const saved = await store.saveCheckpoint({
          id: result.checkpoint.id,
          name: result.checkpoint.name,
          checkpoint: result.checkpoint,
          thumbnail: patch.dataUrl,
          engine: engineId,
          gridSize,
          step: result.step,
          loss: result.loss,
        });
        activeCheckpointId = saved.id;
        await refreshCheckpoints();
        updateTelemetry({
          status: "Ready",
          gridSize,
          engine: engineLabel,
          step: result.step ?? 0,
          loss: result.loss ?? NaN,
        });
        setTrainerStatus(`${saved.name} trained and saved locally.`);
        setStatus("Texture NCA checkpoint ready");
      }
      return true;
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      updateTelemetry({ status: "Error" });
      setTrainerStatus(`Training error: ${message}`);
      terminal("Trainer", message, "warning");
      setStatus("Training error");
      return false;
    } finally {
      activeTrainingSession = null;
      setTrainingUiBusy(false);
    }
  }

  function stopTraining() {
    if (activeTrainingSession?.stop) {
      activeTrainingSession.stop();
      setTrainerStatus("Stopping training and preserving latest checkpoint.");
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
    const originalLabel = button.textContent;
    button.disabled = true;
    button.textContent = "Fetching";
    try {
      const response = await fetch(result.thumbnailUrl, { mode: "cors" });
      if (!response.ok) {
        throw new Error(`Image server returned ${response.status}.`);
      }
      const blob = await response.blob();
      const extension = blob.type.includes("png")
        ? "png"
        : blob.type.includes("webp")
          ? "webp"
          : "jpg";
      const file = new File(
        [blob],
        `${result.title.replace(/[^a-z0-9]+/gi, "_").slice(0, 60)}.${extension}`,
        { type: blob.type || "image/jpeg" },
      );
      const decoded = await decodeImageFile(file);
      applyLoadedSource(decoded.canvas, {
        title: result.title,
        originalWidth: decoded.originalWidth,
        originalHeight: decoded.originalHeight,
        creator: result.artist,
        license: result.license,
        sourceUrl: result.descriptionUrl,
      });
      button.textContent = "Loaded";
      if (elements.commonsStatus) {
        elements.commonsStatus.textContent = displayMessage(
          `${result.title} loaded into the square cropper.`,
        );
      }
    } catch (error) {
      button.textContent = originalLabel;
      button.disabled = false;
      if (elements.commonsStatus) {
        elements.commonsStatus.textContent = displayMessage(
          `Direct import failed: ${error instanceof Error ? error.message : String(error)}. Download from the source page and upload locally.`,
        );
      }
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
      dimensions.textContent = `${result.width || "?"} × ${result.height || "?"} · ${result.mime || "image"}`;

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
        elements.commonsStatus.textContent = displayMessage("Enter search terms.");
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
      if (requestController === commonsAbortController && elements.commonsButton) {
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
        if (!sourceCanvas || event.button !== 0) return;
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
        if (!dragState || dragState.pointerId !== event.pointerId || !sourceCanvas) {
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
        cropCenterX = nextCx / sourceCanvas.width;
        cropCenterY = nextCy / sourceCanvas.height;
        renderCropAndPatch();
      },
      options,
    );

    const endDrag = (event) => {
      if (!dragState || (event.pointerId !== undefined && event.pointerId !== dragState.pointerId)) {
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
        cropZoom = clamp(Number(elements.trainerCropZoom.value) || 1, 1, 6);
        renderCropAndPatch();
      },
      options,
    );

    elements.trainerCropReset?.addEventListener(
      "click",
      () => {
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
        renderCropAndPatch();
        updateTelemetry();
      },
      options,
    );

    elements.trainerLossEngine?.addEventListener(
      "change",
      () => {
        updateEngineNote();
        updateTelemetry();
      },
      options,
    );

    elements.trainerStart?.addEventListener("click", startTraining, options);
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

  function dispose() {
    eventController.abort();
    commonsAbortController?.abort();
    activeTrainingSession?.stop?.();
    activeTrainingSession = null;
  }

  return Object.freeze({
    initialize,
    refreshPanels,
    dispose,
    getTargetPatch: extractTargetPatch,
    importCheckpointText: async (text) => {
      const checkpoint = store.importCheckpointJson(text);
      const saved = await store.saveCheckpoint({
        id: checkpoint.id,
        name: checkpoint.name,
        checkpoint,
        engine: "imported",
        gridSize: checkpoint.startup?.gridSize || 64,
        thumbnail: "",
      });
      activeCheckpointId = saved.id;
      await refreshCheckpoints();
      return saved;
    },
  });
}
