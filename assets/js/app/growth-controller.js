// Route-local interactions only. Playback remains owned by the app controller.
import {
  setBrushRailVisible,
  updateBrushPreview,
} from "../ui/workbench-shell.js";
import { renderModelTechnicalInfo } from "./controls-controller.js";
import { PATTERNS } from "../models/neural-growth/patterns.js";
import { createGrowthVitalityHud } from "../ui/growth-vitality-hud.js";
import { createAudioDebugPanel } from "../ui/audio-debug-panel.js";
import { rhythmController } from "../core/rhythm-controller.js";
import { drawPhotoCover } from "../models/neural-growth/photo-guide.js";
import { BRUSH_PATTERNS, hasPatternScale, shouldSeedDormantBrush } from "../models/neural-growth/brush-patterns.js";
import {
  licenseGroup,
  resolveFullResImageUrl,
  searchCommons,
} from "../core/commons-search.js";

const FAVORITES_KEY = "latent-field:growth-favorites";
const RECENTS_KEY = "latent-field:growth-recents";

// Invert VISUALIZE's viewport transform in bottom-up simulation coordinates.
export function getGridCoords(event, model, rect, surface = null) {
  if (!rect || rect.width <= 0 || rect.height <= 0) return null;
  const bufferAspect =
    surface?.width > 0 && surface?.height > 0
      ? surface.width / surface.height
      : rect.width / rect.height;
  const rectAspect = rect.width / rect.height;
  const contentWidth =
    rectAspect > bufferAspect ? rect.height * bufferAspect : rect.width;
  const contentHeight =
    rectAspect > bufferAspect ? rect.height : rect.width / bufferAspect;
  const minSide = Math.min(contentWidth, contentHeight);
  if (!minSide) return null;
  const contentLeft = rect.left + (rect.width - contentWidth) * 0.5;
  const contentTop = rect.top + (rect.height - contentHeight) * 0.5;
  const localX = event.clientX - contentLeft;
  const localY = event.clientY - contentTop;
  if (
    localX < 0 ||
    localX >= contentWidth ||
    localY < 0 ||
    localY >= contentHeight
  )
    return null;
  const x = (localX - contentWidth * 0.5) / minSide;
  const y = (localY - contentHeight * 0.5) / minSide;
  const zoom = Math.max(
    1,
    Math.min(8, Number(model.effectiveZoom ?? model.parameters?.zoom) || 1),
  );
  const pan = model.effectivePan || [0, 0];
  const wrap = (value) => ((value % 1) + 1) % 1;
  const nx = wrap(0.5 + x / zoom + pan[0]);
  const ny = wrap(0.5 - y / zoom + pan[1]);
  return {
    gx: Math.floor(nx * model.simulationSize),
    gy: Math.floor(ny * model.simulationSize),
    nx,
    ny,
  };
}

function loadStorageJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch (_) {
    return fallback;
  }
}

function saveStorageJson(key, data) {
  try {
    localStorage.setItem(key, JSON.stringify(data));
  } catch (_) {}
}

function loadRemoteGuideImage(url, signal) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.referrerPolicy = "no-referrer";
    const detach = () => {
      image.onload = image.onerror = null;
      signal.removeEventListener("abort", abort);
    };
    const abort = () => {
      detach();
      image.src = "";
      reject(new DOMException("Aborted", "AbortError"));
    };
    if (signal.aborted) return abort();
    signal.addEventListener("abort", abort, { once: true });
    image.onload = () => {
      detach();
      if (!image.naturalWidth || !image.naturalHeight) {
        image.src = "";
        reject(new Error("The remote image has empty dimensions."));
        return;
      }
      resolve(image);
    };
    image.onerror = () => {
      detach();
      image.src = "";
      reject(new Error("Could not load this Commons image with CORS."));
    };
    image.src = url;
  });
}

export function createGrowthController({
  elements,
  getModel,
  getView,
  render,
  setAnimation,
  setStatus,
  withExclusiveCompute,
  onParameterChange,
  getAudioDebugState = () => ({}),
}) {
  let busy = false;
  let pointerId = null;
  let pointerModel = null;
  let lastInfo = null;
  let photoLoading = false;
  let photoRevision = 0;
  let lastPhoto = null;
  let photoRequest = null;
  let commonsSearchRequest = null;
  let commonsResults = [];
  let disposed = false;
  const listeners = [];
  const activeModel = () =>
    getView() === "lab" && getModel()?.id === "neural-growth"
      ? getModel()
      : null;
  const vitalityHud = createGrowthVitalityHud({
    panel: elements.growthDiagnostics,
    getModel: activeModel,
    render: () => render({ forceAnalysis: true }),
    toggleButton: elements.toggleGrowthDiagnostics,
  });
  const audioDebug = createAudioDebugPanel({
    panel: elements.growthAudioDebug,
    getState: () => ({ ...getAudioDebugState(), active: Boolean(activeModel()) }),
    rhythmController,
  });

  // Gallery state
  const favorites = new Set(loadStorageJson(FAVORITES_KEY, []));
  let recents = loadStorageJson(RECENTS_KEY, []);
  let currentTab = "all";
  let searchQuery = "";
  let customSelectHandler = null;
  let customActivePatternResolver = null;

  function saveFavorites() {
    saveStorageJson(FAVORITES_KEY, [...favorites]);
    if (elements.growthFavoritesCount) {
      elements.growthFavoritesCount.textContent = String(favorites.size);
    }
  }

  function getPatternCitation(pattern) {
    if (pattern.citation) return pattern.citation;
    if (pattern.category === "inception") {
      const raw = pattern.technicalId || pattern.id;
      const parts = raw.split("_");
      const layer = parts[0] || "Inception v1";
      const ch = parts[1] ? `#${parts[1]}` : "";
      return {
        source: "GoogLeNet Inception v1",
        details: `${layer} activation ${ch}`.trim(),
        license: "Distill CC-BY-4.0",
      };
    }
    if (pattern.category === "texture") {
      return {
        source: "Describing Textures in the Wild (DTD)",
        details: "Oxford VGG Gram Style Loss",
        license: "Distill CC-BY-4.0",
      };
    }
    return {
      source: "gl-bench Baseline",
      details: "Multiscale Gram and RGB Moments",
      license: "Project MIT terms",
    };
  }

  function updateTabCounts() {
    if (!elements.growthGalleryTabs) return;
    const allCount = PATTERNS.length;
    const textureCount = PATTERNS.filter(
      (p) => p.category === "texture",
    ).length;
    const inceptionCount = PATTERNS.filter(
      (p) => p.category === "inception",
    ).length;
    const organicCount = PATTERNS.filter(
      (p) => p.category === "organic",
    ).length;
    const testingCount = PATTERNS.filter(
      (p) => p.category === "testing",
    ).length;

    const allBtn = elements.growthGalleryTabs.querySelector(
      '[data-filter="all"]',
    );
    if (allBtn) allBtn.textContent = `All (${allCount})`;

    const texBtn = elements.growthGalleryTabs.querySelector(
      '[data-filter="texture"]',
    );
    if (texBtn) texBtn.textContent = `Textures (${textureCount})`;

    const incBtn = elements.growthGalleryTabs.querySelector(
      '[data-filter="inception"]',
    );
    if (incBtn) incBtn.textContent = `Inception (${inceptionCount})`;

    const orgBtn = elements.growthGalleryTabs.querySelector(
      '[data-filter="organic"]',
    );
    if (orgBtn) orgBtn.textContent = `Originals (${organicCount})`;

    const testingBtn = elements.growthGalleryTabs.querySelector(
      '[data-filter="testing"]',
    );
    if (testingBtn) testingBtn.textContent = `Testing / WIP (${testingCount})`;
  }

  function addRecent(patternId) {
    recents = [patternId, ...recents.filter((id) => id !== patternId)].slice(
      0,
      8,
    );
    saveStorageJson(RECENTS_KEY, recents);
    renderRecents();
  }

  function selectPattern(patternId) {
    if (customSelectHandler) {
      addRecent(patternId);
      const handler = customSelectHandler;
      customSelectHandler = null;
      customActivePatternResolver = null;
      const pattern = PATTERNS.find((p) => p.id === patternId);
      handler(patternId, pattern);
      renderGalleryGrid();
      elements.growthGalleryDialog?.close();
      return;
    }
    const model = activeModel();
    if (!model) return;
    addRecent(patternId);
    const patternSelect = elements.parameterControls?.querySelector(
      'select[aria-label="PATTERN"]',
    );
    if (patternSelect) {
      patternSelect.value = patternId;
      patternSelect.dispatchEvent(new Event("change"));
    } else {
      onParameterChange?.("pattern", patternId);
    }
    renderGalleryGrid();
    elements.growthGalleryDialog?.close();
  }

  function getFilteredPatterns() {
    const q = searchQuery.trim().toLowerCase();
    return PATTERNS.filter((pattern) => {
      if (currentTab === "texture" && pattern.category !== "texture")
        return false;
      if (currentTab === "inception" && pattern.category !== "inception")
        return false;
      if (currentTab === "organic" && pattern.category !== "organic")
        return false;
      if (currentTab === "testing" && pattern.category !== "testing")
        return false;
      if (currentTab === "favorites" && !favorites.has(pattern.id))
        return false;
      if (q) {
        const matchName = pattern.name.toLowerCase().includes(q);
        const matchId = pattern.id.toLowerCase().includes(q);
        const matchTech = (pattern.technicalId || "").toLowerCase().includes(q);
        const matchPack = pattern.pack.toLowerCase().includes(q);
        if (!matchName && !matchId && !matchTech && !matchPack) return false;
      }
      return true;
    });
  }

  function renderRecents() {
    if (!elements.growthRecentStrip || !elements.growthRecentItems) return;
    const validRecents = recents.filter((id) =>
      PATTERNS.some((p) => p.id === id),
    );
    if (validRecents.length === 0) {
      elements.growthRecentStrip.hidden = true;
      return;
    }
    elements.growthRecentStrip.hidden = false;
    elements.growthRecentItems.replaceChildren();
    for (const id of validRecents) {
      const pattern = PATTERNS.find((p) => p.id === id);
      if (!pattern) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "growth-gallery__recent-btn";
      btn.textContent = pattern.name;
      btn.addEventListener("click", () => selectPattern(pattern.id));
      elements.growthRecentItems.appendChild(btn);
    }
  }

  function renderGalleryGrid() {
    if (!elements.growthGalleryGrid) return;
    const model = activeModel();
    const activePatternId =
      customActivePatternResolver?.() ||
      model?.activePattern ||
      model?.parameters?.pattern ||
      "mixed4c-439";
    const filtered = getFilteredPatterns();

    if (elements.growthGalleryCount) {
      elements.growthGalleryCount.textContent = `${filtered.length} pattern${filtered.length === 1 ? "" : "s"}`;
    }
    if (elements.growthFavoritesCount) {
      elements.growthFavoritesCount.textContent = String(favorites.size);
    }

    elements.growthGalleryGrid.replaceChildren();

    if (filtered.length === 0) {
      const empty = document.createElement("div");
      empty.className = "growth-gallery__empty";
      empty.style.gridColumn = "1 / -1";
      empty.style.padding = "2rem";
      empty.style.textAlign = "center";
      empty.style.color = "var(--muted)";
      empty.style.font = "12px var(--mono)";
      empty.textContent =
        currentTab === "favorites"
          ? "No favorite patterns saved yet. Click the star on any card to bookmark it."
          : `No patterns found matching "${searchQuery}".`;
      elements.growthGalleryGrid.appendChild(empty);
      return;
    }

    for (const pattern of filtered) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "growth-gallery__card";
      card.dataset.patternId = pattern.id;
      if (pattern.description) card.title = pattern.description;
      if (pattern.id === activePatternId) {
        card.classList.add("is-selected");
        card.setAttribute("aria-selected", "true");
      }

      const thumbWrapper = document.createElement("div");
      thumbWrapper.className = "growth-gallery__thumb-wrapper";

      const thumb = document.createElement("img");
      thumb.className = "growth-gallery__thumb";
      thumb.src = pattern.previewUrl.href;
      thumb.alt = pattern.name;
      thumb.loading = "lazy";
      thumb.width = 128;
      thumb.height = 128;

      const favBtn = document.createElement("button");
      favBtn.type = "button";
      favBtn.className = "growth-gallery__fav-btn";
      favBtn.title = favorites.has(pattern.id)
        ? "Remove from favorites"
        : "Add to favorites";
      favBtn.textContent = favorites.has(pattern.id) ? "★" : "☆";
      if (favorites.has(pattern.id)) favBtn.classList.add("is-fav");

      favBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (favorites.has(pattern.id)) {
          favorites.delete(pattern.id);
          favBtn.textContent = "☆";
          favBtn.classList.remove("is-fav");
        } else {
          favorites.add(pattern.id);
          favBtn.textContent = "★";
          favBtn.classList.add("is-fav");
        }
        saveFavorites();
        if (currentTab === "favorites") {
          renderGalleryGrid();
        }
      });

      const infoBtn = document.createElement("button");
      infoBtn.type = "button";
      infoBtn.className = "growth-gallery__info-btn";
      infoBtn.title = "View source citation";
      infoBtn.textContent = "ℹ";

      infoBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const existingOverlay = thumbWrapper.querySelector(
          ".growth-gallery__info-overlay",
        );
        if (existingOverlay) {
          existingOverlay.remove();
          infoBtn.classList.remove("is-active");
          return;
        }

        elements.growthGalleryGrid
          .querySelectorAll(".growth-gallery__info-overlay")
          .forEach((el) => el.remove());
        elements.growthGalleryGrid
          .querySelectorAll(".growth-gallery__info-btn.is-active")
          .forEach((btn) => btn.classList.remove("is-active"));

        infoBtn.classList.add("is-active");

        const citation = getPatternCitation(pattern);
        const overlay = document.createElement("div");
        overlay.className = "growth-gallery__info-overlay";

        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.className = "growth-gallery__info-overlay-close";
        closeBtn.textContent = "✕";
        closeBtn.title = "Close info";
        closeBtn.addEventListener("click", (evt) => {
          evt.stopPropagation();
          overlay.remove();
          infoBtn.classList.remove("is-active");
        });

        const title = document.createElement("div");
        title.className = "growth-gallery__info-overlay-title";
        title.textContent = "Source Imagery";

        const srcEl = document.createElement("div");
        srcEl.className = "growth-gallery__info-overlay-source";
        srcEl.textContent = citation.source;

        const detailsEl = document.createElement("div");
        detailsEl.className = "growth-gallery__info-overlay-details";
        detailsEl.textContent = citation.details;

        const licenseEl = document.createElement("div");
        licenseEl.className = "growth-gallery__info-overlay-license";
        licenseEl.textContent = citation.license;

        overlay.append(closeBtn, title, srcEl, detailsEl, licenseEl);
        thumbWrapper.appendChild(overlay);
      });

      thumbWrapper.append(thumb, favBtn, infoBtn);

      const nameEl = document.createElement("div");
      nameEl.className = "growth-gallery__card-name";
      nameEl.textContent = pattern.name;

      const idEl = document.createElement("div");
      idEl.className = "growth-gallery__card-id";
      idEl.textContent = (pattern.technicalId || pattern.id).split("/").pop();

      const badge = document.createElement("span");
      badge.className = `growth-gallery__card-badge growth-gallery__card-badge--${pattern.category}`;
      badge.textContent =
        pattern.category === "texture"
          ? "Texture"
          : pattern.category === "inception"
            ? "Inception"
            : pattern.category === "testing"
              ? "Testing / WIP"
              : "Original";

      card.append(thumbWrapper, nameEl, idEl, badge);

      card.addEventListener("click", () => {
        selectPattern(pattern.id);
      });

      elements.growthGalleryGrid.appendChild(card);
    }
  }

  function update() {
    if (disposed) return;
    vitalityHud.update();
    const model = activeModel();
    if (elements.growthDebugDock) elements.growthDebugDock.hidden = !model;
    if (elements.openGrowthDebug) elements.openGrowthDebug.hidden = !model;
    audioDebug.update();
    elements.growthTools.hidden = !model;
    if (elements.growthPhotoTools) elements.growthPhotoTools.hidden = !model;
    if (elements.growthPhotoUpload)
      elements.growthPhotoUpload.disabled = busy || !model?.ready;
    const photo = model?.guidePhoto;
    if (elements.growthPhotoLoaded) elements.growthPhotoLoaded.hidden = !photo;
    if (elements.growthPhotoReseed) elements.growthPhotoReseed.disabled = busy || photoLoading || !photo || !model?.ready;
    if (elements.growthPhotoClear) elements.growthPhotoClear.disabled = busy || !photo;
    for (const button of elements.photoGuideCommonsResults?.querySelectorAll("button") || []) {
      button.disabled = busy || !model?.ready;
    }
    if (photo !== lastPhoto) {
      lastPhoto = photo;
      if (photo && elements.growthPhotoThumbnail) drawPhotoCover(elements.growthPhotoThumbnail, photo);
      if (elements.growthPhotoMeta) {
        const info = model?.guidePhotoInfo;
        elements.growthPhotoMeta.textContent = info ? `${info.width} × ${info.height} px · this session` : "";
      }
    }
    if (elements.growthCanvasTools) {
      setBrushRailVisible(elements.growthCanvasTools, Boolean(model));
      if (model) {
        const currentMode = model.parameters?.disturbanceMode || "erase";
        if (elements.growthBrushMode) {
          const select = elements.growthBrushMode;
          if (!select.options.length) {
            const definition = model.controls.find(
              ({ key }) => key === "disturbanceMode",
            );
            for (const { value, label } of definition.options) {
              const option = document.createElement("option");
              option.value = value;
              option.textContent = label;
              select.append(option);
            }
          }
          select.value = currentMode;
        }
        for (const btn of elements.growthBrushBtns) {
          const isActive = btn.dataset.brush === currentMode;
          btn.classList.toggle("is-active", isActive);
          btn.setAttribute("aria-pressed", String(isActive));
        }
        if (elements.growthBrushRadius) {
          const maxRadius = Math.min(
            256,
            Math.max(64, Math.floor((model.simulationSize || 256) / 2)),
          );
          elements.growthBrushRadius.max = String(maxRadius);
          const radius = Number(model.parameters?.brushRadius) || 16;
          elements.growthBrushRadius.value = Math.min(maxRadius, radius);
          updateBrushPreview(elements.growthBrushRadius);
          if (elements.growthBrushRadiusVal) {
            elements.growthBrushRadiusVal.textContent = `${elements.growthBrushRadius.value}px`;
          }
        }
        if (elements.growthColorOptions) {
          elements.growthColorOptions.hidden = currentMode !== "dye";
          const color = model.parameters?.dyeColor || "#00f0ff";
          if (elements.growthColorPicker)
            elements.growthColorPicker.value = color;
          if (elements.growthColorHex)
            elements.growthColorHex.value = color.toUpperCase();
          if (elements.growthColorPills) {
            for (const pill of elements.growthColorPills.querySelectorAll(
              ".color-preset-pill",
            )) {
              pill.classList.toggle(
                "is-active",
                pill.dataset.color.toLowerCase() === color.toLowerCase(),
              );
            }
          }
        }
        if (elements.growthBrushPattern) {
          const select = elements.growthBrushPattern;
          if (!select.options.length) {
            for (const { value, label } of BRUSH_PATTERNS) select.add(new Option(label, value));
          }
          select.value = model.parameters?.brushPattern || "soft";
        }
        if (elements.growthPatternScaleOptions)
          elements.growthPatternScaleOptions.hidden = !hasPatternScale(model.parameters?.brushPattern);
        if (elements.growthPatternScale)
          elements.growthPatternScale.value = String(model.parameters?.patternScale ?? 4);
        if (elements.growthFreezeOptions) {
          elements.growthFreezeOptions.hidden =
            currentMode !== "freeze" && currentMode !== "thaw";
          if (elements.growthOutlineSelect) {
            elements.growthOutlineSelect.value =
              model.parameters?.barrierOutline || "auto";
          }
          const lockMode = model.parameters?.barrierLock || "mask";
          if (elements.growthFreezeLockMask) {
            elements.growthFreezeLockMask.classList.toggle(
              "is-active",
              lockMode === "mask",
            );
            elements.growthFreezeLockMask.setAttribute(
              "aria-pressed",
              lockMode === "mask" ? "true" : "false",
            );
          }
          if (elements.growthFreezeLockDraw) {
            elements.growthFreezeLockDraw.classList.toggle(
              "is-active",
              lockMode === "draw",
            );
            elements.growthFreezeLockDraw.setAttribute(
              "aria-pressed",
              lockMode === "draw" ? "true" : "false",
            );
          }
        }
      }
    }
    elements.canvas.classList.toggle("is-growth", Boolean(model));
    if (!model) return;
    if (model.technicalInfo !== lastInfo) {
      renderModelTechnicalInfo(elements, model);
      lastInfo = model.technicalInfo;
    }
    const vitalityOutput = elements.parameterControls?.querySelector(
      "[data-vitality-status]",
    );
    if (vitalityOutput) {
      const state = String(model.vitalityStatus || "learning").replaceAll(
        "-",
        " ",
      );
      const label = `Monitoring · ${state}${model.vitalityDiagnosis ? ` · ${model.vitalityDiagnosis}` : ""}${model.parameters?.automaticRecovery ? "" : " · recovery off"}`;
      if (vitalityOutput.textContent !== label)
        vitalityOutput.textContent = label;
    }
    const stats = model.getStats();
    elements.growthStatus.textContent = model.lastError
      ? `${model.lastError} Use Restart to retry.`
      : model.state === "LOADING"
        ? "Loading pattern; retaining the current field…"
        : stats
          ? `${stats.size} × ${stats.size} · ${stats.steps} updates · click or drag to disturb`
          : "Initializing WebGL2 field…";
    elements.growthStatus.dataset.steps = String(stats?.steps || 0);
    elements.growthStatus.dataset.size = String(stats?.size || 0);
    elements.stepGrowth.disabled = busy || !model.ready;
    elements.disturbGrowth.disabled = busy || !model.ready;
    elements.restartGrowth.disabled = busy;
    if (elements.openGrowthGallery) {
      elements.openGrowthGallery.disabled = busy;
    }
  }

  async function act(operation, { pause = false, onError = setStatus } = {}) {
    const model = activeModel();
    if (!model || busy) return;
    busy = true;
    if (pause) setAnimation(false);
    update();
    try {
      await withExclusiveCompute(async () => {
        if (!disposed && activeModel() === model) await operation(model);
      });
      if (activeModel() === model) await render({ forceAnalysis: true });
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error));
    } finally {
      busy = false;
      update();
    }
  }

  let lastCoord = null;
  let pendingPausedRender = false;
  let rewindFrame = null;

  function holdRewind(timestamp) {
    rewindFrame = null;
    const model = activeModel();
    if (pointerId === null || model !== pointerModel || !model?.ready ||
        !model.isRewinding || model.parameters?.disturbanceMode !== "rewind") {
      pointerModel?.endRewind?.();
      return;
    }
    if (lastCoord) {
      model.queueDisturbance(lastCoord.gx, lastCoord.gy, Number(model.parameters?.brushRadius) || 16, "rewind", { timestamp });
      schedulePausedRender();
    }
    rewindFrame = requestAnimationFrame(holdRewind);
  }

  function schedulePausedRender() {
    if (pendingPausedRender) return;
    pendingPausedRender = true;
    requestAnimationFrame(async () => {
      pendingPausedRender = false;
      const model = activeModel();
      if (!model || (model.isClockRunning && Number(model.parameters?.growthSpeed) > 0)) return;
      try {
        await render({ forceAnalysis: true });
      } catch (_) {}
      if (model.hasActiveRipples) {
        schedulePausedRender();
      }
    });
  }

  function gridCoords(event, model) {
    return getGridCoords(
      event,
      model,
      elements.canvas.getBoundingClientRect(),
      elements.canvas,
    );
  }

  let isCentering = false;

  function updateCenterFromPointer(coords, model) {
    if (!coords) return;
    const cx = Math.max(-1, Math.min(1, (coords.nx - 0.5) * 2));
    const cy = Math.max(-1, Math.min(1, (coords.ny - 0.5) * 2));
    const roundX = Math.round(cx * 100) / 100;
    const roundY = Math.round(cy * 100) / 100;
    onParameterChange?.("geometryCenterX", roundX);
    onParameterChange?.("geometryCenterY", roundY);
    model.triggerRipple?.(coords.gx, coords.gy, 16);
    if (!model.isClockRunning) {
      schedulePausedRender();
    }
  }

  function handlePointerDown(event) {
    const model = activeModel();
    if (!model?.ready || event.button !== 0 || pointerId !== null) return;
    pointerModel = model;
    model.notePointerInteraction?.(true);
    pointerId = event.pointerId;
    try {
      elements.canvas.setPointerCapture(pointerId);
    } catch (_) {}
    if (event.shiftKey) {
      isCentering = true;
      const coords = gridCoords(event, model);
      if (coords) updateCenterFromPointer(coords, model);
      return;
    }
    const coords = gridCoords(event, model);
    if (!coords) return;
    lastCoord = coords;
    const radius = Number(model.parameters?.brushRadius) || 16;
    const mode = model.parameters?.disturbanceMode || "erase";
    const channelView = model.parameters?.channelView || "phenotype";
    const speed = Number(model.parameters?.growthSpeed) || 0;
    const isStandardView =
      channelView === "phenotype" || channelView === "xray";
    if (
      shouldSeedDormantBrush(mode) &&
      model.isClockRunning &&
      speed > 0 &&
      isStandardView &&
      typeof model.isDormant === "function" &&
      model.isDormant()
    ) {
      model.queueDisturbance(coords.gx, coords.gy, radius, "noise");
    }
    if (mode === "rewind") {
      model.beginRewind(performance.now());
      rewindFrame = requestAnimationFrame(holdRewind);
    }
    model.queueDisturbance(coords.gx, coords.gy, radius, mode);
    if (!model.isClockRunning) {
      schedulePausedRender();
    }
  }

  function handlePointerMove(event) {
    const model = activeModel();
    if (!model?.ready || pointerId !== event.pointerId || event.buttons !== 1)
      return;
    if (isCentering) {
      const coords = gridCoords(event, model);
      if (coords) updateCenterFromPointer(coords, model);
      return;
    }
    const coords = gridCoords(event, model);
    if (!coords) return;
    const radius = Number(model.parameters?.brushRadius) || 16;
    const mode = model.parameters?.disturbanceMode || "erase";
    if (lastCoord) {
      model.queueDisturbanceStroke(
        lastCoord.gx,
        lastCoord.gy,
        coords.gx,
        coords.gy,
        radius,
        mode,
        { timestamp: performance.now() },
      );
    } else {
      model.queueDisturbance(coords.gx, coords.gy, radius, mode);
    }
    lastCoord = coords;
    if (!model.isClockRunning) {
      schedulePausedRender();
    }
  }

  const release = (event) => {
    if (
      pointerId !== null &&
      (event?.pointerId === undefined || event.pointerId === pointerId)
    ) {
      try {
        if (elements.canvas.hasPointerCapture?.(pointerId)) {
          elements.canvas.releasePointerCapture(pointerId);
        }
      } catch (_) {}
      pointerModel?.notePointerInteraction?.(false);
      pointerModel?.endRewind?.();
      if (rewindFrame !== null) cancelAnimationFrame(rewindFrame);
      rewindFrame = null;
      pointerModel = null;
      pointerId = null;
      lastCoord = null;
      isCentering = false;
    }
  };

  function listen(target, type, callback) {
    if (!target) return;
    target.addEventListener(type, callback);
    listeners.push(() => target.removeEventListener(type, callback));
  }

  function photoStatus(message) {
    if (elements.growthPhotoStatus) elements.growthPhotoStatus.textContent = message;
  }

  async function applyGuidePhoto(image, revision, { preserveAnchor = false } = {}) {
    await act((model) => {
      // The compute queue may have been occupied when this image finished loading.
      if (revision !== photoRevision) return;
      const anchor = model.parameters.photoAnchor;
      model.setGuidePhoto(image);
      if (preserveAnchor && anchor > 0) model.onParameterChange("photoAnchor", anchor);
      onParameterChange?.("photoAnchor", model.parameters.photoAnchor);
      photoStatus("Photo Guide active. Adjust Anchor and Contour Flow, or press CLOCK to grow.");
    }, { onError: photoStatus });
  }

  async function loadGuidePhoto(file) {
    const model = activeModel();
    if (!file || !model?.ready || busy || disposed) return;
    const revision = ++photoRevision;
    photoRequest?.abort();
    photoRequest = null;
    photoLoading = true;
    update();
    let decoded = null;
    let objectUrl = null;
    try {
      if (!["image/png", "image/jpeg", "image/webp"].includes(file.type))
        throw new Error("Choose a PNG, JPG, or WebP image.");
      if (file.size > 20 * 1024 * 1024) throw new Error("Choose an image smaller than 20 MB.");
      photoStatus("Loading photo…");
      if (typeof createImageBitmap === "function") {
        decoded = await createImageBitmap(file);
      } else {
        objectUrl = URL.createObjectURL(file);
        decoded = new Image();
        decoded.src = objectUrl;
        await decoded.decode();
      }
      if (revision !== photoRevision || activeModel() !== model || disposed) return;
      await applyGuidePhoto(decoded, revision);
    } catch (error) {
      if (revision === photoRevision && !disposed)
        photoStatus(error instanceof Error ? error.message : String(error));
    } finally {
      decoded?.close?.();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      if (revision === photoRevision && !disposed) {
        photoLoading = false;
        if (elements.growthPhotoUpload) elements.growthPhotoUpload.value = "";
        update();
      }
    }
  }

  async function useCommonsPhoto(result) {
    const model = activeModel();
    if (!model?.ready || busy || disposed) return;
    const revision = ++photoRevision;
    photoRequest?.abort();
    const request = new AbortController();
    photoRequest = request;
    photoLoading = true;
    photoStatus(`Loading ${result.title} from Wikimedia Commons…`);
    update();
    let image = null;
    let resolvedUrl = null;
    try {
      try {
        resolvedUrl = await resolveFullResImageUrl(result, { signal: request.signal });
        image = await loadRemoteGuideImage(resolvedUrl, request.signal);
      } catch (error) {
        if (request.signal.aborted || error?.name === "AbortError") throw error;
        if (!result.thumbnailUrl || result.thumbnailUrl === resolvedUrl) throw error;
        image = await loadRemoteGuideImage(result.thumbnailUrl, request.signal);
      }
      if (request.signal.aborted || revision !== photoRevision || activeModel() !== model || disposed) return;
      await applyGuidePhoto(image, revision, { preserveAnchor: true });
    } catch (error) {
      if (revision === photoRevision && !disposed && !request.signal.aborted)
        photoStatus(error instanceof Error ? error.message : String(error));
    } finally {
      if (image) image.src = "";
      if (revision === photoRevision && !disposed) {
        photoRequest = null;
        photoLoading = false;
        update();
      }
    }
  }

  function commonsStatus(message) {
    if (elements.photoGuideCommonsStatus) elements.photoGuideCommonsStatus.textContent = message;
  }

  function renderCommonsResults() {
    const container = elements.photoGuideCommonsResults;
    if (!container) return;
    container.replaceChildren();
    const filter = elements.photoGuideCommonsLicense?.value || "reusable";
    const results = commonsResults.filter((result) => {
      const group = licenseGroup(result.license);
      return filter === "all" || (filter === "reusable" ? group !== "other" : group === filter);
    });
    for (const result of results) {
      const card = document.createElement("article");
      card.className = "photo-guide-commons-card";
      const thumbnail = new Image();
      thumbnail.crossOrigin = "anonymous";
      thumbnail.referrerPolicy = "no-referrer";
      thumbnail.alt = result.title;
      thumbnail.loading = "lazy";
      thumbnail.src = result.thumbnailUrl;
      const body = document.createElement("div");
      body.className = "photo-guide-commons-card__body";
      const title = document.createElement("span");
      title.className = "photo-guide-commons-card__title";
      title.textContent = title.title = result.title;
      const license = document.createElement("span");
      license.className = "photo-guide-commons-card__license";
      license.textContent = result.license;
      const actions = document.createElement("div");
      actions.className = "photo-guide-commons-card__actions";
      const use = document.createElement("button");
      use.type = "button";
      use.className = "mini-button";
      use.textContent = "Use";
      use.addEventListener("click", () => void useCommonsPhoto(result));
      const source = document.createElement("a");
      source.textContent = "Source";
      source.href = result.descriptionUrl || `https://commons.wikimedia.org/wiki/${encodeURIComponent(result.pageTitle)}`;
      source.target = "_blank";
      source.rel = "noopener noreferrer";
      actions.append(use, source);
      body.append(title, license, actions);
      card.append(thumbnail, body);
      container.append(card);
    }
    commonsStatus(results.length ? `${results.length} results · check each source and license.` : "No matching results. Try another query or license filter.");
    update();
  }

  async function searchGuideCommons() {
    commonsSearchRequest?.abort();
    commonsSearchRequest = null;
    const query = elements.photoGuideCommonsInput?.value.trim();
    if (!query || disposed) {
      commonsStatus("Enter search terms.");
      elements.photoGuideCommonsForm?.removeAttribute("aria-busy");
      return;
    }
    const request = new AbortController();
    commonsSearchRequest = request;
    elements.photoGuideCommonsForm?.setAttribute("aria-busy", "true");
    commonsStatus("Searching Wikimedia Commons…");
    try {
      const results = await searchCommons(query, { limit: 12, signal: request.signal });
      if (request !== commonsSearchRequest || disposed) return;
      commonsResults = results;
      renderCommonsResults();
    } catch (error) {
      if (request !== commonsSearchRequest || disposed || request.signal.aborted) return;
      commonsResults = [];
      elements.photoGuideCommonsResults?.replaceChildren();
      commonsStatus(`Search failed: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      if (request === commonsSearchRequest && !disposed) {
        commonsSearchRequest = null;
        elements.photoGuideCommonsForm?.removeAttribute("aria-busy");
      }
    }
  }

  listen(elements.photoGuideCommonsForm, "submit", (event) => {
    event.preventDefault();
    void searchGuideCommons();
  });
  listen(elements.photoGuideCommonsQueries, "click", (event) => {
    const query = event.target.closest("button[data-photo-guide-query]")?.dataset.photoGuideQuery;
    if (!query) return;
    elements.photoGuideCommonsInput.value = query;
    void searchGuideCommons();
  });
  listen(elements.photoGuideCommonsLicense, "change", () => {
    if (!commonsSearchRequest) renderCommonsResults();
  });

  listen(elements.growthPhotoUpload, "change", () => loadGuidePhoto(elements.growthPhotoUpload.files?.[0]));
  listen(elements.growthPhotoReseed, "click", () => act((model) => {
    model.seedGuidePhoto();
    photoStatus("Photo re-seeded. The guide and contour flow are active.");
  }));
  listen(elements.growthPhotoClear, "click", () => {
    photoRevision++;
    photoRequest?.abort();
    photoRequest = null;
    photoLoading = false;
    void act((model) => {
      model.clearGuidePhoto();
      onParameterChange?.("photoAnchor", 0);
      photoStatus("Photo cleared. Growth continues freely.");
    });
  });
  for (const type of ["dragenter", "dragover"]) listen(elements.growthPhotoDrop, type, (event) => {
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    elements.growthPhotoDrop.classList.add("is-dragging");
  });
  for (const type of ["dragleave", "drop"]) listen(elements.growthPhotoDrop, type, (event) => {
    event.preventDefault();
    elements.growthPhotoDrop.classList.remove("is-dragging");
    if (type === "drop") void loadGuidePhoto(event.dataTransfer?.files?.[0]);
  });

  listen(elements.stepGrowth, "click", () =>
    act((model) => model.step(), { pause: true }),
  );
  listen(elements.restartGrowth, "click", () =>
    act((model) => model.restart()),
  );
  listen(elements.disturbGrowth, "click", () => {
    const model = activeModel();
    if (!model?.ready) return;
    const center = Math.floor(model.simulationSize / 2);
    const radius = Number(model.parameters?.brushRadius) || 16;
    const mode = model.parameters?.disturbanceMode || "erase";
    const channelView = model.parameters?.channelView || "phenotype";
    const speed = Number(model.parameters?.growthSpeed) || 0;
    const isStandardView =
      channelView === "phenotype" || channelView === "xray";
    if (
      shouldSeedDormantBrush(mode) &&
      model.isClockRunning &&
      speed > 0 &&
      isStandardView &&
      typeof model.isDormant === "function" &&
      model.isDormant()
    ) {
      model.queueDisturbance(center, center, radius, "noise");
    }
    model.queueDisturbance(center, center, radius, mode);
    if (!model.isClockRunning) {
      schedulePausedRender();
    }
  });

  function openGallery({ onSelect, getActivePatternId } = {}) {
    customSelectHandler = onSelect || null;
    customActivePatternResolver = getActivePatternId || null;
    updateTabCounts();
    renderGalleryGrid();
    renderRecents();
    elements.growthGalleryDialog?.showModal();
    elements.growthGallerySearch?.focus();
  }

  // Gallery events
  if (elements.openGrowthGallery && elements.growthGalleryDialog) {
    updateTabCounts();
    listen(elements.openGrowthGallery, "click", () => {
      openGallery();
    });

    listen(elements.growthGalleryDialog, "close", () => {
      customSelectHandler = null;
      customActivePatternResolver = null;
    });

    listen(elements.closeGrowthGallery, "click", () => {
      elements.growthGalleryDialog.close();
    });

    listen(elements.growthGalleryDialog, "click", (event) => {
      if (event.target === elements.growthGalleryDialog) {
        elements.growthGalleryDialog.close();
      }
    });

    listen(elements.growthGallerySearch, "input", (event) => {
      searchQuery = event.target.value;
      renderGalleryGrid();
    });

    if (elements.growthGalleryTabs) {
      listen(elements.growthGalleryTabs, "click", (event) => {
        const tab = event.target.closest(".growth-gallery__tab");
        if (!tab || !tab.dataset.filter) return;
        currentTab = tab.dataset.filter;
        elements.growthGalleryTabs
          .querySelectorAll(".growth-gallery__tab")
          .forEach((t) => t.classList.toggle("is-active", t === tab));
        renderGalleryGrid();
      });
    }
  }

  if (elements.growthBrushBtns) {
    for (const btn of elements.growthBrushBtns) {
      listen(btn, "click", () => {
        const model = activeModel();
        if (!model) return;
        const brushMode = btn.dataset.brush;
        if (!brushMode) return;
        onParameterChange?.("disturbanceMode", brushMode);
        schedulePausedRender();
        update();
      });
    }
  }

  if (elements.growthBrushRadius) {
    listen(elements.growthBrushRadius, "input", (e) => {
      const val = Number(e.target.value);
      if (elements.growthBrushRadiusVal) {
        elements.growthBrushRadiusVal.textContent = `${val}px`;
      }
      onParameterChange?.("brushRadius", val);
    });
  }

  listen(elements.growthBrushMode, "change", (event) => {
    if (!activeModel()) return;
    onParameterChange?.("disturbanceMode", event.target.value);
    schedulePausedRender();
    update();
  });

  listen(elements.growthBrushPattern, "change", (event) => {
    if (!activeModel()) return;
    onParameterChange?.("brushPattern", event.target.value);
    update();
  });
  listen(elements.growthPatternScale, "input", (event) => {
    if (!activeModel()) return;
    onParameterChange?.("patternScale", Number(event.target.value));
  });

  if (elements.growthColorPicker) {
    listen(elements.growthColorPicker, "input", (e) => {
      const hex = e.target.value;
      if (elements.growthColorHex)
        elements.growthColorHex.value = hex.toUpperCase();
      onParameterChange?.("dyeColor", hex);
      update();
    });
  }

  if (elements.growthColorHex) {
    listen(elements.growthColorHex, "change", (e) => {
      let val = e.target.value.trim();
      if (!val.startsWith("#")) val = "#" + val;
      if (/^#[0-9A-Fa-f]{6}$/.test(val)) {
        if (elements.growthColorPicker) elements.growthColorPicker.value = val;
        onParameterChange?.("dyeColor", val);
        update();
      } else {
        const current = activeModel()?.parameters?.dyeColor || "#00f0ff";
        e.target.value = current.toUpperCase();
      }
    });
  }

  if (elements.growthColorPills) {
    listen(elements.growthColorPills, "click", (e) => {
      const pill = e.target.closest(".color-preset-pill");
      if (!pill || !pill.dataset.color) return;
      const color = pill.dataset.color;
      if (elements.growthColorPicker) elements.growthColorPicker.value = color;
      if (elements.growthColorHex)
        elements.growthColorHex.value = color.toUpperCase();
      onParameterChange?.("dyeColor", color);
      update();
    });
  }

  if (elements.growthFreezeLockMask) {
    listen(elements.growthFreezeLockMask, "click", () => {
      onParameterChange?.("barrierLock", "mask");
      schedulePausedRender();
      update();
    });
  }

  if (elements.growthFreezeLockDraw) {
    listen(elements.growthFreezeLockDraw, "click", () => {
      onParameterChange?.("barrierLock", "draw");
      schedulePausedRender();
      update();
    });
  }

  if (elements.growthOutlineSelect) {
    listen(elements.growthOutlineSelect, "change", (e) => {
      onParameterChange?.("barrierOutline", e.target.value);
      schedulePausedRender();
      update();
    });
  }

  let canvasFocused = false;

  function isTypingTarget(target) {
    return (
      target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement ||
      target?.isContentEditable
    );
  }

  function clearBarriersAction() {
    const model = activeModel();
    if (!model?.ready) return;
    model.clearBarrier();
    if (elements.growthClearBarrierBtn) {
      elements.growthClearBarrierBtn.classList.add("is-active");
      setTimeout(() => {
        elements.growthClearBarrierBtn?.classList.remove("is-active");
      }, 180);
    }
    schedulePausedRender();
  }

  if (elements.growthClearBarrierBtn) {
    listen(elements.growthClearBarrierBtn, "click", clearBarriersAction);
  }

  listen(document, "pointerdown", (event) => {
    const isCanvas =
      elements.canvas &&
      (elements.canvas === event.target ||
        elements.canvas.contains(event.target));
    const isToolbar =
      elements.growthCanvasTools &&
      elements.growthCanvasTools.contains(event.target);
    if (isCanvas) {
      canvasFocused = true;
    } else if (!isToolbar) {
      canvasFocused = false;
    }
  });

  listen(window, "keydown", (event) => {
    if (!canvasFocused) return;
    if (isTypingTarget(event.target)) return;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "c" || event.key === "C") {
      event.preventDefault();
      clearBarriersAction();
    }
  });

  function onAudioFrame(levels, timestamp, parameters, enabled = true) {
    const model = getModel();
    if (model?.id === "neural-growth")
      model.onAudioFrame?.(
        levels,
        timestamp,
        parameters,
        enabled && getView() === "lab",
        rhythmController.lastBeat,
      );
  }

  if (elements.openGrowthDebug) listen(elements.openGrowthDebug, "click", () => {
    if (!activeModel()) return;
    elements.growthAudioDebug.open = true;
    elements.growthDebugDock.scrollIntoView({ block: "start", behavior: "instant" });
    audioDebug.update();
  });

  listen(document, "keydown", (e) => {
    if (e.key === "Shift" && canvasFocused && elements.canvas) {
      elements.canvas.style.cursor = "crosshair";
    }
  });
  listen(document, "keyup", (e) => {
    if (e.key === "Shift" && elements.canvas) {
      elements.canvas.style.cursor = "";
    }
  });
  listen(elements.canvas, "dblclick", (event) => {
    const model = activeModel();
    if (!model?.ready) return;
    if (event.shiftKey) {
      onParameterChange?.("geometryCenterX", 0);
      onParameterChange?.("geometryCenterY", 0);
      const mid = Math.floor(model.simulationSize / 2);
      model.triggerRipple?.(mid, mid, 24);
      if (!model.isClockRunning) {
        schedulePausedRender();
      }
    }
  });

  listen(elements.canvas, "pointerdown", handlePointerDown);
  listen(elements.canvas, "pointermove", handlePointerMove);
  listen(elements.canvas, "pointerup", release);
  listen(elements.canvas, "pointercancel", release);
  listen(elements.canvas, "lostpointercapture", release);
  listen(window, "blur", () => release());
  listen(document, "visibilitychange", () => { if (document.hidden) release(); });
  return {
    update,
    schedulePausedRender,
    onAudioFrame,
    openGallery,
    dispose: () => {
      release();
      disposed = true;
      photoRevision++;
      photoRequest?.abort();
      commonsSearchRequest?.abort();
      vitalityHud.dispose();
      audioDebug.dispose();
      listeners.forEach((remove) => remove());
    },
  };
}
