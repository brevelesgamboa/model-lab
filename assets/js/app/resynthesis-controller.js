import { decodeLocalImage, loadCorsImage } from "../core/image-source.js";
import {
  searchCommons,
  resolveFullResImageUrl,
} from "../core/commons-search.js";
import {
  PackLoader,
  pickLocalFolder,
} from "../models/neural-resynthesis/pack-loader.js";
const STUDIES = {
  geometry: "Geometry",
  "still-life": "Still Life",
  "fine-lines": "Fine Lines",
};
const PACK_CATALOG = [
  {
    id: "simian-lcm-dreamshaper-v7-vae-b1",
    file: "lcm-dreamshaper-v7.json",
    label: "VAE Round-Trip · SimianLuo (335 MB)",
    buttonLabel: "Download VAE Pack · 335 MB",
  },
  {
    id: "dreamshaper-8-lcm-int8-b2",
    file: "dreamshaper-8-lcm-b2.json",
    label: "Full Denoise · DreamShaper 8 LCM int8 (1.20 GB / +861 MB)",
    buttonLabel: "Download Full Denoise (int8) · +861 MB",
  },
];
const bytes = (n) => `${(Number(n || 0) / 1024 / 1024).toFixed(2)} MB`;
export function createResynthesisController({
  elements,
  getModel,
  getParameters,
  getView,
  isBusy = () => false,
  render,
  setStatus,
}) {
  const root = elements.resynthesisTools,
    by = (id) => root.querySelector(`#${id}`);
  const strip = elements.outputPanel.querySelector("#resynthesis-filmstrip");
  const loader = new PackLoader({ allowNetwork: true }),
    events = new AbortController();
  let disposed = false,
    active = false,
    mutatingWeights = false,
    weightRevision = 0,
    revision = 0,
    photoRequest,
    searchRequest,
    weightRequest;
  let pendingPhoto = false,
    model,
    renderHandle = null,
    record = null,
    frames = [];
  const listen = (target, type, fn) =>
    target.addEventListener(type, fn, { signal: events.signal });
  const isActive = () =>
    !disposed &&
    !isBusy() &&
    getModel()?.id === "neural-resynthesis" &&
    getView() === "lab";
  const say = (message) => {
    by("resynthesis-status").textContent = message;
  };
  function requestRender() {
    if (!isActive() || renderHandle !== null) return;
    renderHandle = requestAnimationFrame(() => {
      renderHandle = null;
      if (isActive()) render({ forceAnalysis: true });
    });
  }
  function filmstrip() {
    const history = model?.history || [];
    strip.hidden = !isActive() || !history.length;
    if (
      history.length !== frames.length ||
      history.some((frame, i) => frame !== frames[i])
    ) {
      frames = [...history];
      strip.replaceChildren();
      history.forEach((frame, index) => {
        const button = document.createElement("button");
        button.type = "button";
        button.setAttribute("aria-label", `Inspect pass ${index + 1}`);
        button.dataset.pass = String(index);
        const thumb = document.createElement("canvas");
        thumb.width = 114;
        thumb.height = 86;
        const ctx = thumb.getContext("2d");
        ctx.fillStyle = "#0d1117";
        ctx.fillRect(0, 0, 114, 86);
        const scale = Math.min(114 / frame.width, 86 / frame.height);
        ctx.drawImage(
          frame,
          (114 - frame.width * scale) / 2,
          (86 - frame.height * scale) / 2,
          frame.width * scale,
          frame.height * scale,
        );
        button.append(thumb, document.createTextNode(`Pass ${index + 1}`));
        button.addEventListener("click", () => {
          if (!isActive()) return;
          model.pause();
          model.selectPass(index);
          requestRender();
        });
        strip.append(button);
      });
    }
    for (const button of strip.children)
      button.setAttribute(
        "aria-pressed",
        String(Number(button.dataset.pass) === model.selectedPass),
      );
  }
  function update() {
    const next = isActive(),
      wasActive = active;
    active = next;
    root.hidden = getModel()?.id !== "neural-resynthesis";
    if (active) {
      model = getModel();
      model.onStateChange = () => {
        if (isActive()) {
          update();
          requestRender();
        }
      };
      const state = model.getState();
      root.querySelector(".resynthesis-badge").textContent =
        state.processingLabel;
      by("resynthesis-mode-help").textContent =
        model.parameters.processingMode === "shader-baseline"
          ? "Shader Baseline uses the percentage resolution control."
          : model.parameters.processingMode === "full-denoise"
            ? "Full Denoise fits and pads to 512 × 512, runs DreamShaper 8 LCM int8 UNet with SimianLuo VAE Option A, then restores aspect ratio. Baseline priors (Balanced–Cool) map to Neutral embedding."
            : "Neural processing fits and pads to 512 × 512, then restores the working aspect ratio. Prior embeddings apply in Full Denoise mode; VAE Round-Trip does not use a prior.";
      for (const input of document.querySelectorAll(
        '[data-parameter="modelResolution"] input, [data-parameter="modelResolution"] button',
      ))
        input.disabled = model.parameters.processingMode !== "shader-baseline";
      for (const key of ["strength", "steps", "seedMode", "seed"])
        for (const input of document.querySelectorAll(
          `[data-parameter="${key}"] input, [data-parameter="${key}"] select, [data-parameter="${key}"] button`,
        ))
          input.disabled = model.parameters.processingMode !== "full-denoise";
      const modeSelect = document.querySelector(
        'select[aria-label="Processing Mode"]',
      );
      if (modeSelect)
        modeSelect.querySelector('option[value="full-denoise"]').disabled = !(
          record?.executionReady && record.profiles?.includes("full_denoise")
        );
      const catalogEntry = selectedCatalogEntry();
      const downloadButton = by("resynthesis-weight-download");
      if (downloadButton)
        downloadButton.textContent = catalogEntry.buttonLabel;
      if (!pendingPhoto)
        say(
          state.error ||
            `${model.sourceName || "Choose an image"} · ${state.completedPasses}/${state.totalPasses} passes · ${state.width} × ${state.height}${state.isPaused ? " · Paused" : state.isRunning ? " · Processing" : ""}${state.settingsChanged ? " · Settings changed; run to apply" : ""}${state.fallbackReason ? ` · Shader fallback: ${state.fallbackReason}` : ""}${state.progress?.phase && state.isRunning ? ` · ${state.progress.phase}` : ""}`,
        );
      by("resynthesis-run").disabled =
        pendingPhoto || mutatingWeights || !model.sourceImage;
      by("resynthesis-pause").disabled = !model.isRunning;
      by("resynthesis-pause").textContent = model.isPaused ? "Resume" : "Pause";
      by("resynthesis-reset").disabled = pendingPhoto || !model.sourceImage;
      if (!wasActive && !mutatingWeights) void refreshWeights();
      if (!model.sourceImage && !pendingPhoto && !mutatingWeights)
        void loadStudy("geometry");
    } else if (wasActive) {
      revision++;
      photoRequest?.abort();
      searchRequest?.abort();
      weightRequest?.abort();
      pendingPhoto = false;
      model?.pause();
      if (renderHandle !== null) cancelAnimationFrame(renderHandle);
      renderHandle = null;
    }
    filmstrip();
  }
  function explain(message) {
    by("resynthesis-explanation").textContent = message;
    by("resynthesis-explanation").hidden = !message;
  }
  async function loadSource(load, name, { attribution = "" } = {}) {
    if (!isActive() || mutatingWeights) return;
    const target = model,
      token = ++revision;
    photoRequest?.abort();
    photoRequest = new AbortController();
    const signal = photoRequest.signal;
    pendingPhoto = true;
    say("Loading image…");
    update();
    let resource;
    try {
      resource = await load(signal);
      if (
        !isActive() ||
        getModel() !== target ||
        token !== revision ||
        signal.aborted
      )
        return;
      target.setSource(resource.image, name);
      by("resynthesis-attribution").replaceChildren(attribution);
      pendingPhoto = false;
      void target.start(getParameters());
      requestRender();
    } catch (error) {
      if (token === revision && !signal.aborted && isActive()) {
        pendingPhoto = false;
        say(error.message);
        setStatus("Image could not be loaded");
      }
    } finally {
      resource?.close?.();
      if (token === revision) {
        pendingPhoto = false;
        by("resynthesis-image").value = "";
      }
    }
  }
  function loadStudy(id) {
    if (!STUDIES[id]) return;
    return loadSource(
      async (signal) => {
        const image = await loadCorsImage(
          new URL(`../../studies/neural-resynthesis/${id}.svg`, import.meta.url)
            .href,
          signal,
        );
        return {
          image,
          close() {
            image.src = "";
          },
        };
      },
      `${STUDIES[id]} study`,
      { attribution: "Original gl-bench procedural study · MIT" },
    );
  }
  async function search(query) {
    searchRequest?.abort();
    const request = (searchRequest = new AbortController());
    by("resynthesis-commons-status").textContent =
      "Searching Wikimedia Commons…";
    try {
      const results = await searchCommons(query, {
        limit: 8,
        signal: request.signal,
      });
      if (request !== searchRequest || request.signal.aborted || !isActive())
        return;
      const container = by("resynthesis-commons-results");
      container.replaceChildren();
      for (const result of results) {
        const card = document.createElement("article");
        card.className = "resynthesis-commons-card";
        const image = new Image();
        image.crossOrigin = "anonymous";
        image.referrerPolicy = "no-referrer";
        image.src = result.thumbnailUrl;
        image.alt = result.title;
        image.loading = "lazy";
        const description = document.createElement("p");
        description.textContent = `${result.title} · ${result.license}`;
        const use = document.createElement("button");
        use.type = "button";
        use.className = "mini-button";
        use.textContent = "Use image";
        use.disabled = mutatingWeights;
        use.addEventListener("click", () => {
          const source = document.createElement("a");
          source.href = result.descriptionUrl;
          source.target = "_blank";
          source.rel = "noopener noreferrer";
          source.textContent = `${result.title} · ${result.artist} · ${result.license} ↗`;
          void loadSource(
            async (signal) => {
              let decoded;
              try {
                decoded = await loadCorsImage(
                  await resolveFullResImageUrl(result, { signal }),
                  signal,
                );
              } catch (error) {
                if (signal.aborted) throw error;
                decoded = await loadCorsImage(result.thumbnailUrl, signal);
              }
              return {
                image: decoded,
                close() {
                  decoded.src = "";
                },
              };
            },
            result.title,
            { attribution: source },
          );
        });
        const source = document.createElement("a");
        source.href = result.descriptionUrl;
        source.target = "_blank";
        source.rel = "noopener noreferrer";
        source.textContent = "Source / license ↗";
        card.append(
          image,
          description,
          use,
          document.createTextNode(" "),
          source,
        );
        container.append(card);
      }
      by("resynthesis-commons-status").textContent = results.length
        ? `${results.length} results. Review each source and license before use.`
        : "No results. Try another preset.";
    } catch (error) {
      if (!request.signal.aborted && isActive())
        by("resynthesis-commons-status").textContent =
          `Search failed: ${error.message}`;
    }
  }
  function showProvenance(manifest) {
    const detail = by("resynthesis-weight-provenance");
    detail.replaceChildren();
    if (!manifest) return;
    const text = document.createElement("p");
    const provenance = manifest.provenance || {};
    text.textContent = [
      provenance.converter,
      provenance.repositoryLicenseBadge
        ? `Repository badge: ${provenance.repositoryLicenseBadge}`
        : "",
      ...(provenance.upstreamAncestry || []),
      provenance.restrictions,
    ]
      .filter(Boolean)
      .join(" · ");
    detail.append(text);
    for (const artifact of (manifest.artifacts || []).flatMap((entry) => [
      entry,
      ...(entry.externalData || []),
    ])) {
      const source = artifact.source;
      if (!source?.commitSHA) continue;
      const line = document.createElement("p");
      line.textContent = `${artifact.id || artifact.path}: ${source.repository}@${source.commitSHA} / ${source.repoPath} · ${source.bytes} bytes · SHA-256 ${source.sha256}`;
      detail.append(line);
    }
    for (const notice of provenance.notices || []) {
      const link = document.createElement("a");
      try {
        if (new URL(notice.url).protocol !== "https:") continue;
      } catch {
        continue;
      }
      link.href = notice.url;
      link.textContent = `${notice.label} ↗`;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      const line = document.createElement("p");
      line.append(link);
      detail.append(line);
    }
  }
  function selectedCatalogEntry() {
    const select = by("resynthesis-catalog-select");
    return (
      PACK_CATALOG.find((entry) => entry.id === select?.value) ||
      PACK_CATALOG[0]
    );
  }
  function describeWeights() {
    by("resynthesis-weight-badge").textContent = record
      ? `· ${record.verified ? "Integrity checked" : "Unverified metadata"}`
      : "· Not loaded";
    const profileLabel = record?.profiles?.includes("full_denoise")
      ? "Supports VAE Round-Trip and Full Denoise."
      : "Supports VAE Round-Trip.";
    by("resynthesis-weight-status").textContent = record
      ? `${record.manifest.label} · ${bytes(record.bytes)} · ${record.storage}. ${record.executionReady ? `Integrity ready; ${profileLabel} Tensor contracts and strict WebGPU support are checked on Run.` : "Legacy or incomplete pack: neural execution is disabled until revalidated as version 2."}`
      : "No neural weights are bundled or downloaded automatically.";
    if (record) showProvenance(record.manifest);
    else void showCatalog();
  }
  async function showCatalog() {
    const token = weightRevision;
    const entry = selectedCatalogEntry();
    try {
      const response = await fetch(
        new URL(
          `../models/neural-resynthesis/packs/${entry.file}`,
          import.meta.url,
        ),
      );
      if (response.ok) {
        const manifest = await response.json();
        if (!disposed && token === weightRevision && !record)
          showProvenance(manifest);
      }
    } catch {
      /* The baseline remains usable when optional catalog metadata is unavailable. */
    }
  }
  async function refreshWeights() {
    const token = ++weightRevision,
      target = getModel();
    try {
      const records = await loader.list();
      if (
        disposed ||
        token !== weightRevision ||
        !isActive() ||
        getModel() !== target
      )
        return;
      record =
        records.find((entry) => entry.id === record?.id) ||
        records.find((entry) => entry.executionReady) ||
        records[0] ||
        null;
      if (!disposed) {
        const select = by("resynthesis-pack-select");
        select.replaceChildren();
        for (const entry of records) {
          const option = document.createElement("option");
          option.value = entry.id;
          option.textContent = `${entry.manifest.label}${entry.executionReady ? "" : " (revalidate)"}`;
          select.append(option);
        }
        select.hidden = !records.length;
        if (record) select.value = record.id;
        model?.setWeightPack(record);
        describeWeights();
      }
    } catch (error) {
      if (!disposed)
        by("resynthesis-weight-status").textContent = error.message;
    }
  }
  function weightBusy(busy) {
    mutatingWeights = busy;
    if (busy) weightRevision++;
    for (const control of root.querySelectorAll(
      "[data-resynthesis-study], #resynthesis-image, .resynthesis-commons-card button",
    ))
      control.disabled = busy;
    by("resynthesis-folder").disabled = busy;
    by("resynthesis-weight-download").disabled = busy;
    by("resynthesis-pack-select").disabled = busy;
    const catalogSelect = by("resynthesis-catalog-select");
    if (catalogSelect) catalogSelect.disabled = busy;
    by("resynthesis-weight-cancel").disabled = !busy || !weightRequest;
    by("resynthesis-weight-clear").disabled = busy;
    if (!disposed) update();
  }
  async function quiesceProcessing() {
    revision++;
    photoRequest?.abort();
    pendingPhoto = false;
    model?.cancel();
    await model?.waitForIdle();
  }
  async function importFiles(files) {
    if (!files?.length || weightRequest || mutatingWeights || !isActive())
      return;
    const request = (weightRequest = new AbortController());
    weightBusy(true);
    const progress = by("resynthesis-weight-progress");
    progress.hidden = false;
    progress.value = 0;
    try {
      await quiesceProcessing();
      record = await loader.importFolder(files, {
        signal: request.signal,
        onProgress(event) {
          if (!isActive() || request.signal.aborted) return;
          if (event.totalBytes) {
            progress.max = event.totalBytes;
            progress.value = event.loadedBytes;
          } else progress.removeAttribute("value");
          by("resynthesis-weight-status").textContent =
            `${event.artifact || "Pack"} · ${bytes(event.loadedBytes)}${event.totalBytes ? ` / ${bytes(event.totalBytes)}` : ""}`;
        },
      });
      if (isActive() && !request.signal.aborted) await refreshWeights();
    } catch (error) {
      if (isActive())
        by("resynthesis-weight-status").textContent =
          error.name === "AbortError"
            ? "Weight loading cancelled. Previous committed packs are preserved."
            : error.message;
    } finally {
      if (weightRequest === request) weightRequest = null;
      weightBusy(false);
      progress.hidden = true;
      by("resynthesis-folder-files").value = "";
    }
  }
  listen(by("resynthesis-folder"), "click", async () => {
    if (!isActive() || weightRequest || mutatingWeights) return;
    if (typeof globalThis.showDirectoryPicker !== "function") {
      by("resynthesis-folder-files").click();
      return;
    }
    try {
      await importFiles(await pickLocalFolder());
    } catch (error) {
      if (error.name !== "AbortError") by("resynthesis-folder-files").click();
    }
  });
  listen(by("resynthesis-folder-files"), "change", (event) => {
    void importFiles(Array.from(event.target.files || []));
  });
  listen(by("resynthesis-weight-cancel"), "click", () =>
    weightRequest?.abort(),
  );
  listen(by("resynthesis-weight-clear"), "click", async () => {
    if (!isActive() || weightRequest || mutatingWeights) return;
    weightBusy(true);
    try {
      await quiesceProcessing();
      await loader.clear();
      model?.setWeightPack(null);
      record = null;
      await refreshWeights();
    } catch (error) {
      by("resynthesis-weight-status").textContent = error.message;
    } finally {
      weightBusy(false);
    }
  });
  listen(by("resynthesis-weights"), "toggle", () => {
    if (!isActive() || mutatingWeights || !by("resynthesis-weights").open)
      return;
    void refreshWeights();
  });
  listen(by("resynthesis-pack-select"), "change", async (event) => {
    if (!isActive() || mutatingWeights) return;
    const token = ++weightRevision;
    try {
      const selected = await loader.inspect(event.target.value);
      if (!isActive() || token !== weightRevision) return;
      record = selected;
      model.setWeightPack(record);
      describeWeights();
    } catch (error) {
      if (isActive() && token === weightRevision)
        by("resynthesis-weight-status").textContent = error.message;
    }
  });
  const catalogSelect = by("resynthesis-catalog-select");
  if (catalogSelect)
    listen(catalogSelect, "change", () => {
      if (!isActive() || mutatingWeights) return;
      const entry = selectedCatalogEntry();
      const downloadButton = by("resynthesis-weight-download");
      if (downloadButton) downloadButton.textContent = entry.buttonLabel;
      if (!record) void showCatalog();
    });
  listen(by("resynthesis-weight-download"), "click", async () => {
    if (!isActive() || weightRequest || mutatingWeights) return;
    const request = (weightRequest = new AbortController());
    const entry = selectedCatalogEntry();
    weightBusy(true);
    const progress = by("resynthesis-weight-progress");
    progress.hidden = false;
    progress.value = 0;
    try {
      await quiesceProcessing();
      const response = await fetch(
        new URL(
          `../models/neural-resynthesis/packs/${entry.file}`,
          import.meta.url,
        ),
        { signal: request.signal },
      );
      if (!response.ok)
        throw new Error(`Pack catalog: HTTP ${response.status}`);
      const manifest = await response.json();
      showProvenance(manifest);
      record = await loader.download(manifest, {
        signal: request.signal,
        onProgress(event) {
          if (!isActive() || request.signal.aborted) return;
          progress.max = event.totalBytes || 1;
          progress.value = event.loadedBytes || 0;
          by("resynthesis-weight-status").textContent =
            `${event.artifact || "Pack"} · ${bytes(event.loadedBytes)} / ${bytes(event.totalBytes)}`;
        },
      });
      if (isActive() && !request.signal.aborted) await refreshWeights();
    } catch (error) {
      if (isActive())
        by("resynthesis-weight-status").textContent =
          error.name === "AbortError"
            ? "Weight loading cancelled. Previous committed packs are preserved."
            : error.message;
    } finally {
      if (weightRequest === request) weightRequest = null;
      weightBusy(false);
      progress.hidden = true;
    }
  });
  for (const button of root.querySelectorAll("[data-resynthesis-study]"))
    listen(button, "click", () => {
      void loadStudy(button.dataset.resynthesisStudy);
    });
  for (const button of root.querySelectorAll("[data-resynthesis-query]"))
    listen(button, "click", () => {
      void search(button.dataset.resynthesisQuery);
    });
  listen(by("resynthesis-image"), "change", (event) => {
    const file = event.target.files?.[0];
    if (file)
      void loadSource(
        (signal) => decodeLocalImage(file, { signal }),
        file.name,
      );
  });
  listen(by("resynthesis-diagnostics"), "click", () => {
    if (!isActive()) return;
    const data = {
      capturedAt: new Date().toISOString(),
      browser: navigator.userAgent,
      ...model.getDiagnostics(),
    };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = "neural-resynthesis-diagnostics.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  listen(by("resynthesis-run"), "click", () => {
    if (isActive() && !mutatingWeights) {
      explain("");
      void model.start(getParameters());
    }
  });
  listen(by("resynthesis-pause"), "click", () => {
    if (isActive()) {
      if (model.isPaused) model.resume();
      else model.pause();
    }
  });
  listen(by("resynthesis-reset"), "click", () => {
    if (isActive()) model.reset();
  });
  return {
    update,
    explain,
    dispose() {
      disposed = true;
      revision++;
      events.abort();
      photoRequest?.abort();
      searchRequest?.abort();
      weightRequest?.abort();
      if (renderHandle !== null) cancelAnimationFrame(renderHandle);
    },
  };
}
