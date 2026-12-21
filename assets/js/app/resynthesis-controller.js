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
const bytes = (n) => `${(Number(n || 0) / 1024 / 1024).toFixed(2)} MB`;
export function createResynthesisController({
  elements,
  getModel,
  getParameters,
  getView,
  render,
  setStatus,
}) {
  const root = elements.resynthesisTools,
    by = (id) => root.querySelector(`#${id}`);
  const strip = elements.outputPanel.querySelector("#resynthesis-filmstrip");
  const loader = new PackLoader(),
    events = new AbortController();
  let disposed = false,
    active = false,
    revision = 0,
    photoRequest,
    searchRequest,
    weightRequest;
  let pendingPhoto = false,
    model,
    renderHandle = null,
    worker = null,
    record = null,
    frames = [];
  const listen = (target, type, fn) =>
    target.addEventListener(type, fn, { signal: events.signal });
  const isActive = () =>
    !disposed && getModel()?.id === "neural-resynthesis" && getView() === "lab";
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
      if (!pendingPhoto)
        say(
          state.error ||
            `${model.sourceName || "Choose an image"} · ${state.completedPasses}/${state.totalPasses} passes · ${state.width} × ${state.height}${state.isPaused ? " · Paused" : state.isRunning ? " · Processing" : ""}${state.settingsChanged ? " · Settings changed; run to apply" : ""}`,
        );
      by("resynthesis-run").disabled = pendingPhoto || !model.sourceImage;
      by("resynthesis-pause").disabled = !model.isRunning;
      by("resynthesis-pause").textContent = model.isPaused ? "Resume" : "Pause";
      by("resynthesis-reset").disabled = pendingPhoto || !model.sourceImage;
      if (!model.sourceImage && !pendingPhoto) void loadStudy("geometry");
    } else if (wasActive) {
      revision++;
      photoRequest?.abort();
      searchRequest?.abort();
      weightRequest?.abort();
      pendingPhoto = false;
      model?.pause();
      worker?.terminate();
      worker = null;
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
    if (!isActive()) return;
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
  function describeWeights() {
    by("resynthesis-weight-badge").textContent = record
      ? `· ${record.verified ? "Integrity checked" : "Unverified metadata"}`
      : "· Not loaded";
    by("resynthesis-weight-status").textContent = record
      ? `${record.manifest.label} · ${bytes(record.bytes)} · ${record.storage}. ${record.verified ? "Checksums match the supplied manifest." : "Missing trusted revision, sizes, or checksums."} Neural execution is not enabled in Milestone A.`
      : "No neural weights are bundled or downloaded automatically.";
  }
  async function refreshWeights() {
    try {
      record = await loader.inspect();
      if (!disposed) describeWeights();
    } catch (error) {
      if (!disposed)
        by("resynthesis-weight-status").textContent = error.message;
    }
  }
  function weightBusy(busy) {
    by("resynthesis-folder").disabled = busy;
    by("resynthesis-weight-cancel").disabled = !busy;
    by("resynthesis-weight-clear").disabled = busy;
  }
  async function importFiles(files) {
    if (!files?.length || weightRequest || !isActive()) return;
    const request = (weightRequest = new AbortController());
    weightBusy(true);
    const progress = by("resynthesis-weight-progress");
    progress.hidden = false;
    progress.value = 0;
    try {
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
      if (isActive() && !request.signal.aborted) describeWeights();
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
    if (!isActive() || weightRequest) return;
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
    if (weightRequest) return;
    weightBusy(true);
    try {
      for (const pack of await loader.list()) await loader.remove(pack.id);
      record = null;
      describeWeights();
    } catch (error) {
      by("resynthesis-weight-status").textContent = error.message;
    } finally {
      weightBusy(false);
    }
  });
  listen(by("resynthesis-weights"), "toggle", () => {
    if (!isActive() || !by("resynthesis-weights").open) return;
    void refreshWeights();
    if (!worker && typeof Worker === "function") {
      worker = new Worker(
        new URL(
          "../models/neural-resynthesis/neural.worker.js",
          import.meta.url,
        ),
        { type: "module" },
      );
      worker.postMessage({ type: "status", id: 1 });
      worker.onerror = () => {
        worker?.terminate();
        worker = null;
      };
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
  listen(by("resynthesis-run"), "click", () => {
    if (isActive()) {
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
      worker?.terminate();
      if (renderHandle !== null) cancelAnimationFrame(renderHandle);
    },
  };
}
