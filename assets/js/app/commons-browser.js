import { licenseGroup, searchCommons } from "../core/commons-search.js";

// Commons supplies absolute network URLs. Never pass other schemes to DOM sinks.
export function commonsHttpUrl(value) {
  if (
    typeof value !== "string" ||
    !value.trim() ||
    /[\u0000-\u001f\u007f]/.test(value)
  )
    return null;
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) &&
      !url.username &&
      !url.password
      ? url.href
      : null;
  } catch {
    return null;
  }
}

// Shared Commons browsing; each mode retains ownership of loading/using images.
export function createCommonsBrowser({
  form,
  input,
  license,
  queries,
  status,
  results,
  queryAttribute,
  cardClass,
  isActive = () => true,
  isLocked = () => false,
  isUseDisabled = isLocked,
  onUse,
  onUpdate = () => {},
}) {
  const events = new AbortController();
  let disposed = false,
    sequence = 0,
    request = null,
    items = [];
  const enabled = () => !disposed && isActive() && !isLocked();
  const say = (message) => {
    if (status) status.textContent = message;
  };
  const listen = (element, type, callback) =>
    element?.addEventListener(type, callback, { signal: events.signal });

  function cancel() {
    const searching = request !== null;
    sequence++;
    request?.abort();
    request = null;
    form?.removeAttribute("aria-busy");
    if (searching && !disposed) say("Search cancelled.");
  }
  function update() {
    if (!enabled()) cancel();
    for (const control of [
      input,
      license,
      form?.querySelector('[type="submit"]'),
      ...(queries?.querySelectorAll("button") || []),
    ])
      if (control) control.disabled = isLocked();
    for (const button of results?.querySelectorAll("button") || [])
      button.disabled = !enabled() || isUseDisabled();
  }
  function renderResults() {
    if (!results || !enabled()) return;
    results.replaceChildren();
    const filter = license?.value || "reusable";
    const filtered = items.filter((result) => {
      const group = licenseGroup(result.license);
      return (
        filter === "all" ||
        (filter === "reusable" ? group !== "other" : group === filter)
      );
    });
    for (const result of filtered) {
      const card = document.createElement("article");
      card.className = cardClass;
      const thumbnail = new Image();
      thumbnail.crossOrigin = "anonymous";
      thumbnail.referrerPolicy = "no-referrer";
      thumbnail.alt = result.title;
      thumbnail.loading = "lazy";
      thumbnail.src = result.thumbnailUrl;
      const body = document.createElement("div");
      body.className = `${cardClass}__body`;
      const title = document.createElement("span");
      title.className = `${cardClass}__title`;
      title.textContent = title.title = result.title;
      const licenseLabel = document.createElement("span");
      licenseLabel.className = `${cardClass}__license`;
      licenseLabel.textContent = result.license;
      const actions = document.createElement("div");
      actions.className = `${cardClass}__actions`;
      const use = document.createElement("button");
      use.type = "button";
      use.className = "mini-button";
      use.textContent = "Use";
      use.addEventListener("click", () => {
        if (enabled() && !isUseDisabled() && results.contains(use))
          void onUse(result);
      });
      const source = document.createElement("a");
      source.textContent = "Source";
      source.href =
        result.descriptionUrl ||
        `https://commons.wikimedia.org/wiki/${encodeURIComponent(result.pageTitle)}`;
      source.target = "_blank";
      source.rel = "noopener noreferrer";
      actions.append(use, source);
      body.append(title, licenseLabel, actions);
      card.append(thumbnail, body);
      results.append(card);
    }
    say(
      filtered.length
        ? `${filtered.length} results · check each source and license.`
        : "No matching results. Try another query or license filter.",
    );
    update();
    onUpdate();
  }
  async function search() {
    if (!enabled()) return;
    cancel();
    const query = input?.value.trim();
    if (!query) {
      say("Enter search terms.");
      return;
    }
    const token = sequence;
    const current = new AbortController();
    request = current;
    form?.setAttribute("aria-busy", "true");
    say("Searching Wikimedia Commons…");
    try {
      const found = await searchCommons(query, {
        limit: 12,
        signal: current.signal,
      });
      if (!enabled() || current.signal.aborted || token !== sequence) return;
      items = found.flatMap((result) => {
        const thumbnailUrl =
          commonsHttpUrl(result.thumbnailUrl) ||
          commonsHttpUrl(result.originalUrl);
        if (!thumbnailUrl) return [];
        return [
          {
            ...result,
            thumbnailUrl,
            originalUrl: commonsHttpUrl(result.originalUrl) || "",
            descriptionUrl:
              commonsHttpUrl(result.descriptionUrl) ||
              `https://commons.wikimedia.org/wiki/${encodeURIComponent(result.pageTitle)}`,
          },
        ];
      });
      renderResults();
    } catch (error) {
      if (!enabled() || current.signal.aborted || token !== sequence) return;
      items = [];
      results?.replaceChildren();
      say(
        `Search failed: ${error instanceof Error ? error.message : String(error)}`,
      );
    } finally {
      if (token === sequence) {
        request = null;
        form?.removeAttribute("aria-busy");
      }
    }
  }
  listen(form, "submit", (event) => {
    event.preventDefault();
    void search();
  });
  listen(queries, "click", (event) => {
    const button = event.target.closest(`button[${queryAttribute}]`);
    if (!button || !enabled()) return;
    input.value = button.getAttribute(queryAttribute);
    void search();
  });
  listen(license, "change", () => {
    if (!request) renderResults();
  });
  return {
    update,
    cancel,
    dispose() {
      disposed = true;
      cancel();
      events.abort();
    },
  };
}
