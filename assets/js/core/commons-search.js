const ENDPOINT = "https://commons.wikimedia.org/w/api.php";
const SAFE_DIRECT_MIMES = new Set(["image/jpeg", "image/png", "image/webp"]);
const MAX_DIRECT_EDGE = 4096;
const MAX_DIRECT_BYTES = 10 * 1024 * 1024;
const RENDITION_WIDTH = 1920;

function htmlToText(value) {
  const raw = String(value || "");
  if (typeof DOMParser === "function") {
    const parser = new DOMParser();
    const documentValue = parser.parseFromString(raw, "text/html");
    return documentValue.body.textContent?.replace(/\s+/g, " ").trim() || "";
  }
  return raw
    .replace(/<[^>]*>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function metadataValue(metadata, key) {
  return htmlToText(metadata?.[key]?.value || "");
}

function normalizeResult(page) {
  const info = page.imageinfo?.[0];
  if (!info || !String(info.mime || "").startsWith("image/")) return null;
  const metadata = info.extmetadata || {};
  const pageTitle = String(page.title || "Untitled file");
  return {
    title: pageTitle.replace(/^File:/, ""),
    pageTitle,
    thumbnailUrl: info.thumburl || info.url,
    originalUrl: info.url || info.thumburl || "",
    descriptionUrl: info.descriptionurl,
    width: Number(info.width) || 0,
    height: Number(info.height) || 0,
    bytes: Number(info.size) || 0,
    mime: String(info.mime || ""),
    license:
      metadataValue(metadata, "LicenseShortName") ||
      metadataValue(metadata, "UsageTerms") ||
      "UNKNOWN",
    artist: metadataValue(metadata, "Artist") || "Unknown creator",
    description: metadataValue(metadata, "ImageDescription"),
  };
}

function canUseOriginalUrl(item) {
  if (!item?.originalUrl) return false;
  const mime = String(item.mime || "").toLowerCase();
  if (!SAFE_DIRECT_MIMES.has(mime)) return false;
  const width = Number(item.width) || 0;
  const height = Number(item.height) || 0;
  if (width <= 0 || height <= 0 || Math.max(width, height) > MAX_DIRECT_EDGE) {
    return false;
  }
  const bytes = Number(item.bytes) || 0;
  if (bytes > MAX_DIRECT_BYTES) return false;
  return true;
}

export function licenseGroup(license) {
  const normalized = String(license || "").toUpperCase();
  if (
    normalized.includes("PUBLIC DOMAIN") ||
    normalized.includes("CC0") ||
    normalized === "PD"
  )
    return "public-domain";
  if (
    normalized.includes("CC BY-SA") ||
    normalized.includes("ATTRIBUTION-SHAREALIKE")
  )
    return "cc-by-sa";
  if (normalized.includes("CC BY") || normalized.includes("ATTRIBUTION"))
    return "cc-by";
  return "other";
}

export async function searchCommons(
  query,
  { limit = 24, signal, fetchImpl = fetch } = {},
) {
  const cleaned = String(query || "").trim();
  if (!cleaned) throw new Error("Enter a search term.");
  const parameters = new URLSearchParams({
    origin: "*",
    action: "query",
    generator: "search",
    gsrsearch: cleaned,
    gsrnamespace: "6",
    gsrlimit: String(Math.max(1, Math.min(40, limit))),
    prop: "imageinfo",
    iiprop: "url|size|mime|extmetadata",
    iiurlwidth: "420",
    format: "json",
    formatversion: "2",
  });
  const response = await fetchImpl(`${ENDPOINT}?${parameters}`, {
    signal,
    mode: "cors",
  });
  if (!response.ok)
    throw new Error(`Wikimedia Commons returned ${response.status}.`);
  const payload = await response.json();
  if (payload.error)
    throw new Error(payload.error.info || "Wikimedia Commons search failed.");
  return (payload.query?.pages || []).map(normalizeResult).filter(Boolean);
}

/**
 * Resolves the highest safe canvas-decodable image URL for a Wikimedia result:
 * returns `originalUrl` directly for web-native formats within safe canvas limits,
 * otherwise queries the Wikimedia Action API for a sanctioned 1920px rendition.
 */
export async function resolveFullResImageUrl(
  item,
  { signal, fetchImpl = fetch } = {},
) {
  if (!item || typeof item !== "object") {
    throw new Error("Missing Wikimedia Commons result.");
  }
  if (canUseOriginalUrl(item)) {
    return item.originalUrl;
  }
  const rawTitle = String(item.pageTitle || item.title || "").trim();
  if (!rawTitle) {
    if (item.thumbnailUrl) return item.thumbnailUrl;
    throw new Error("Wikimedia Commons result is missing a file title.");
  }
  const apiTitle = rawTitle.startsWith("File:") ? rawTitle : `File:${rawTitle}`;
  const parameters = new URLSearchParams({
    origin: "*",
    action: "query",
    titles: apiTitle,
    prop: "imageinfo",
    iiprop: "url",
    iiurlwidth: String(RENDITION_WIDTH),
    format: "json",
    formatversion: "2",
  });
  const response = await fetchImpl(`${ENDPOINT}?${parameters}`, {
    signal,
    mode: "cors",
  });
  if (!response.ok) {
    throw new Error(`Wikimedia Commons returned ${response.status}.`);
  }
  const payload = await response.json();
  if (payload.error) {
    throw new Error(
      payload.error.info || "Wikimedia Commons rendition lookup failed.",
    );
  }
  const info = payload.query?.pages?.[0]?.imageinfo?.[0];
  const resolved = info?.thumburl || info?.url || item.thumbnailUrl;
  if (!resolved) {
    throw new Error("Wikimedia Commons did not return a high-res image URL.");
  }
  return resolved;
}
