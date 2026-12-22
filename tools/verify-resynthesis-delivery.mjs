// Explicit, HEAD-only operator check. No weights are downloaded by this tool.
import { readFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { validatePackManifest } from "../assets/js/models/neural-resynthesis/pack-loader.js";

const REDIRECTS = new Set([301, 302, 303, 307, 308]);
const safeURL = (url) => {
  const value = new URL(url);
  return `${value.origin}${value.pathname}`;
};

export async function verifyArtifactHead(
  file,
  { origin, fetchImpl = globalThis.fetch, maxRedirects = 10 } = {},
) {
  if (!origin || new URL(origin).origin !== origin)
    throw new Error(
      "Supply an exact browser Origin (scheme, host, optional port).",
    );
  const chain = [];
  const issues = [];
  let url = file.url;
  for (let hop = 0; hop <= maxRedirects; hop++) {
    const current = new URL(url);
    if (current.protocol !== "https:" || current.username || current.password)
      throw new Error(
        "Artifact delivery must remain on credential-free HTTPS URLs.",
      );
    const response = await fetchImpl(current, {
      method: "HEAD",
      redirect: "manual",
      headers: { Origin: origin },
      signal: AbortSignal.timeout(30000),
    });
    const h = response.headers;
    const step = {
      url: safeURL(current),
      status: response.status,
      allowOrigin: h.get("access-control-allow-origin"),
      contentLength: h.get("content-length"),
      acceptRanges: h.get("accept-ranges"),
      etag: h.get("etag"),
      lastModified: h.get("last-modified"),
      exposeHeaders: h.get("access-control-expose-headers"),
    };
    chain.push(step);
    if (REDIRECTS.has(response.status)) {
      const location = h.get("location");
      if (!location) throw new Error("Redirect has no Location header.");
      url = new URL(location, current).href;
      continue;
    }
    if (!response.ok) issues.push(`Final HTTP status ${response.status}.`);
    if (step.allowOrigin !== "*" && step.allowOrigin !== origin)
      issues.push(
        `Final Access-Control-Allow-Origin does not permit ${origin}.`,
      );
    if (step.contentLength === null)
      issues.push(
        "Final HEAD omitted Content-Length; exact delivery bytes need browser GET verification.",
      );
    else if (Number(step.contentLength) !== file.bytes)
      issues.push(
        `Content-Length ${step.contentLength} differs from pinned ${file.bytes} bytes.`,
      );
    return {
      path: file.path,
      expectedBytes: file.bytes,
      sha256: file.sha256,
      origin,
      chain,
      issues,
    };
  }
  throw new Error("Too many delivery redirects.");
}

async function main() {
  const args = process.argv.slice(2);
  const filename = args.shift();
  const origins = [];
  while (args.length) {
    if (args.shift() !== "--origin" || !args.length)
      throw new Error(
        "Usage: node tools/verify-resynthesis-delivery.mjs PACK.json --origin http://localhost:8787 [--origin https://USER.github.io]",
      );
    origins.push(args.shift());
  }
  if (!filename || !origins.length)
    throw new Error(
      "Supply a local pinned v2 manifest and at least one --origin.",
    );
  const parsed = validatePackManifest(
    JSON.parse(await readFile(filename, "utf8")),
  );
  if (parsed.manifest.version !== 2)
    throw new Error("Delivery activation requires a v2 pinned manifest.");
  let failures = 0;
  for (const origin of origins) {
    for (const file of parsed.files) {
      const result = await verifyArtifactHead(file, { origin });
      console.log(JSON.stringify(result));
      failures += result.issues.length;
    }
  }
  console.log(
    "HEAD checks do not prove that a browser can read GET bodies. Verify browser download SHA-256 and exact bytes in Weights; no weight GET was made here.",
  );
  if (failures) process.exitCode = 1;
}

if (
  process.argv[1] &&
  pathToFileURL(resolve(process.argv[1])).href === import.meta.url
) {
  main().catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
