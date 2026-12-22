#!/usr/bin/env node
// Reusable automated real-GPU Firefox B1 smoke test.
// Uses a dedicated persistent Firefox profile and NEVER modifies a user profile.
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import {
  link,
  mkdir,
  mkdtemp,
  readdir,
  readFile,
  rm,
  stat,
  writeFile,
} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, firefox } from "@playwright/test";
import { createStaticServer } from "../../server.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");
const DIST_DIR = path.join(REPO_ROOT, "dist");
const MANIFEST_PATH = path.join(
  REPO_ROOT,
  "assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json",
);
const HOST = "127.0.0.1";
const PORT = 8080;
const BASE_URL = `http://${HOST}:${PORT}`;

function parseArgs(argv) {
  const options = {
    profileDir: path.join(os.tmpdir(), "model-lab-firefox-b1-profile"),
    packDir: "/tmp/model-lab-b1",
    outPath: path.join(__dirname, "firefox-b1-diagnostics.json"),
    pngOutPath: path.join(__dirname, "firefox-b1-geometry.png"),
    headless: false,
    ignoreBlocklist: false,
    reuseServer: true,
    keepOpen: false,
    executablePath: process.env.PLAYWRIGHT_FIREFOX_EXECUTABLE_PATH || "",
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--profile") options.profileDir = argv[++i];
    else if (arg === "--pack-dir") options.packDir = argv[++i];
    else if (arg === "--out") options.outPath = argv[++i];
    else if (arg === "--png-out") options.pngOutPath = argv[++i];
    else if (arg === "--executable-path") options.executablePath = argv[++i];
    else if (arg === "--headless") options.headless = true;
    else if (arg === "--ignore-blocklist") options.ignoreBlocklist = true;
    else if (arg === "--no-reuse-server") options.reuseServer = false;
    else if (arg === "--keep-open") options.keepOpen = true;
    else if (arg === "--help") {
      console.log(`Usage: node verification/neural-resynthesis/run-firefox-b1-smoke.mjs [options]
  --profile DIR          Persistent Firefox test profile (default: ${options.profileDir})
  --pack-dir DIR         Optional local dir holding vae_encoder.onnx and vae_decoder.onnx (default: ${options.packDir})
  --out FILE             Where to save exported diagnostics JSON (default: ${options.outPath})
  --png-out FILE         Where to save exported Geometry PNG (default: ${options.pngOutPath})
  --headless             Launch Firefox headless (usually lacks real WebGPU on Linux)
  --ignore-blocklist     Start with gfx.webgpu.ignore-blocklist=true
  --no-reuse-server      Fail if ${BASE_URL} is already bound
  --keep-open            Wait 5s before closing`);
      process.exit(0);
    } else throw new Error(`Unknown option: ${arg}`);
  }
  return options;
}

async function sha256File(filepath) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(filepath)) hash.update(chunk);
  return hash.digest("hex");
}

async function serverResponds() {
  try {
    const response = await fetch(`${BASE_URL}/`, { method: "HEAD" });
    return response.ok;
  } catch {
    return false;
  }
}

async function ensureServer(reuseServer) {
  if (reuseServer && (await serverResponds())) {
    console.log(`Reusing existing server at ${BASE_URL}`);
    return null;
  }
  const server = await createStaticServer(DIST_DIR);
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(PORT, HOST, resolve);
  });
  console.log(`Started static server for dist/ at ${BASE_URL}`);
  return server;
}

async function prepareLocalPackFolder(packDir, manifest) {
  const encoderInfo = manifest.artifacts.find((a) => a.role === "vae_encoder");
  const decoderInfo = manifest.artifacts.find((a) => a.role === "vae_decoder");
  const candidates = [
    {
      info: encoderInfo,
      local: path.join(packDir, "vae_encoder.onnx"),
      fallback: path.join(packDir, encoderInfo.path),
    },
    {
      info: decoderInfo,
      local: path.join(packDir, "vae_decoder.onnx"),
      fallback: path.join(packDir, decoderInfo.path),
    },
  ];
  const resolved = [];
  for (const item of candidates) {
    let found = null;
    for (const candidate of [item.local, item.fallback]) {
      try {
        const info = await stat(candidate);
        if (info.isFile() && info.size === item.info.source.bytes) {
          found = candidate;
          break;
        }
      } catch {
        // Keep checking.
      }
    }
    if (!found) return null;
    const digest = await sha256File(found);
    if (digest !== item.info.source.sha256) {
      throw new Error(
        `Local file ${found} checksum ${digest} does not match pinned ${item.info.source.sha256}.`,
      );
    }
    resolved.push({ target: item.info.path, source: found });
  }
  const tempDir = await mkdtemp(path.join(os.tmpdir(), "model-lab-b1-pack-"));
  await writeFile(
    path.join(tempDir, "resynthesis-pack.json"),
    JSON.stringify(manifest, null, 2),
  );
  for (const { target, source } of resolved) {
    const dest = path.join(tempDir, target);
    await mkdir(path.dirname(dest), { recursive: true });
    await link(source, dest).catch(async () => {
      const data = await readFile(source);
      await writeFile(dest, data);
    });
  }
  return tempDir;
}

async function resolveFirefoxExecutable(explicitPath) {
  if (explicitPath) return explicitPath;
  const defaultPath = firefox.executablePath();
  try {
    await stat(defaultPath);
    return defaultPath;
  } catch {
    // Fall back to the newest Playwright-managed Firefox already cached locally.
  }
  const cacheDir = path.join(os.homedir(), ".cache/ms-playwright");
  try {
    const candidates = (await readdir(cacheDir))
      .filter((name) => /^firefox-\d+$/.test(name))
      .sort((a, b) => Number(b.slice(8)) - Number(a.slice(8)));
    for (const name of candidates) {
      const candidate = path.join(cacheDir, name, "firefox/firefox");
      try {
        await stat(candidate);
        console.log(`Using cached Playwright Firefox: ${candidate}`);
        return candidate;
      } catch {
        // Keep searching.
      }
    }
  } catch {
    // Fall back to Playwright's default error.
  }
  return defaultPath;
}

async function launchFirefoxContext(
  profileDir,
  { headless, ignoreBlocklist, executablePath },
) {
  await mkdir(profileDir, { recursive: true });
  const prefs = {
    "dom.webgpu.enabled": true,
    ...(ignoreBlocklist ? { "gfx.webgpu.ignore-blocklist": true } : {}),
  };
  return firefox.launchPersistentContext(profileDir, {
    executablePath,
    headless,
    viewport: { width: 1440, height: 1000 },
    acceptDownloads: true,
    firefoxUserPrefs: prefs,
  });
}

async function probeHardwareAdapter(page) {
  return page.evaluate(async () => {
    if (!navigator.gpu) return { ok: false, reason: "navigator.gpu is unavailable" };
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) return { ok: false, reason: "requestAdapter returned null" };
    const info = adapter.info;
    const desc = `${info?.architecture ?? ""} ${info?.description ?? ""}`;
    const isSoftware =
      Boolean(adapter.isFallbackAdapter) ||
      Boolean(info?.isFallbackAdapter) ||
      /swiftshader|llvmpipe|lavapipe|software/i.test(desc);
    return {
      ok: !isSoftware,
      isSoftware,
      reason: isSoftware ? `Software adapter rejected: ${desc}` : "",
      vendor: info?.vendor || "",
      architecture: info?.architecture || "",
      description: info?.description || "",
      shaderF16: adapter.features.has("shader-f16"),
      features: Array.from(adapter.features),
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    };
  });
}

function parameter(page, key) {
  return page.locator(`[data-parameter="${key}"]`);
}

async function setSelectParam(page, key, value) {
  const row = parameter(page, key);
  await row.evaluate((el) => {
    el.closest("details").open = true;
  });
  await row.locator("select").selectOption(value);
}

async function setRangeParam(page, key, value) {
  const row = parameter(page, key);
  await row.evaluate((el) => {
    el.closest("details").open = true;
  });
  await row.locator("input.fine-input").fill(String(value));
}

function checkPlacementLines(diagnostics) {
  const all = [
    ...(diagnostics.placementLogs || []),
    ...(diagnostics.ortLogs || []),
  ];
  const encoderPlaced = all.some(
    (entry) =>
      /vae_encoder/i.test(entry.message) &&
      /All nodes placed on \[WebGpuExecutionProvider\]/i.test(entry.message),
  );
  const decoderPlaced = all.some(
    (entry) =>
      /vae_decoder/i.test(entry.message) &&
      /All nodes placed on \[WebGpuExecutionProvider\]/i.test(entry.message),
  );
  const placementMatches = all
    .map((entry) => entry.message)
    .filter((msg) => /All nodes placed|MemcpyTransformer/i.test(msg));
  return { encoderPlaced, decoderPlaced, placementMatches };
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  const manifest = JSON.parse(await readFile(MANIFEST_PATH, "utf8"));
  const server = await ensureServer(options.reuseServer);
  let context = null;
  let tempPackDir = null;
  const consoleErrors = [];
  const ortErrors = [];
  const pageErrors = [];
  let inOrtShaderDump = false;
  let usedIgnoreBlocklist = options.ignoreBlocklist;

  try {
    const executablePath = await resolveFirefoxExecutable(
      options.executablePath,
    );
    context = await launchFirefoxContext(options.profileDir, {
      executablePath,
      headless: options.headless,
      ignoreBlocklist: options.ignoreBlocklist,
    });
    let page = context.pages()[0] || (await context.newPage());
    await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) =>
      route.abort(),
    );
    await page.goto(`${BASE_URL}/?resynthesisLog=verbose#lab`);
    await expect(page.locator("#render-state")).toHaveText("FRAME READY", {
      timeout: 30_000,
    });

    // 1. Hardware WebGPU adapter probe (retry once with ignore-blocklist only if null).
    let adapter = await probeHardwareAdapter(page);
    if (
      !adapter.ok &&
      adapter.reason === "requestAdapter returned null" &&
      !options.ignoreBlocklist
    ) {
      console.log(
        "requestAdapter() returned null; retrying once with gfx.webgpu.ignore-blocklist=true...",
      );
      await context.close();
      usedIgnoreBlocklist = true;
      context = await launchFirefoxContext(options.profileDir, {
        executablePath,
        headless: options.headless,
        ignoreBlocklist: true,
      });
      page = context.pages()[0] || (await context.newPage());
      await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) =>
        route.abort(),
      );
      await page.goto(`${BASE_URL}/?resynthesisLog=verbose#lab`);
      await expect(page.locator("#render-state")).toHaveText("FRAME READY", {
        timeout: 30_000,
      });
      adapter = await probeHardwareAdapter(page);
    }
    console.log(
      "ADAPTER:",
      JSON.stringify({ ...adapter, usedIgnoreBlocklist }),
    );
    if (!adapter.ok) {
      throw new Error(`Hardware WebGPU gate failed: ${adapter.reason}`);
    }

    page.on("pageerror", (error) => pageErrors.push(error.message));
    page.on("console", (msg) => {
      if (msg.type() !== "error") return;
      const text = msg.text();
      // Emscripten prints ORT verbose/info logs and WGSL dumps via console.error.
      if (/^=== WebGPU Shader code .* Start ===/.test(text)) {
        inOrtShaderDump = true;
        return;
      }
      if (/^=== WebGPU Shader code .* End ===/.test(text)) {
        inOrtShaderDump = false;
        return;
      }
      if (inOrtShaderDump || text === "") return;
      if (/^\d{4}-\d{2}-\d{2} .* \[(?:I|V|W):onnxruntime:/.test(text)) return;
      if (/^\d{4}-\d{2}-\d{2} .* \[(?:E|F):onnxruntime:/.test(text)) {
        ortErrors.push(text);
        return;
      }
      consoleErrors.push(text);
    });

    // Open Neural Re-Synthesis and Weights.
    await page.locator("#model-select").selectOption("neural-resynthesis");
    await expect(page.locator("#resynthesis-status")).toContainText(
      "4/4 passes",
      { timeout: 30_000 },
    );
    await page.locator("#resynthesis-weights summary").click();

    // 2. Load the pinned VAE pack if not already persisted in the test profile.
    const statusText = await page
      .locator("#resynthesis-weight-status")
      .textContent();
    if (!statusText?.includes("Integrity ready")) {
      tempPackDir = await prepareLocalPackFolder(options.packDir, manifest);
      if (tempPackDir) {
        console.log(`Importing verified local pack from ${tempPackDir}`);
        await page
          .locator("#resynthesis-folder-files")
          .setInputFiles(tempPackDir);
      } else {
        console.log(
          "No verified local pack files found; downloading once into persistent test profile...",
        );
        await page.locator("#resynthesis-weight-download").click();
      }
      await expect(page.locator("#resynthesis-weight-status")).toContainText(
        "Integrity ready",
        { timeout: 600_000 },
      );
    } else {
      console.log("Reusing verified pack already in persistent test profile.");
    }

    // 3. Run 1 pass on Geometry with VAE Round-Trip, Full Frame, HUD Off, Rescue 0.
    await page.locator('[data-resynthesis-study="geometry"]').click();
    await expect(page.locator("#resynthesis-status")).toContainText(
      "Geometry study",
      { timeout: 30_000 },
    );
    await setSelectParam(page, "processingMode", "vae-roundtrip");
    await setSelectParam(page, "regionMode", "full-frame");
    await setRangeParam(page, "passes", 1);
    await setSelectParam(page, "hudOverlay", "off");
    await setRangeParam(page, "originalRescue", 0);
    await page.locator("#resynthesis-run").click();

    await expect(page.locator("#resynthesis-status")).toContainText(
      "1/1 passes",
      { timeout: 180_000 },
    );
    await expect(page.locator("#resynthesis-status")).not.toContainText(
      "Shader fallback:",
    );
    await expect(page.locator("#model-backend")).toContainText(
      "WEBGPU / VAE ROUND-TRIP",
    );

    // Export diagnostics JSON.
    const diagDownloadPromise = page.waitForEvent("download");
    await page.locator("#resynthesis-diagnostics").click();
    const diagDownload = await diagDownloadPromise;
    await diagDownload.saveAs(options.outPath);
    const diagnostics = JSON.parse(await readFile(options.outPath, "utf8"));
    const pass0 = diagnostics.metrics?.passes?.[0];
    if (diagnostics.backend !== "WEBGPU / VAE ROUND-TRIP")
      throw new Error(`Unexpected backend: ${diagnostics.backend}`);
    if (diagnostics.deviceOwner !== "onnxruntime-web")
      throw new Error(`Unexpected deviceOwner: ${diagnostics.deviceOwner}`);
    if (diagnostics.fallbackReason !== "")
      throw new Error(`Unexpected fallbackReason: ${diagnostics.fallbackReason}`);
    if (diagnostics.failedNeuralAttempt !== null)
      throw new Error(
        `Unexpected failedNeuralAttempt: ${JSON.stringify(diagnostics.failedNeuralAttempt)}`,
      );
    if (!pass0 || pass0.originalRescue !== 0)
      throw new Error(`Expected originalRescue 0, got ${JSON.stringify(pass0)}`);
    if (!Number.isFinite(pass0.mse) || !Number.isFinite(pass0.psnrDb))
      throw new Error(`Non-finite metrics: ${JSON.stringify(pass0)}`);

    const placement = checkPlacementLines(diagnostics);
    console.log("PLACEMENT:", JSON.stringify(placement));

    // 4. Export native PNG on Geometry and verify dimensions/aspect match original SVG.
    const expectedSize = await page.evaluate(async () => {
      const img = new Image();
      img.src = new URL(
        "assets/studies/neural-resynthesis/geometry.svg",
        document.baseURI,
      ).href;
      await img.decode();
      return { width: img.naturalWidth, height: img.naturalHeight };
    });
    const pngDownloadPromise = page.waitForEvent("download");
    await page.locator("#save-image").click();
    await page.locator("#export-modal-confirm").click();
    const pngDownload = await pngDownloadPromise;
    await pngDownload.saveAs(options.pngOutPath);
    const pngBytes = await readFile(options.pngOutPath);
    const pngSize = {
      width: pngBytes.readUInt32BE(16),
      height: pngBytes.readUInt32BE(20),
    };
    const expectedAspect = expectedSize.width / expectedSize.height;
    const actualAspect = pngSize.width / pngSize.height;
    if (
      pngSize.width !== expectedSize.width ||
      pngSize.height !== expectedSize.height ||
      Math.abs(expectedAspect - actualAspect) > 1e-3
    ) {
      throw new Error(
        `Geometry PNG mismatch: expected ${expectedSize.width}x${expectedSize.height}, got ${pngSize.width}x${pngSize.height}`,
      );
    }
    console.log("PNG_CHECK:", JSON.stringify({ expectedSize, pngSize }));

    // 5. Start a 4-pass run, cancel mid-pass, and assert no Shader Baseline fallback.
    await setRangeParam(page, "passes", 4);
    await page.locator("#resynthesis-run").click();
    await expect(page.locator("#resynthesis-status")).toContainText(
      /loading-session|running|Processing/,
      { timeout: 30_000 },
    );
    await page.locator("#resynthesis-reset").click();
    await expect(page.locator("#resynthesis-status")).not.toContainText(
      "Shader fallback:",
    );
    await expect(page.locator(".resynthesis-badge")).not.toHaveText(
      "SHADER BASELINE",
    );
    // Wait briefly to confirm no late frame or fallback appears.
    await page.waitForTimeout(1500);
    await expect(page.locator("#resynthesis-status")).not.toContainText(
      "Shader fallback:",
    );
    console.log("CANCEL_CHECK: PASS");

    // 6. Start another run, switch to Folded Fractal mid-pass, assert clean release.
    await page.locator("#resynthesis-run").click();
    await expect(page.locator("#resynthesis-status")).toContainText(
      /loading-session|running|Processing/,
      { timeout: 30_000 },
    );
    await page.locator("#model-select").selectOption("folded-fractal");
    await expect(page.locator("#model-select")).toHaveValue("folded-fractal", {
      timeout: 180_000,
    });
    await expect(page.locator("#model-select")).toBeEnabled();
    await expect(page.locator("#render-state")).not.toHaveText(
      "RELEASE UNCONFIRMED",
    );
    await expect(page.locator("#render-state")).toHaveText("FRAME READY", {
      timeout: 30_000,
    });
    console.log("SWITCH_CHECK: PASS");

    if (consoleErrors.length || ortErrors.length || pageErrors.length) {
      throw new Error(
        `Runtime errors detected: consoleErrors=${JSON.stringify(consoleErrors)} ortErrors=${JSON.stringify(ortErrors)} pageErrors=${JSON.stringify(pageErrors)}`,
      );
    }

    console.log(
      "SUMMARY:",
      JSON.stringify(
        {
          diagnosticsPath: options.outPath,
          pngPath: options.pngOutPath,
          adapter: diagnostics.adapter,
          deviceOwner: diagnostics.deviceOwner,
          timings: diagnostics.timings,
          pass0,
          placement,
          pngSize,
          usedIgnoreBlocklist,
          cancelCheck: "PASS",
          switchCheck: "PASS",
          consoleErrors: consoleErrors.length,
          ortErrors: ortErrors.length,
          pageErrors: pageErrors.length,
        },
        null,
        2,
      ),
    );
    if (!placement.encoderPlaced || !placement.decoderPlaced) {
      console.warn(
        "WARNING: Did not see explicit 'All nodes placed on [WebGpuExecutionProvider]' lines for both encoder and decoder in exported diagnostics.",
      );
    }
    if (options.keepOpen) await page.waitForTimeout(5000);
  } finally {
    if (context) await context.close().catch(() => {});
    if (tempPackDir)
      await rm(tempPackDir, { recursive: true, force: true }).catch(() => {});
    if (server) server.close();
  }
}

main().catch((error) => {
  console.error("FIREFOX B1 SMOKE FAILED:", error);
  process.exitCode = 1;
});
