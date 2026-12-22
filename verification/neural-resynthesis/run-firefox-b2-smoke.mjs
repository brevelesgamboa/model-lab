#!/usr/bin/env node
// Reusable automated real-GPU Firefox B2 Full Denoise smoke test.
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
import {
  assertCleanDeviceDiagnostics,
  createSmokeConsoleMonitor,
} from "./smoke-diagnostics.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");
const DIST_DIR = path.join(REPO_ROOT, "dist");
const B1_MANIFEST_PATH = path.join(
  REPO_ROOT,
  "assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json",
);
const B2_MANIFEST_PATH = path.join(
  REPO_ROOT,
  "assets/js/models/neural-resynthesis/packs/dreamshaper-8-lcm-b2.json",
);
const HOST = "127.0.0.1";
const PORT = 8080;
const BASE_URL = `http://${HOST}:${PORT}`;
const diagnosticSnapshots = [];

function parseArgs(argv) {
  const options = {
    profileDir: path.join(os.tmpdir(), "model-lab-firefox-b2-profile"),
    b1PackDir: "/tmp/model-lab-b1",
    b2PackDir: "/tmp/model-lab-b2",
    portraitPath: null,
    cropX: 50,
    cropY: 22,
    outDir: "/tmp/model-lab-b2/smoke-outputs",
    headless: false,
    ignoreBlocklist: false,
    reuseServer: true,
    executablePath: process.env.PLAYWRIGHT_FIREFOX_EXECUTABLE_PATH || "",
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--profile") options.profileDir = argv[++i];
    else if (arg === "--b1-pack-dir") options.b1PackDir = argv[++i];
    else if (arg === "--b2-pack-dir") options.b2PackDir = argv[++i];
    else if (arg === "--portrait") {
      options.portraitPath = argv[++i];
      if (!options.portraitPath || options.portraitPath.startsWith("--"))
        throw new Error("--portrait requires a local image file.");
    } else if (arg === "--crop-x") options.cropX = Number(argv[++i]);
    else if (arg === "--crop-y") options.cropY = Number(argv[++i]);
    else if (arg === "--out-dir") options.outDir = argv[++i];
    else if (arg === "--executable-path") options.executablePath = argv[++i];
    else if (arg === "--headless") options.headless = true;
    else if (arg === "--ignore-blocklist") options.ignoreBlocklist = true;
    else if (arg === "--no-reuse-server") options.reuseServer = false;
    else if (arg === "--help") {
      console.log(`Usage: node verification/neural-resynthesis/run-firefox-b2-smoke.mjs [options]
  --profile DIR          Persistent Firefox test profile (default: ${options.profileDir})
  --b1-pack-dir DIR      Dir holding vae_encoder.onnx and vae_decoder.onnx (default: ${options.b1PackDir})
  --b2-pack-dir DIR      Dir holding unet_int8.onnx (default: ${options.b2PackDir})
  --portrait FILE        Optional local portrait for Full Frame vs Focused Crop (otherwise reported skipped)
  --crop-x PCT           Focused Crop X % (default: ${options.cropX})
  --crop-y PCT           Focused Crop Y % (default: ${options.cropY})
  --out-dir DIR          Output directory for PNGs/JSON (default: ${options.outDir})
  --ignore-blocklist     Launch with gfx.webgpu.ignore-blocklist=true
  --no-reuse-server      Fail if ${BASE_URL} is already bound`);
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
  if (reuseServer && (await serverResponds())) return null;
  const server = await createStaticServer(DIST_DIR);
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(PORT, HOST, resolve);
  });
  return server;
}

async function findVerifiedFile(dirs, basename, targetRel, expected) {
  for (const dir of dirs) {
    for (const candidate of [
      path.join(dir, basename),
      path.join(dir, targetRel),
    ]) {
      try {
        const info = await stat(candidate);
        if (!info.isFile() || info.size !== expected.bytes) continue;
        const digest = await sha256File(candidate);
        if (digest !== expected.sha256)
          throw new Error(
            `Checksum mismatch on ${candidate}: got ${digest}, expected ${expected.sha256}`,
          );
        return candidate;
      } catch (err) {
        if (err.message?.includes("Checksum mismatch")) throw err;
      }
    }
  }
  return null;
}

async function buildTempPackFolder(manifest, searchDirs) {
  const resolved = [];
  for (const artifact of manifest.artifacts) {
    const basenames = [
      ...new Set([
        path.basename(artifact.source.repoPath),
        `${artifact.role}.onnx`,
      ]),
    ];
    let found = null;
    for (const basename of basenames) {
      found = await findVerifiedFile(
        searchDirs,
        basename,
        artifact.path,
        artifact.source,
      );
      if (found) break;
    }
    if (!found)
      throw new Error(
        `Missing verified local artifact ${basenames.join(" / ")} (${artifact.source.bytes} B) in ${searchDirs.join(", ")}`,
      );
    resolved.push({ target: artifact.path, source: found });
  }
  const tempDir = await mkdtemp(path.join(os.tmpdir(), "model-lab-b2-pack-"));
  await writeFile(
    path.join(tempDir, "resynthesis-pack.json"),
    JSON.stringify(manifest, null, 2),
  );
  for (const { target, source } of resolved) {
    const dest = path.join(tempDir, target);
    await mkdir(path.dirname(dest), { recursive: true });
    await link(source, dest).catch(async () => {
      await writeFile(dest, await readFile(source));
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
  } catch {}
  const cacheDir = path.join(os.homedir(), ".cache/ms-playwright");
  const candidates = (await readdir(cacheDir))
    .filter((name) => /^firefox-\d+$/.test(name))
    .sort((a, b) => Number(b.slice(8)) - Number(a.slice(8)));
  for (const name of candidates) {
    const candidate = path.join(cacheDir, name, "firefox/firefox");
    try {
      await stat(candidate);
      return candidate;
    } catch {}
  }
  return defaultPath;
}

async function sampleProfileRssMb(profileDir) {
  let totalKb = 0;
  let procs = 0;
  for (const pid of await readdir("/proc").catch(() => [])) {
    if (!/^\d+$/.test(pid)) continue;
    try {
      const cmdline = await readFile(`/proc/${pid}/cmdline`, "utf8");
      if (!cmdline.includes(profileDir)) continue;
      const status = await readFile(`/proc/${pid}/status`, "utf8");
      const m = status.match(/^VmRSS:\s+(\d+)\s+kB$/m);
      if (m) {
        totalKb += Number(m[1]);
        procs++;
      }
    } catch {}
  }
  return { rssMb: Math.round((totalKb / 1024) * 10) / 10, procs };
}

async function launchFirefoxContext(
  profileDir,
  { headless, ignoreBlocklist, executablePath },
) {
  await mkdir(profileDir, { recursive: true });
  return firefox.launchPersistentContext(profileDir, {
    executablePath,
    headless,
    viewport: { width: 1440, height: 1000 },
    acceptDownloads: true,
    firefoxUserPrefs: {
      "dom.webgpu.enabled": true,
      "gfx.webgpu.ignore-blocklist": ignoreBlocklist === true,
    },
  });
}

async function probeHardwareAdapter(page) {
  return page.evaluate(async () => {
    if (!navigator.gpu)
      return { ok: false, reason: "navigator.gpu unavailable" };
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

const parameter = (page, key) => page.locator(`[data-parameter="${key}"]`);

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

async function exportDiagnostics(page, filepath) {
  const dl = page.waitForEvent("download");
  await page.locator("#resynthesis-diagnostics").click();
  const download = await dl;
  await download.saveAs(filepath);
  const diagnostics = JSON.parse(await readFile(filepath, "utf8"));
  diagnosticSnapshots.push({ filepath, diagnostics });
  return diagnostics;
}

async function exportPng(page, filepath) {
  const dl = page.waitForEvent("download");
  await page.locator("#save-image").click();
  await page.locator("#export-modal-confirm").click();
  const download = await dl;
  await download.saveAs(filepath);
  const bytes = await readFile(filepath);
  return {
    width: bytes.readUInt32BE(16),
    height: bytes.readUInt32BE(20),
    bytes: bytes.length,
  };
}

async function imageStats(page, pngPath) {
  const b64 = (await readFile(pngPath)).toString("base64");
  return page.evaluate(async (dataUrl) => {
    const img = new Image();
    img.src = dataUrl;
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);
    const { data, width, height } = ctx.getImageData(0, 0, c.width, c.height);
    let sum = 0,
      sumSq = 0;
    const pixels = width * height;
    for (let i = 0; i < data.length; i += 4) {
      const lum =
        data[i] * 0.2126 + data[i + 1] * 0.7152 + data[i + 2] * 0.0722;
      sum += lum;
      sumSq += lum * lum;
    }
    const mean = sum / pixels;
    const std = Math.sqrt(Math.max(0, sumSq / pixels - mean * mean));
    return { width, height, meanLum: mean, stdLum: std };
  }, `data:image/png;base64,${b64}`);
}

function checkThreeRolePlacement(diagnostics) {
  const all = [
    ...(diagnostics.placementLogs || []),
    ...(diagnostics.ortLogs || []),
  ].map((e) => e.message);
  const roles = {};
  const expectedNodes = { vae_encoder: 252, unet: 2192, vae_decoder: 330 };
  for (const role of ["vae_encoder", "unet", "vae_decoder"]) {
    const placed = all.some(
      (msg) =>
        msg.includes(`Number of nodes: ${expectedNodes[role]}`) &&
        msg.includes(`neural-resynthesis:${role}`) &&
        /All nodes placed on \[WebGpuExecutionProvider\]/i.test(msg),
    );
    const zeroMemcpy = all.some(
      (msg) =>
        msg.includes(`neural-resynthesis:${role}`) &&
        /MemcpyTransformer modified: 0/i.test(msg),
    );
    roles[role] = { placed, zeroMemcpy };
  }
  const matched = all.filter((msg) =>
    /All nodes placed|MemcpyTransformer modified/i.test(msg),
  );
  return { roles, matched };
}

function summarizeEncoderLoads(diagnostics) {
  const events = diagnostics.events || [];
  const loads = [];
  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    if (ev.phase === "loading-session" && ev.role === "vae_encoder") {
      const next = events
        .slice(i + 1)
        .find((e) => e.role === "vae_encoder" && e.phase === "session-create");
      loads.push({
        pass: ev.pass,
        cached: Boolean(ev.cached),
        loadMs: next ? Math.round(next.atMs - ev.atMs) : null,
      });
    }
  }
  return loads;
}

async function runAndWait(
  page,
  expectedPasses,
  timeoutMs = 240_000,
  continuityPath = null,
) {
  const multiPass = expectedPasses > 1;
  if (multiPass) {
    await expect(page.locator("#toggle-animation")).toContainText("OFF");
    await page.evaluate(() => {
      const status = document.querySelector("#resynthesis-status");
      const pause = document.querySelector("#resynthesis-pause");
      const renderState = document.querySelector("#render-state");
      const trace = {
        resumeClicks: 0,
        pausedStates: [],
        completedPasses: [],
        visibilityEvents: [],
        visibilityMode: "native",
      };
      window.__b2Continuity = trace;
      const record = (mutations = []) => {
        // Include removed text nodes so a transient Paused/Resume cannot hide
        // behind a later update in the same MutationObserver batch.
        const texts = [
          status.textContent,
          pause.textContent,
          renderState.textContent,
          ...mutations.flatMap((mutation) =>
            [...mutation.removedNodes].map((node) => node.textContent),
          ),
        ];
        for (const text of texts)
          if (/\bpaused\b/i.test(text) || text === "Resume")
            trace.pausedStates.push(text);
        const completed = Number(
          status.textContent.match(/(\d+)\/\d+ passes/)?.[1],
        );
        if (
          Number.isFinite(completed) &&
          trace.completedPasses.at(-1) !== completed
        )
          trace.completedPasses.push(completed);
      };
      const clicked = (event) => {
        if (
          event.target.closest("#resynthesis-pause")?.textContent === "Resume"
        )
          trace.resumeClicks++;
      };
      const visibility = (event) =>
        trace.visibilityEvents.push({
          type: event.type,
          hidden: document.hidden,
          trusted: event.isTrusted,
          completedPasses: Number(
            status.textContent.match(/(\d+)\/\d+ passes/)?.[1],
          ),
        });
      const observer = new MutationObserver(record);
      for (const element of [status, pause, renderState])
        observer.observe(element, { childList: true, subtree: true });
      document.addEventListener("click", clicked, true);
      document.addEventListener("visibilitychange", visibility);
      window.addEventListener("blur", visibility);
      window.addEventListener("focus", visibility);
      window.__b2StopContinuity = () => {
        record(observer.takeRecords());
        observer.disconnect();
        document.removeEventListener("click", clicked, true);
        document.removeEventListener("visibilitychange", visibility);
        window.removeEventListener("blur", visibility);
        window.removeEventListener("focus", visibility);
        return trace;
      };
    });
  }
  let distraction = null,
    continuity = null;
  try {
    await page.locator("#resynthesis-run").click();
    if (multiPass) {
      await expect(page.locator("#resynthesis-status")).toContainText(
        `1/${expectedPasses} passes`,
        { timeout: timeoutMs },
      );
      // Try a background-tab transition during the next GPU pass.
      distraction = await page.context().newPage();
      await distraction.bringToFront();
      await page.evaluate(() => {
        // Playwright's patched Firefox forces docShell.forceActiveState and
        // overrideHasFocus (juggler/content/main.js), independently of prefs.
        // If tab switching is masked, exercise the real app listener with an
        // explicitly labelled visibility simulation; never call model APIs.
        const trace = window.__b2Continuity;
        trace.nativeHiddenAfterTabSwitch = document.hidden;
        if (!document.hidden) {
          trace.visibilityMode =
            "simulated (Playwright Firefox forceActiveState)";
          Object.defineProperty(document, "hidden", {
            configurable: true,
            value: true,
          });
          document.dispatchEvent(new Event("visibilitychange"));
          window.dispatchEvent(new Event("blur"));
        }
      });
      await expect.poll(() => page.evaluate(() => document.hidden)).toBe(true);
      await page.waitForTimeout(350);
      await page.bringToFront();
      await page.evaluate(() => {
        if (Object.hasOwn(document, "hidden")) {
          delete document.hidden;
          document.dispatchEvent(new Event("visibilitychange"));
          window.dispatchEvent(new Event("focus"));
        }
      });
      await expect.poll(() => page.evaluate(() => document.hidden)).toBe(false);
    }
    await expect(page.locator("#resynthesis-status")).toContainText(
      `${expectedPasses}/${expectedPasses} passes`,
      { timeout: timeoutMs },
    );
    await expect(page.locator("#resynthesis-pause")).toBeDisabled();
    await expect(page.locator("#resynthesis-status")).not.toContainText(
      "Shader fallback:",
    );
    await expect(page.locator("#model-backend")).toContainText(
      "WEBGPU / FULL DENOISE",
    );
  } finally {
    if (distraction) {
      await page.bringToFront();
      await distraction.close();
    }
    if (multiPass) {
      continuity = await page.evaluate(() => {
        if (Object.hasOwn(document, "hidden")) {
          delete document.hidden;
          document.dispatchEvent(new Event("visibilitychange"));
          window.dispatchEvent(new Event("focus"));
        }
        return window.__b2StopContinuity();
      });
      if (continuityPath)
        await writeFile(continuityPath, JSON.stringify(continuity, null, 2));
      expect(continuity.resumeClicks, JSON.stringify(continuity)).toBe(0);
      expect(continuity.pausedStates, JSON.stringify(continuity)).toEqual([]);
    }
  }
  if (multiPass) {
    expect(continuity.completedPasses).toEqual(
      Array.from({ length: expectedPasses + 1 }, (_, pass) => pass),
    );
    for (const hidden of [true, false])
      expect(
        continuity.visibilityEvents.some(
          (event) =>
            event.type === "visibilitychange" &&
            event.hidden === hidden &&
            event.completedPasses >= 1 &&
            event.completedPasses < expectedPasses,
        ),
        JSON.stringify(continuity),
      ).toBe(true);
  }
  return continuity;
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  if (options.portraitPath && !(await stat(options.portraitPath)).isFile())
    throw new Error(`Portrait is not a file: ${options.portraitPath}`);
  await mkdir(options.outDir, { recursive: true });
  const b1Manifest = JSON.parse(await readFile(B1_MANIFEST_PATH, "utf8"));
  const b2Manifest = JSON.parse(await readFile(B2_MANIFEST_PATH, "utf8"));
  const server = await ensureServer(options.reuseServer);
  let context = null;
  const tempDirs = [];
  const consoleErrors = [];
  const ortErrors = [];
  const pageErrors = [];
  const consoleMonitor = createSmokeConsoleMonitor();
  let peakRss = { rssMb: 0, procs: 0 };
  const rssTimer = setInterval(async () => {
    const s = await sampleProfileRssMb(options.profileDir);
    if (s.rssMb > peakRss.rssMb) peakRss = s;
  }, 500);

  try {
    const executablePath = await resolveFirefoxExecutable(
      options.executablePath,
    );
    context = await launchFirefoxContext(options.profileDir, {
      executablePath,
      headless: options.headless,
      ignoreBlocklist: options.ignoreBlocklist,
    });
    const page = context.pages()[0] || (await context.newPage());
    const browserVersion = context.browser().version();
    if (!/^162(?:\.|$)/.test(browserVersion))
      throw new Error(`Firefox 162 is required; got ${browserVersion}.`);
    await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) =>
      route.abort(),
    );
    await page.goto(`${BASE_URL}/?resynthesisLog=verbose#lab`);
    await expect(page.locator("#render-state")).toHaveText("FRAME READY", {
      timeout: 30_000,
    });

    // 1. Hardware adapter check.
    const adapter = await probeHardwareAdapter(page);
    if (!adapter.ok)
      throw new Error(`Hardware WebGPU gate failed: ${adapter.reason}`);
    if (!adapter.shaderF16)
      throw new Error("Hardware adapter lacks shader-f16 required by B2.");

    page.on("pageerror", (error) => pageErrors.push(error.message));
    page.on("console", (msg) => {
      const failure = consoleMonitor.capture(msg.type(), msg.text());
      if (failure?.kind === "ort") ortErrors.push(failure.message);
      else if (failure) consoleErrors.push(failure.message);
    });

    await page.locator("#model-select").selectOption("neural-resynthesis");
    await expect(page.locator("#resynthesis-status")).toContainText(
      "4/4 passes",
      { timeout: 30_000 },
    );
    await page.locator("#resynthesis-weights summary").click();

    // 2. Import B1 first (if not cached), measure storage, then import B2 and verify B1 blob reuse.
    const cachedOptions = await page
      .locator("#resynthesis-pack-select option")
      .allTextContents();
    const hasB1 = cachedOptions.some((t) => /VAE Round-Trip/.test(t));
    const hasB2 = cachedOptions.some((t) => /Full Denoise/.test(t));
    let storageReport = {};
    if (!hasB1 && !hasB2) {
      const b1Dir = await buildTempPackFolder(b1Manifest, [options.b1PackDir]);
      tempDirs.push(b1Dir);
      await page.locator("#resynthesis-folder-files").setInputFiles(b1Dir);
      await expect(page.locator("#resynthesis-weight-status")).toContainText(
        "Supports VAE Round-Trip.",
        { timeout: 180_000 },
      );
    }
    const beforeB2 = await page.evaluate(
      () => navigator.storage?.estimate?.() ?? null,
    );
    if (!hasB2) {
      const b2Dir = await buildTempPackFolder(b2Manifest, [
        options.b1PackDir,
        options.b2PackDir,
      ]);
      tempDirs.push(b2Dir);
      await page.locator("#resynthesis-folder-files").setInputFiles(b2Dir);
      await expect(page.locator("#resynthesis-weight-status")).toContainText(
        "Supports VAE Round-Trip and Full Denoise.",
        { timeout: 300_000 },
      );
    }
    const afterB2 = await page.evaluate(
      () => navigator.storage?.estimate?.() ?? null,
    );
    storageReport = {
      beforeB2Mb: beforeB2?.usage
        ? Math.round((beforeB2.usage / 1024 / 1024) * 10) / 10
        : null,
      afterB2Mb: afterB2?.usage
        ? Math.round((afterB2.usage / 1024 / 1024) * 10) / 10
        : null,
      deltaMb:
        beforeB2?.usage != null && afterB2?.usage != null
          ? Math.round(((afterB2.usage - beforeB2.usage) / 1024 / 1024) * 10) /
            10
          : null,
      quotaMb: afterB2?.quota
        ? Math.round((afterB2.quota / 1024 / 1024) * 10) / 10
        : null,
    };
    await page
      .locator("#resynthesis-pack-select")
      .selectOption("dreamshaper-8-lcm-int8-b2");
    await expect(
      parameter(page, "processingMode").locator('option[value="full-denoise"]'),
    ).toBeEnabled();

    // 3. Geometry single-pass Full Denoise + 3-role strict WebGPU placement verification.
    await page.locator('[data-resynthesis-study="geometry"]').click();
    await expect(page.locator("#resynthesis-status")).toContainText(
      "Geometry study",
      { timeout: 30_000 },
    );
    await setSelectParam(page, "processingMode", "full-denoise");
    await setSelectParam(page, "regionMode", "full-frame");
    await setRangeParam(page, "passes", 1);
    await setRangeParam(page, "strength", 0.55);
    await setRangeParam(page, "steps", 4);
    await setSelectParam(page, "priorPreset", "weathered-natural");
    await setSelectParam(page, "seedMode", "fixed");
    await setRangeParam(page, "seed", 42);
    await setRangeParam(page, "originalRescue", 0);
    await setSelectParam(page, "hudOverlay", "off");
    await runAndWait(page, 1);

    const geomDiagPath = path.join(
      options.outDir,
      "geometry-full-denoise.json",
    );
    const geomDiag = await exportDiagnostics(page, geomDiagPath);
    const geomPngPath = path.join(options.outDir, "geometry-full-denoise.png");
    await exportPng(page, geomPngPath);
    const geomStats = await imageStats(page, geomPngPath);
    const placement = checkThreeRolePlacement(geomDiag);
    if (
      geomDiag.backend !== "WEBGPU / FULL DENOISE" ||
      geomDiag.fallbackReason !== "" ||
      geomDiag.failedNeuralAttempt !== null
    )
      throw new Error("Geometry Full Denoise failed contract check.");
    for (const role of ["vae_encoder", "unet", "vae_decoder"]) {
      if (!placement.roles[role].placed || !placement.roles[role].zeroMemcpy)
        throw new Error(
          `Strict WebGPU placement missing for ${role}: ${JSON.stringify(placement)}`,
        );
    }
    if (geomStats.stdLum < 2)
      throw new Error(
        `Geometry PNG appears blank/solid: ${JSON.stringify(geomStats)}`,
      );

    // 4. Portrait Full Frame vs Focused Crop.
    let portraitSummary = {
      status: "skipped",
      reason: "--portrait not provided",
    };
    if (options.portraitPath) {
      await page
        .locator("#resynthesis-image")
        .setInputFiles(options.portraitPath);
      await expect(page.locator("#resynthesis-status")).toContainText(
        path.basename(options.portraitPath),
        { timeout: 30_000 },
      );
      await setSelectParam(page, "regionMode", "full-frame");
      await runAndWait(page, 1);
      const pFullDiag = await exportDiagnostics(
        page,
        path.join(options.outDir, "portrait-full-frame.json"),
      );
      const pFullPng = path.join(options.outDir, "portrait-full-frame.png");
      await exportPng(page, pFullPng);
      const pFullStats = await imageStats(page, pFullPng);

      await setSelectParam(page, "regionMode", "focused-crop");
      await setRangeParam(page, "cropX", options.cropX);
      await setRangeParam(page, "cropY", options.cropY);
      await runAndWait(page, 1);
      const pCropDiag = await exportDiagnostics(
        page,
        path.join(options.outDir, "portrait-focused-crop.json"),
      );
      const pCropPng = path.join(options.outDir, "portrait-focused-crop.png");
      await exportPng(page, pCropPng);
      const pCropStats = await imageStats(page, pCropPng);
      if (pFullStats.stdLum < 2 || pCropStats.stdLum < 2)
        throw new Error("Portrait output appears blank/solid.");
      portraitSummary = {
        status: "passed",
        fullFrame: {
          pass0: pFullDiag.metrics.passes[0],
          stats: pFullStats,
          png: pFullPng,
        },
        focusedCrop: {
          pass0: pCropDiag.metrics.passes[0],
          stats: pCropStats,
          png: pCropPng,
        },
      };
    }

    // 5. HUD Overlay: Pre-Pass vs Post-Pass on Geometry (same seed/settings).
    await page.locator('[data-resynthesis-study="geometry"]').click();
    await expect(page.locator("#resynthesis-status")).toContainText(
      "Geometry study",
      { timeout: 30_000 },
    );
    await setSelectParam(page, "regionMode", "full-frame");
    await setSelectParam(page, "hudOverlay", "pre-pass");
    await runAndWait(page, 1);
    const preDiag = await exportDiagnostics(
      page,
      path.join(options.outDir, "geometry-hud-pre-pass.json"),
    );
    const prePng = path.join(options.outDir, "geometry-hud-pre-pass.png");
    await exportPng(page, prePng);

    await setSelectParam(page, "hudOverlay", "post-pass");
    await runAndWait(page, 1);
    const postDiag = await exportDiagnostics(
      page,
      path.join(options.outDir, "geometry-hud-post-pass.json"),
    );
    const postPng = path.join(options.outDir, "geometry-hud-post-pass.png");
    await exportPng(page, postPng);

    const hudSummary = {
      offMse: geomDiag.metrics.passes[0].mse,
      prePassMse: preDiag.metrics.passes[0].mse,
      postPassMse: postDiag.metrics.passes[0].mse,
      preDeltaFromOff: Math.abs(
        preDiag.metrics.passes[0].mse - geomDiag.metrics.passes[0].mse,
      ),
      postDeltaFromOff: Math.abs(
        postDiag.metrics.passes[0].mse - geomDiag.metrics.passes[0].mse,
      ),
      prePng,
      postPng,
    };

    // 6. 4-pass timing with vae_encoder byte cache.
    await setSelectParam(page, "hudOverlay", "off");
    await setSelectParam(page, "seedMode", "per-pass-drift");
    await setRangeParam(page, "passes", 4);
    const continuity = await runAndWait(
      page,
      4,
      420_000,
      path.join(options.outDir, "geometry-4pass-continuity.json"),
    );
    const multiDiagPath = path.join(options.outDir, "geometry-4pass.json");
    const multiDiag = await exportDiagnostics(page, multiDiagPath);
    const encoderLoads = summarizeEncoderLoads(multiDiag);
    expect(encoderLoads.map(({ pass, cached }) => ({ pass, cached }))).toEqual([
      { pass: 1, cached: false },
      { pass: 2, cached: true },
      { pass: 3, cached: true },
      { pass: 4, cached: true },
    ]);

    // 7. strength === 0 bypass check.
    await setRangeParam(page, "passes", 1);
    await setRangeParam(page, "strength", 0);
    await runAndWait(page, 1);
    const bypassDiag = await exportDiagnostics(
      page,
      path.join(options.outDir, "geometry-strength0-bypass.json"),
    );
    const bypassUnetEvents = (bypassDiag.events || []).filter(
      (e) => e.role === "unet" && e.phase === "session-create",
    );
    if (!bypassDiag.metrics.passes[0].lcm?.bypass || bypassUnetEvents.length)
      throw new Error(
        `strength=0 bypass failed: lcm=${JSON.stringify(bypassDiag.metrics.passes[0].lcm)} unetEvents=${bypassUnetEvents.length}`,
      );

    // 8. Cancel mid-pass check (no Shader Baseline fallback).
    await setRangeParam(page, "strength", 0.55);
    await setRangeParam(page, "passes", 4);
    await page.locator("#resynthesis-run").click();
    await expect(page.locator("#resynthesis-status")).toContainText(
      /loading-session|session-create|running|Processing/,
      { timeout: 30_000 },
    );
    await page.locator("#resynthesis-reset").click();
    await expect(page.locator("#resynthesis-status")).not.toContainText(
      "Shader fallback:",
    );
    await expect(page.locator(".resynthesis-badge")).toHaveText("FULL DENOISE");
    await page.waitForTimeout(1500);
    await expect(page.locator("#resynthesis-status")).not.toContainText(
      "Shader fallback:",
    );

    // 9. Mid-pass switch to Folded Fractal (clean release, no RELEASE UNCONFIRMED).
    await page.locator("#resynthesis-run").click();
    await expect(page.locator("#resynthesis-status")).toContainText(
      /loading-session|session-create|running|Processing/,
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

    for (const { filepath, diagnostics } of diagnosticSnapshots)
      assertCleanDeviceDiagnostics(diagnostics, filepath);
    if (consoleErrors.length || ortErrors.length || pageErrors.length)
      throw new Error(
        `Runtime errors detected: consoleErrors=${JSON.stringify(consoleErrors)} ortErrors=${JSON.stringify(ortErrors)} pageErrors=${JSON.stringify(pageErrors)}`,
      );

    const summary = {
      browserVersion,
      ignoreBlocklist: options.ignoreBlocklist,
      errorFilter: {
        allConsoleChannels: true,
        scanBeforeExclusions: true,
        ...consoleMonitor.snapshot(),
      },
      deviceDiagnostics: {
        checkedSnapshots: diagnosticSnapshots.length,
        uncapturedErrors: diagnosticSnapshots.flatMap(
          ({ diagnostics }) => diagnostics.uncapturedErrors,
        ),
        deviceLost:
          diagnosticSnapshots.find(
            ({ diagnostics }) => diagnostics.deviceLost !== null,
          )?.diagnostics.deviceLost ?? null,
      },
      adapter,
      storageReport,
      peakProfileRss: peakRss,
      geometry: {
        timings: geomDiag.timings,
        pass0: geomDiag.metrics.passes[0],
        stats: geomStats,
        placement,
        diagnostics: geomDiagPath,
        png: geomPngPath,
      },
      portrait: portraitSummary,
      hudCheck: hudSummary,
      multiPass: {
        continuity,
        timings: multiDiag.timings,
        encoderLoads,
        passes: multiDiag.metrics.passes,
        diagnostics: multiDiagPath,
      },
      strengthZeroBypass: {
        lcm: bypassDiag.metrics.passes[0].lcm,
        unetSessionCreates: bypassUnetEvents.length,
        timings: bypassDiag.timings,
      },
      cancelCheck: "PASS",
      switchCheck: "PASS",
      consoleErrors: 0,
      ortErrors: 0,
      pageErrors: 0,
    };
    await writeFile(
      path.join(options.outDir, "b2-smoke-summary.json"),
      JSON.stringify(summary, null, 2),
    );
    console.log("B2_SMOKE_SUMMARY:", JSON.stringify(summary, null, 2));
  } finally {
    clearInterval(rssTimer);
    if (context) await context.close().catch(() => {});
    for (const dir of tempDirs)
      await rm(dir, { recursive: true, force: true }).catch(() => {});
    if (server) server.close();
  }
}

main().catch((error) => {
  console.error("FIREFOX B2 SMOKE FAILED:", error);
  process.exitCode = 1;
});
