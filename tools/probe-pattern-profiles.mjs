/*
 * SPDX-License-Identifier: Apache-2.0
 * Offline headless sweep for Neural Growth pattern trait profiles.
 * Stays outside dist/ and default CI tests.
 *
 * Preserves entries with source: "curated" (and manual `note` fields) on re-runs.
 */
import { readFile, writeFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { PATTERNS } from "../assets/js/models/neural-growth/patterns.js";
import {
  PATTERN_PROFILES,
  PROVISIONAL_TRAIT_THRESHOLDS,
} from "../assets/js/models/neural-growth/pattern-profiles.js";
import { validateCheckpoint } from "../assets/js/models/neural-growth/reference.js";

const projectRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);
const defaultProfilesPath = path.join(
  projectRoot,
  "assets/js/models/neural-growth/pattern-profiles.js",
);

const round = (v, d = 4) => (Number.isFinite(v) ? Number(v.toFixed(d)) : 0);

// Exact mirror of runtime.js VISUALIZE native projection + soft highlight roll-off (line 878 & 931).
export function byteToDisplayChannel(byte) {
  const raw = ((byte - 127) / 255) * 2 + 0.5;
  const compressed = raw / (1 + Math.max(0, raw - 0.5) * 0.85);
  return Math.max(0, Math.min(1, compressed));
}

function rawStateToNative(byte) {
  return ((byte - 127) / 255) * 2 + 0.5;
}

function makeGaussianKernel1D(radius, sigma) {
  const kernel = [];
  let sum = 0;
  for (let d = -radius; d <= radius; d += 1) {
    const w = Math.exp(-(d * d) / (2 * sigma * sigma));
    kernel.push(w);
    sum += w;
  }
  return kernel.map((w) => w / sum);
}

const GAUSS5 = makeGaussianKernel1D(2, 1.0);
const GAUSS11 = makeGaussianKernel1D(5, 2.5);

function separableToroidalSmooth(src, size, kernel) {
  const radius = (kernel.length - 1) >> 1;
  const tmp = new Float64Array(size * size);
  const out = new Float64Array(size * size);
  for (let y = 0; y < size; y += 1) {
    const row = y * size;
    for (let x = 0; x < size; x += 1) {
      let acc = 0;
      for (let d = -radius; d <= radius; d += 1) {
        acc += kernel[d + radius] * src[row + ((x + d + size) % size)];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < size; y += 1) {
    const y0 = y * size;
    for (let x = 0; x < size; x += 1) {
      let acc = 0;
      for (let d = -radius; d <= radius; d += 1) {
        acc += kernel[d + radius] * tmp[((y + d + size) % size) * size + x];
      }
      out[y0 + x] = acc;
    }
  }
  return out;
}

function localCoherenceFromTensor(jxx, jyy, jxy, size, kernel) {
  const wxx = separableToroidalSmooth(jxx, size, kernel);
  const wyy = separableToroidalSmooth(jyy, size, kernel);
  const wxy = separableToroidalSmooth(jxy, size, kernel);
  let energySum = 0;
  let weightedCohSum = 0;
  for (let i = 0; i < size * size; i += 1) {
    const xx = wxx[i], yy = wyy[i], xy = wxy[i];
    const energy = xx + yy;
    if (energy <= 1e-8) continue;
    const coh = Math.sqrt((xx - yy) * (xx - yy) + 4 * xy * xy) / energy;
    energySum += energy;
    weightedCohSum += energy * coh;
  }
  return energySum > 1e-12 ? weightedCohSum / energySum : 0;
}

export function computeStateMetrics(bytes, size, { thresholds = PROVISIONAL_TRAIT_THRESHOLDS } = {}) {
  const count = size * size;
  const luma = new Float64Array(count);
  let sumLuma = 0;
  let sumLumaSq = 0;
  let sumSat = 0;
  let darkCount = 0;
  let alphaIdleCount = 0;
  let rawWhiteCount = 0;
  let rawBlackCount = 0;
  let rawRgbClipCount = 0;
  let hiddenClipCount = 0;

  for (let i = 0; i < count; i += 1) {
    const base = i * 12;
    const r = byteToDisplayChannel(bytes[base]);
    const g = byteToDisplayChannel(bytes[base + 1]);
    const b = byteToDisplayChannel(bytes[base + 2]);
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    luma[i] = lum;
    sumLuma += lum;
    sumLumaSq += lum * lum;
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    sumSat += maxC > 1e-6 ? (maxC - minC) / maxC : 0;
    if (lum < thresholds.darkLuma) darkCount += 1;
    if (Math.abs(bytes[base + 3] - 127) <= 4) alphaIdleCount += 1;

    for (let c = 0; c < 3; c += 1) {
      const raw = rawStateToNative(bytes[base + c]);
      if (raw >= 1.0) rawWhiteCount += 1;
      if (raw <= 0.0) rawBlackCount += 1;
      if (raw >= 1.0 || raw <= 0.0) rawRgbClipCount += 1;
    }
    for (let c = 4; c < 12; c += 1) {
      const v = bytes[base + c];
      if (v === 0 || v === 255) hiddenClipCount += 1;
    }
  }

  const meanLuma = sumLuma / count;
  const lumaStd = Math.sqrt(Math.max(0, sumLumaSq / count - meanLuma * meanLuma));
  const meanSat = sumSat / count;

  // Toroidal Sobel gradients -> multi-scale Gaussian structure tensor (5x5 & 11x11),
  // global coherence, and gradient-magnitude-weighted 2-fold (C2) & 4-fold (C4) symmetry.
  const jxx = new Float64Array(count);
  const jyy = new Float64Array(count);
  const jxy = new Float64Array(count);
  let gxx = 0, gyy = 0, gxy = 0;
  let magSum = 0, s2c = 0, s2s = 0, s4c = 0, s4s = 0;
  for (let y = 0; y < size; y += 1) {
    const ym = ((y - 1 + size) % size) * size;
    const y0 = y * size;
    const yp = ((y + 1) % size) * size;
    for (let x = 0; x < size; x += 1) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const gx =
        (-luma[ym + xm] + luma[ym + xp] -
          2 * luma[y0 + xm] + 2 * luma[y0 + xp] -
          luma[yp + xm] + luma[yp + xp]) * 0.25;
      const gy =
        (-luma[ym + xm] - 2 * luma[ym + x] - luma[ym + xp] +
          luma[yp + xm] + 2 * luma[yp + x] + luma[yp + xp]) * 0.25;
      const xx = gx * gx;
      const yy = gy * gy;
      const xy = gx * gy;
      jxx[y0 + x] = xx;
      jyy[y0 + x] = yy;
      jxy[y0 + x] = xy;
      gxx += xx;
      gyy += yy;
      gxy += xy;
      const magSq = xx + yy;
      if (magSq > 1e-12) {
        const mag = Math.sqrt(magSq);
        const cos2 = (xx - yy) / magSq;
        const sin2 = (2 * xy) / magSq;
        const cos4 = cos2 * cos2 - sin2 * sin2;
        const sin4 = 2 * cos2 * sin2;
        magSum += mag;
        s2c += mag * cos2;
        s2s += mag * sin2;
        s4c += mag * cos4;
        s4s += mag * sin4;
      }
    }
  }
  const localCoherence5 = localCoherenceFromTensor(jxx, jyy, jxy, size, GAUSS5);
  const localCoherence11 = localCoherenceFromTensor(jxx, jyy, jxy, size, GAUSS11);
  const edgeAnisotropy = localCoherence11;
  const globalEnergy = gxx + gyy;
  const globalCoherence =
    globalEnergy > 1e-12
      ? Math.sqrt((gxx - gyy) * (gxx - gyy) + 4 * gxy * gxy) / globalEnergy
      : 0;
  const orient2Fold = magSum > 1e-12 ? Math.hypot(s2c, s2s) / magSum : 0;
  const orient4Fold = magSum > 1e-12 ? Math.hypot(s4c, s4s) / magSum : 0;

  return {
    meanLuma,
    lumaStd,
    meanSat,
    darkShare: darkCount / count,
    alphaIdleShare: alphaIdleCount / count,
    rawWhiteShare: rawWhiteCount / (count * 3),
    rawBlackShare: rawBlackCount / (count * 3),
    rawRgbClipShare: rawRgbClipCount / (count * 3),
    hiddenClipShare: hiddenClipCount / (count * 8),
    localCoherence5,
    localCoherence11,
    edgeAnisotropy,
    globalCoherence,
    orient2Fold,
    orient4Fold,
  };
}

export function computeMotionDeltas(bytesA, bytesB, size) {
  const count = size * size;
  let rgbDiff = 0;
  let hiddenDiff = 0;
  for (let i = 0; i < count; i += 1) {
    const base = i * 12;
    for (let c = 0; c < 3; c += 1) {
      rgbDiff += Math.abs(
        byteToDisplayChannel(bytesA[base + c]) -
          byteToDisplayChannel(bytesB[base + c]),
      );
    }
    for (let c = 4; c < 12; c += 1) {
      hiddenDiff += Math.abs(bytesA[base + c] - bytesB[base + c]) / 255;
    }
  }
  return {
    motionRgbDelta: rgbDiff / (count * 3),
    motionHiddenDelta: hiddenDiff / (count * 8),
  };
}

export function classifyPatternTraits(stats, thresholds = PROVISIONAL_TRAIT_THRESHOLDS) {
  const hasSymmetry =
    Number.isFinite(stats.orient2Fold) && Number.isFinite(stats.orient4Fold);
  const orientScore = hasSymmetry
    ? Math.max(stats.orient2Fold, stats.orient4Fold)
    : (stats.localCoherence11 ?? stats.edgeAnisotropy ?? 0);
  const orientCutoff = hasSymmetry
    ? thresholds.directionalOrientSymmetry
    : thresholds.directionalLocalCoherence;
  const isDarkSparse = stats.darkShare >= thresholds.sparseDarkShare;
  const rescuedDirectional =
    isDarkSparse &&
    hasSymmetry &&
    orientScore >= thresholds.sparseDirectionalRescue;
  const form =
    isDarkSparse && !rescuedDirectional
      ? "sparse"
      : orientScore >= orientCutoff
        ? "directional"
        : "organic";

  const color =
    stats.meanLuma >= thresholds.brightMeanLuma ||
    stats.rawWhiteShare >= thresholds.brightRawWhiteShare
      ? "bright"
      : stats.meanSat <= thresholds.neutralMeanSat
        ? "neutral"
        : stats.meanSat >= thresholds.highChromaMeanSat
          ? "high_chroma"
          : "balanced";

  const motion =
    stats.motionRgbDelta >= thresholds.livelyRgbDelta ||
    stats.motionHiddenDelta >= thresholds.livelyHiddenDelta
      ? "lively"
      : "settled";

  const breaksW22 =
    stats.warpRgbClipJump >= thresholds.delicateWarpRgbClipJump ||
    stats.warpHiddenClipJump >= thresholds.delicateWarpHiddenClipJump ||
    stats.warpContrastRatio <= thresholds.delicateWarpContrastDrop ||
    Math.abs(stats.warpLumaShift) >= thresholds.delicateWarpLumaShift;
  const hasW40 = Number.isFinite(stats.warp40RgbClipJump);
  let warpTolerance;
  if (breaksW22) {
    warpTolerance = "delicate";
  } else if (hasW40) {
    const breaksW40 =
      stats.warp40RgbClipJump >= thresholds.delicateWarpRgbClipJump ||
      stats.warp40HiddenClipJump >= thresholds.delicateWarpHiddenClipJump ||
      stats.warp40ContrastRatio <= thresholds.delicateWarpContrastDrop ||
      Math.abs(stats.warp40LumaShift) >= thresholds.delicateWarpLumaShift;
    warpTolerance = breaksW40 ? "moderate" : "resilient";
  } else {
    const resilient =
      stats.warpRgbClipJump <= thresholds.resilientWarpRgbClipJump &&
      stats.warpHiddenClipJump <= thresholds.resilientWarpHiddenClipJump &&
      stats.warpContrastRatio >= thresholds.resilientWarpContrastDrop &&
      Math.abs(stats.warpLumaShift) <= thresholds.resilientWarpLumaShift;
    warpTolerance = resilient ? "resilient" : "moderate";
  }

  return { form, color, warpTolerance, motion };
}

export function mergePatternProfiles(
  existingProfiles = {},
  measuredEntries = {},
  { refreshStats = false } = {},
) {
  const merged = {};
  const keys = new Set([
    ...Object.keys(existingProfiles),
    ...Object.keys(measuredEntries),
  ]);
  for (const id of [...keys].sort()) {
    const existing = existingProfiles[id];
    const incoming = measuredEntries[id];
    if (existing?.source === "curated") {
      if (refreshStats && incoming?.stats) {
        merged[id] = {
          ...existing,
          stats: { ...incoming.stats },
        };
      } else {
        merged[id] = {
          ...existing,
          ...(existing.stats ? { stats: { ...existing.stats } } : {}),
        };
      }
      continue;
    }
    if (incoming) {
      merged[id] = {
        ...incoming,
        ...(existing?.note !== undefined && incoming.note === undefined
          ? { note: existing.note }
          : {}),
        stats: incoming.stats ? { ...incoming.stats } : null,
      };
    } else if (existing) {
      merged[id] = {
        ...existing,
        ...(existing.stats ? { stats: { ...existing.stats } } : {}),
      };
    }
  }
  return merged;
}

function serializeProfilesModule(profiles) {
  const entries = Object.entries(profiles).map(([id, entry]) => {
    const lines = [
      `  ${JSON.stringify(id)}: Object.freeze({`,
      `    form: ${JSON.stringify(entry.form)},`,
      `    color: ${JSON.stringify(entry.color)},`,
      `    warpTolerance: ${JSON.stringify(entry.warpTolerance)},`,
      `    motion: ${JSON.stringify(entry.motion)},`,
      `    source: ${JSON.stringify(entry.source)},`,
    ];
    if (entry.note !== undefined) lines.push(`    note: ${JSON.stringify(entry.note)},`);
    if (entry.stats) {
      lines.push("    stats: Object.freeze({");
      for (const [k, v] of Object.entries(entry.stats)) {
        lines.push(`      ${k}: ${JSON.stringify(v)},`);
      }
      lines.push("    }),");
    } else {
      lines.push("    stats: null,");
    }
    lines.push("  }),");
    return lines.join("\n");
  });
  return `/*
 * SPDX-License-Identifier: Apache-2.0
 * Neural Growth Pattern Trait Profiles (provisional until full 161-pattern review).
 *
 * Generated/updated by: node tools/probe-pattern-profiles.mjs
 * Entries marked source: "curated" (and any manual \`note\` fields) are preserved
 * across probe re-runs.
 */

// Provisional cutoffs pending the full 161-pattern distribution histogram.
export const PROVISIONAL_TRAIT_THRESHOLDS = Object.freeze(${JSON.stringify(
    PROVISIONAL_TRAIT_THRESHOLDS,
    null,
    2,
  )});

export const UNCLASSIFIED_PROFILE = Object.freeze({
  form: "unknown",
  color: "unknown",
  warpTolerance: "unknown",
  motion: "unknown",
  source: "unclassified",
  stats: null,
});

export const PATTERN_PROFILES = Object.freeze({
${entries.join("\n")}
});

export function getPatternProfile(patternId) {
  if (typeof patternId !== "string" || !patternId || patternId.startsWith("custom:")) {
    return UNCLASSIFIED_PROFILE;
  }
  return Object.hasOwn(PATTERN_PROFILES, patternId)
    ? PATTERN_PROFILES[patternId]
    : UNCLASSIFIED_PROFILE;
}
`;
}

function summarizeDistribution(entries) {
  const counts = { form: {}, color: {}, warpTolerance: {}, motion: {} };
  const numeric = {};
  for (const entry of Object.values(entries)) {
    for (const axis of Object.keys(counts)) {
      counts[axis][entry[axis]] = (counts[axis][entry[axis]] || 0) + 1;
    }
    for (const [k, v] of Object.entries(entry.stats || {})) {
      if (typeof v !== "number" || !Number.isFinite(v)) continue;
      (numeric[k] ||= []).push(v);
    }
  }
  const quantiles = {};
  for (const [k, vals] of Object.entries(numeric)) {
    const s = vals.slice().sort((a, b) => a - b);
    const q = (f) => round(s[Math.min(s.length - 1, Math.floor((s.length - 1) * f))], 4);
    quantiles[k] = { min: q(0), p10: q(0.1), p25: q(0.25), p50: q(0.5), p75: q(0.75), p90: q(0.9), max: q(1) };
  }
  const outliers = Object.entries(entries)
    .map(([id, entry]) => {
      const s = entry.stats || {};
      const score =
        Math.abs(s.warpLumaShift || 0) * 4 +
        (s.warpRgbClipJump || 0) * 6 +
        (s.warpHiddenClipJump || 0) * 4 +
        Math.max(0, 1 - (s.warpContrastRatio ?? 1)) * 3 +
        (s.rawWhiteShare || 0) * 2 +
        (s.darkShare || 0) * 1.5;
      return {
        id,
        score: round(score, 3),
        traits: `${entry.form}/${entry.color}/${entry.warpTolerance}/${entry.motion}`,
        stats: s,
      };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, 20);
  return { count: Object.keys(entries).length, counts, quantiles, outliers };
}

function packMatches(pattern, value) {
  const query = value.toLowerCase();
  return (
    pattern.pack.toLowerCase() === query ||
    path.basename(path.dirname(fileURLToPath(pattern.checkpointUrl))) === query
  );
}

async function main() {
  const { values } = parseArgs({
    options: {
      pack: { type: "string", multiple: true },
      id: { type: "string", multiple: true },
      limit: { type: "string" },
      size: { type: "string", default: "128" },
      hardware: { type: "boolean", default: false },
      resume: { type: "boolean", default: false },
      "dry-run": { type: "boolean", default: false },
      "refresh-stats": { type: "boolean", default: false },
      "probe-warp40": { type: "boolean", default: false },
      "reclassify-from": { type: "string" },
      "save-thumbs": { type: "string" },
      "write-profiles": { type: "boolean", default: false },
      "report-out": { type: "string" },
      help: { type: "boolean", default: false },
    },
    allowPositionals: false,
  });
  if (values.help) {
    console.log(
      "Usage: node tools/probe-pattern-profiles.mjs [options]\n" +
        "  --pack NAME             Filter by pack (repeatable)\n" +
        "  --id ID                 Filter by pattern ID (repeatable)\n" +
        "  --limit N               Max patterns to probe\n" +
        "  --size 64|128           Grid size (default 128)\n" +
        "  --hardware              Prefer host GPU WebGL2 instead of SwiftShader\n" +
        "  --resume                Skip IDs already present in --report-out or pattern-profiles.js\n" +
        "  --refresh-stats         Update stats only on source: 'curated' entries\n" +
        "  --probe-warp40          Also probe harmonicWarp: 0.40 alongside 0.22\n" +
        "  --reclassify-from PATH  Re-run classification offline from a saved report JSON (<1s)\n" +
        "  --save-thumbs DIR       Save 128x128 baseline native PNGs outside dist/\n" +
        "  --write-profiles        Merge measured entries into pattern-profiles.js\n" +
        "  --report-out PATH       Save JSON report (counts, quantiles, outliers, raw entries)\n" +
        "  --dry-run               Print plan without launching Chromium",
    );
    return;
  }
  if (values["reclassify-from"]) {
    const sourcePath = path.resolve(values["reclassify-from"]);
    const report = JSON.parse(await readFile(sourcePath, "utf8"));
    if (!report?.entries || typeof report.entries !== "object") {
      throw new Error(`Invalid report JSON (missing entries): ${sourcePath}`);
    }
    const reclassified = {};
    for (const [id, entry] of Object.entries(report.entries)) {
      if (entry?.source === "curated" || !entry?.stats) {
        reclassified[id] = entry;
        continue;
      }
      const traits = classifyPatternTraits(entry.stats);
      reclassified[id] = { ...entry, ...traits };
    }
    const summary = summarizeDistribution(reclassified);
    console.log(`Reclassified ${summary.count} pattern(s) from ${sourcePath}`);
    console.log("Distribution summary:", JSON.stringify(summary.counts));
    if (values["report-out"]) {
      const reportPath = path.resolve(values["report-out"]);
      await mkdir(path.dirname(reportPath), { recursive: true });
      await writeFile(
        reportPath,
        JSON.stringify(
          {
            ...report,
            reclassifiedAt: new Date().toISOString(),
            summary,
            entries: reclassified,
          },
          null,
          2,
        ) + "\n",
      );
      console.log(`Wrote updated report to ${reportPath}`);
    }
    if (values["write-profiles"]) {
      const merged = mergePatternProfiles(PATTERN_PROFILES, reclassified, {
        refreshStats: Boolean(values["refresh-stats"]),
      });
      await writeFile(defaultProfilesPath, serializeProfilesModule(merged));
      console.log(`Wrote ${Object.keys(merged).length} profile(s) to ${defaultProfilesPath}`);
    }
    return;
  }
  const thumbsDir = values["save-thumbs"] ? path.resolve(values["save-thumbs"]) : null;
  if (thumbsDir) await mkdir(thumbsDir, { recursive: true });
  const size = Number(values.size);
  if (![64, 128].includes(size)) throw new Error("--size must be 64 or 128.");
  const limit = values.limit ? Number(values.limit) : Infinity;
  if (values.limit && (!Number.isInteger(limit) || limit < 1)) {
    throw new Error("--limit must be a positive integer.");
  }

  let existingReport = {};
  if (values.resume && values["report-out"]) {
    try {
      const prev = JSON.parse(await readFile(path.resolve(values["report-out"]), "utf8"));
      if (prev?.entries && typeof prev.entries === "object") existingReport = prev.entries;
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }

  let selected = PATTERNS.filter(
    (pattern) =>
      (!values.id || values.id.includes(pattern.id)) &&
      (!values.pack || values.pack.some((p) => packMatches(pattern, p))),
  );
  if (values.id) {
    for (const id of values.id) {
      if (!PATTERNS.some((p) => p.id === id)) throw new Error(`Unknown pattern ID: ${id}`);
    }
  }
  if (values.resume) {
    selected = selected.filter(
      (p) =>
        !Object.hasOwn(existingReport, p.id) &&
        !(Object.hasOwn(PATTERN_PROFILES, p.id) && (PATTERN_PROFILES[p.id].source === "curated" ? !values["refresh-stats"] : true)),
    );
  }
  selected = selected.slice(0, limit);
  console.log(`Selected ${selected.length} pattern(s) at ${size}x${size} (${values.hardware ? "hardware" : "swiftshader"}).`);
  if (values["dry-run"] || selected.length === 0) return;

  const { chromium } = await import("playwright");
  const { createStaticServer } = await import("../server.mjs");
  const server = await createStaticServer(projectRoot);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  let browser;
  const measured = { ...existingReport };
  const mismatches = [];
  const startedAt = Date.now();
  try {
    const launchArgs = values.hardware
      ? ["--no-sandbox", "--ignore-gpu-blocklist"]
      : [
          "--no-sandbox",
          "--use-gl=angle",
          "--use-angle=swiftshader",
          "--enable-unsafe-swiftshader",
          "--ignore-gpu-blocklist",
        ];
    browser = await chromium.launch({
      headless: true,
      executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || "/usr/bin/chromium-browser",
      args: launchArgs,
    });
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/assets/diagnostics/probe.html`);

    const renderer = await page.evaluate(() => {
      const c = document.createElement("canvas");
      const gl = c.getContext("webgl2");
      if (!gl) return "NO_WEBGL2";
      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      return dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    });
    console.log(`WebGL2 renderer: ${renderer}`);

    for (let idx = 0; idx < selected.length; idx += 1) {
      const pattern = selected[idx];
      const rawCheckpoint = JSON.parse(await readFile(pattern.checkpointUrl, "utf8"));
      const validated = validateCheckpoint(rawCheckpoint);
      if (validated.id !== pattern.id) {
        throw new Error(`Checkpoint identity mismatch: ${pattern.id} vs ${validated.id}`);
      }
      if (pattern.startup) {
        for (const k of ["seedState", "noiseStd", "seed", "previewSteps"]) {
          if (pattern.startup[k] !== validated.startup[k]) {
            mismatches.push({ id: pattern.id, field: k, catalog: pattern.startup[k], checkpoint: validated.startup[k] });
          }
        }
      }
      // Match live app (neural-growth.js:1724, 2261): seed comes from catalog startup when present,
      // while seedState/noiseStd come from validated checkpoint JSON.
      const effectiveSeed = pattern.startup?.seed ?? validated.startup.seed;
      const t0 = Date.now();
      const rawResult = await page.evaluate(
        async ({ raw, size, probeWarp40, saveThumb, effectiveSeed }) => {
          const { TextureNcaRuntime } = await import("/assets/js/models/neural-growth/runtime.js");
          const { ResonanceConfig } = await import("/assets/js/models/neural-growth/resonance-config.js");
          const { validateCheckpoint } = await import("/assets/js/models/neural-growth/reference.js");

          const model = validateCheckpoint(raw);
          let runtime = window.__probeRuntime;
          if (!runtime || runtime.size !== size || runtime.lost || runtime.disposed) {
            runtime?.dispose();
            runtime = new TextureNcaRuntime({ model, size, seed: effectiveSeed });
            window.__probeRuntime = runtime;
          } else {
            const gl = runtime.gl;
            for (let i = 0; i < 2; i += 1) {
              const layer = model.layers[i];
              const target = runtime.weights[i];
              const expectedW = layer.shape[1] / 4;
              const expectedH = layer.shape[0];
              if (target.width !== expectedW || target.height !== expectedH) {
                throw new Error(`Weight texture mismatch for ${model.id}`);
              }
              gl.bindTexture(gl.TEXTURE_2D, target.texture);
              gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, expectedW, expectedH, gl.RGBA, gl.UNSIGNED_BYTE, layer.weights);
            }
            runtime.model = model;
            runtime.resonance = null;
            runtime.waveTime = 0;
            runtime.noiseTime = 0;
            runtime.perceptionPhaseAccumulator = 0;
            runtime.lastPerceptionPhase = 0;
            runtime.clearEchoHistory();
            runtime.restart(effectiveSeed);
          }

          const off = new ResonanceConfig({ enabled: false });
          const warmupSteps = model.startup.previewSteps || 96;
          runtime.step(warmupSteps, { resonance: off });
          const s0 = runtime.readState();
          let thumbDataUrl = null;
          if (saveThumb) {
            const thumbCanvas = document.createElement("canvas");
            thumbCanvas.width = 128;
            thumbCanvas.height = 128;
            runtime.draw(thumbCanvas, "native", 1);
            thumbDataUrl = thumbCanvas.toDataURL("image/png");
          }
          const s0Meta = {
            steps: runtime.steps,
            waveTime: runtime.waveTime,
            noiseTime: runtime.noiseTime,
            perceptionPhaseAccumulator: runtime.perceptionPhaseAccumulator,
          };

          // Capture exact random() sequence during control branch so warp branch(es) share identical 50% masks.
          const origRandom = runtime.layout.random;
          const recorded = [];
          runtime.layout.random = () => {
            const v = origRandom();
            recorded.push(v);
            return v;
          };
          runtime.step(16, { resonance: off });
          const s1 = runtime.readState();
          runtime.step(48, { resonance: off });
          const ctrl64 = runtime.readState();
          runtime.layout.random = origRandom;

          const runWarpBranch = (harmonicWarp) => {
            runtime.writeState(new Uint8Array(s0), { resetHistory: true });
            runtime.steps = s0Meta.steps;
            runtime.waveTime = s0Meta.waveTime;
            runtime.noiseTime = s0Meta.noiseTime;
            runtime.perceptionPhaseAccumulator = s0Meta.perceptionPhaseAccumulator;
            let cursor = 0;
            runtime.layout.random = () => recorded[cursor++];
            runtime.step(64, {
              resonance: new ResonanceConfig({ enabled: true, harmonicWarp }),
            });
            runtime.layout.random = origRandom;
            return runtime.readState();
          };

          const warp22 = runWarpBranch(0.22);
          const warp40 = probeWarp40 ? runWarpBranch(0.4) : null;
          const glError = runtime.gl.getError();

          return {
            glError,
            warmupSteps,
            thumbDataUrl,
            s0: Array.from(s0),
            s1: Array.from(s1),
            ctrl64: Array.from(ctrl64),
            warp22: Array.from(warp22),
            warp40: warp40 ? Array.from(warp40) : null,
          };
        },
        {
          raw: rawCheckpoint,
          size,
          probeWarp40: Boolean(values["probe-warp40"]),
          saveThumb: Boolean(thumbsDir),
          effectiveSeed,
        },
      );

      if (thumbsDir && rawResult.thumbDataUrl) {
        await writeFile(
          path.join(thumbsDir, `${pattern.id}.png`),
          Buffer.from(rawResult.thumbDataUrl.replace(/^data:image\/png;base64,/, ""), "base64"),
        );
      }

      if (rawResult.glError !== 0) {
        throw new Error(`WebGL error ${rawResult.glError} on ${pattern.id}`);
      }
      const s0 = Uint8Array.from(rawResult.s0);
      const s1 = Uint8Array.from(rawResult.s1);
      const ctrl64 = Uint8Array.from(rawResult.ctrl64);
      const warp22 = Uint8Array.from(rawResult.warp22);
      const baseMetrics = computeStateMetrics(s0, size);
      const motion = computeMotionDeltas(s0, s1, size);
      const ctrlMetrics = computeStateMetrics(ctrl64, size);
      const warp22Metrics = computeStateMetrics(warp22, size);

      const stats = {
        meanLuma: round(baseMetrics.meanLuma),
        lumaStd: round(baseMetrics.lumaStd),
        meanSat: round(baseMetrics.meanSat),
        darkShare: round(baseMetrics.darkShare),
        alphaIdleShare: round(baseMetrics.alphaIdleShare),
        rawWhiteShare: round(baseMetrics.rawWhiteShare),
        rawBlackShare: round(baseMetrics.rawBlackShare),
        localCoherence5: round(baseMetrics.localCoherence5),
        localCoherence11: round(baseMetrics.localCoherence11),
        edgeAnisotropy: round(baseMetrics.edgeAnisotropy),
        globalCoherence: round(baseMetrics.globalCoherence),
        orient2Fold: round(baseMetrics.orient2Fold),
        orient4Fold: round(baseMetrics.orient4Fold),
        motionRgbDelta: round(motion.motionRgbDelta),
        motionHiddenDelta: round(motion.motionHiddenDelta),
        warpLumaShift: round(warp22Metrics.meanLuma - ctrlMetrics.meanLuma),
        warpContrastRatio: round(
          ctrlMetrics.lumaStd > 1e-6 ? warp22Metrics.lumaStd / ctrlMetrics.lumaStd : 1,
        ),
        warpRgbClipJump: round(warp22Metrics.rawRgbClipShare - ctrlMetrics.rawRgbClipShare),
        warpHiddenClipJump: round(warp22Metrics.hiddenClipShare - ctrlMetrics.hiddenClipShare),
      };
      if (rawResult.warp40) {
        const warp40Metrics = computeStateMetrics(Uint8Array.from(rawResult.warp40), size);
        stats.warp40LumaShift = round(warp40Metrics.meanLuma - ctrlMetrics.meanLuma);
        stats.warp40ContrastRatio = round(
          ctrlMetrics.lumaStd > 1e-6 ? warp40Metrics.lumaStd / ctrlMetrics.lumaStd : 1,
        );
        stats.warp40RgbClipJump = round(warp40Metrics.rawRgbClipShare - ctrlMetrics.rawRgbClipShare);
        stats.warp40HiddenClipJump = round(warp40Metrics.hiddenClipShare - ctrlMetrics.hiddenClipShare);
      }

      const traits = classifyPatternTraits(stats);
      measured[pattern.id] = {
        ...traits,
        source: "measured",
        stats,
      };
      const elapsedMs = Date.now() - t0;
      console.log(
        `[${idx + 1}/${selected.length} ${elapsedMs}ms] ${pattern.id}: ${traits.form}/${traits.color}/${traits.warpTolerance}/${traits.motion} ` +
          `c5=${stats.localCoherence5} c11=${stats.localCoherence11} glob=${stats.globalCoherence} C2=${stats.orient2Fold} C4=${stats.orient4Fold} ` +
          `luma=${stats.meanLuma} sat=${stats.meanSat} dRGB=${stats.motionRgbDelta} ` +
          `w22=(ΔL=${stats.warpLumaShift}, cr=${stats.warpContrastRatio}, cRGB=${stats.warpRgbClipJump}, cH=${stats.warpHiddenClipJump})` +
          (stats.warp40RgbClipJump !== undefined
            ? ` w40=(ΔL=${stats.warp40LumaShift}, cr=${stats.warp40ContrastRatio}, cRGB=${stats.warp40RgbClipJump}, cH=${stats.warp40HiddenClipJump})`
            : ""),
      );
      if (values["report-out"]) {
        const reportPath = path.resolve(values["report-out"]);
        await mkdir(path.dirname(reportPath), { recursive: true });
        await writeFile(
          reportPath,
          JSON.stringify(
            {
              generatedAt: new Date().toISOString(),
              renderer,
              size,
              elapsedSeconds: round((Date.now() - startedAt) / 1000, 1),
              startupMismatches: mismatches,
              summary: summarizeDistribution(measured),
              entries: measured,
            },
            null,
            2,
          ) + "\n",
        );
      }
    }

    await page.evaluate(() => window.__probeRuntime?.dispose());
    const summary = summarizeDistribution(measured);
    console.log("\nDistribution summary:", JSON.stringify(summary.counts));
    if (mismatches.length) {
      console.log("Startup mismatches between catalog and checkpoint JSON:", mismatches);
    }
    console.log(`Total elapsed: ${((Date.now() - startedAt) / 1000).toFixed(1)}s`);
    if (values["write-profiles"]) {
      const merged = mergePatternProfiles(PATTERN_PROFILES, measured, {
        refreshStats: Boolean(values["refresh-stats"]),
      });
      await writeFile(defaultProfilesPath, serializeProfilesModule(merged));
      console.log(`Wrote ${Object.keys(merged).length} profile(s) to ${defaultProfilesPath}`);
    }
  } finally {
    await browser?.close();
    await new Promise((resolve, reject) =>
      server.close((error) => (error ? reject(error) : resolve())),
    );
  }
}

if (import.meta.url === pathToFileURL(process.argv[1] || "").href) {
  main().catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
