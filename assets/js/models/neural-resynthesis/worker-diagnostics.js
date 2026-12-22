const LOG_LEVELS = ["log", "info", "warn", "error", "debug"];
const ORT_SEVERITIES = new Set(["I", "V", "W", "E", "F"]);
const ORT_SEVERITY_PATTERN = /\[([IVWEF]):onnxruntime:/i;
const ANSI_PATTERN = /\u001b\[[0-9;:]*m/g;
const MAX_LOG_LINES = 400;
const MAX_PLACEMENT_LINES = 40;
const MAX_LINE_LENGTH = 8192;
const MAX_UNCAPTURED_ERRORS = 20;
const PLACEMENT_PATTERN =
  /All nodes placed|MemcpyTransformer|WebGpuExecutionProvider|CPUExecutionProvider/i;
const ERROR_FIELDS = [
  "failedRole",
  "failedStage",
  "requestId",
  "passId",
  "sourceSha256",
  "transformIdentity",
];

export function parseOrtSeverity(message) {
  const match = String(message ?? "")
    .replace(ANSI_PATTERN, "")
    .match(ORT_SEVERITY_PATTERN);
  return match ? match[1].toUpperCase() : null;
}

export function isVerboseResynthesisLogging(
  search = globalThis.location?.search || "",
) {
  return new URLSearchParams(search).get("resynthesisLog") === "verbose";
}

// Inspect bounded previews without evaluating getters or copying tensor data.
function consoleValue(value, depth = 0, seen = new Set()) {
  if (typeof value === "string") return value.slice(0, MAX_LINE_LENGTH);
  if (value === null || typeof value !== "object") return String(value);
  if (seen.has(value)) return "[Circular]";
  seen.add(value);
  if (value instanceof Error)
    return `${value.name}: ${value.message}`.slice(0, MAX_LINE_LENGTH);
  if (ArrayBuffer.isView(value))
    return `${value.constructor.name}(${value.length ?? value.byteLength})`;
  if (value instanceof ArrayBuffer) return `ArrayBuffer(${value.byteLength})`;
  if (depth >= 3) return "[Object]";
  const parts = [];
  for (const key of Object.keys(value).slice(0, 30)) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    parts.push(
      `${key}: ${
        descriptor && "value" in descriptor
          ? consoleValue(descriptor.value, depth + 1, seen)
          : "[Getter]"
      }`,
    );
  }
  return `{${parts.join(", ")}}`.slice(0, MAX_LINE_LENGTH);
}

export function createWorkerConsoleCapture({
  consoleRef = globalThis.console,
  enabled = false,
  maxLines = MAX_LOG_LINES,
  maxLineLength = MAX_LINE_LENGTH,
} = {}) {
  const limit = Math.max(1, Math.min(MAX_LOG_LINES, Math.trunc(maxLines) || 1));
  const lineLimit = Math.max(
    1,
    Math.min(MAX_LINE_LENGTH, Math.trunc(maxLineLength) || 1),
  );
  const lines = [],
    placementLines = [],
    wrappers = [];
  let captureEnabled = enabled === true;
  for (const level of LOG_LEVELS) {
    const original = consoleRef?.[level];
    if (typeof original !== "function") continue;
    const wrapper = function (...args) {
      if (captureEnabled) {
        try {
          const message = args
            .slice(0, 30)
            .map((value) => consoleValue(value))
            .join(" ")
            .slice(0, lineLimit);
          // level is the console METHOD, not ORT's [I/V/W/E/F:...] severity.
          // ORT can print informational/warning messages through console.error.
          const entry = {
            level,
            ortSeverity: parseOrtSeverity(message),
            message,
          };
          lines.push(entry);
          if (lines.length > limit) lines.shift();
          if (PLACEMENT_PATTERN.test(message)) {
            placementLines.push({ ...entry });
            if (placementLines.length > MAX_PLACEMENT_LINES)
              placementLines.shift();
          }
        } catch {
          // Diagnostics must never interfere with ORT or normal console output.
        }
      }
      return Reflect.apply(original, this, args);
    };
    consoleRef[level] = wrapper;
    wrappers.push({ level, original, wrapper });
  }
  return {
    setEnabled(value) {
      captureEnabled = value === true;
      if (!captureEnabled) {
        lines.length = 0;
        placementLines.length = 0;
      }
    },
    snapshot() {
      return lines.map((line) => ({ ...line }));
    },
    placementSnapshot() {
      return placementLines.map((line) => ({ ...line }));
    },
    restore() {
      for (const { level, original, wrapper } of wrappers)
        if (consoleRef[level] === wrapper) consoleRef[level] = original;
    },
  };
}

function sanitizeUncapturedErrors(entries) {
  if (!Array.isArray(entries)) return [];
  return entries.slice(-MAX_UNCAPTURED_ERRORS).map((entry) => ({
    atMs: Number.isFinite(entry?.atMs) ? entry.atMs : null,
    type: String(entry?.type || "GPUError").slice(0, 128),
    message: String(entry?.message ?? "").slice(0, MAX_LINE_LENGTH),
  }));
}

function sanitizeDeviceLost(value) {
  if (!value || typeof value !== "object") return null;
  return {
    atMs: Number.isFinite(value.atMs) ? value.atMs : null,
    reason: value.reason == null ? null : String(value.reason).slice(0, 128),
    message: String(value.message ?? "").slice(0, MAX_LINE_LENGTH),
  };
}

function sanitizeLogLines(entries, maxLines) {
  if (!Array.isArray(entries)) return [];
  return entries.slice(-maxLines).map((line) => {
    const message = String(line.message || "").slice(0, MAX_LINE_LENGTH);
    const rawSeverity =
      typeof line.ortSeverity === "string"
        ? line.ortSeverity.toUpperCase()
        : null;
    return {
      level: String(line.level || "log"),
      ortSeverity: ORT_SEVERITIES.has(rawSeverity)
        ? rawSeverity
        : parseOrtSeverity(message),
      message,
    };
  });
}

export function serializeNeuralError(error, context = {}) {
  const result = {
    name: error?.name || "Error",
    code: error?.code || "NEURAL_ERROR",
    message: error?.message || String(error),
  };
  for (const field of ERROR_FIELDS) {
    const value = error?.[field] !== undefined ? error[field] : context[field];
    if (value !== undefined) result[field] = value;
  }
  const uncapturedErrors =
    error?.uncapturedErrors ?? context.uncapturedErrors ?? [];
  const deviceLost =
    error?.deviceLost !== undefined
      ? error.deviceLost
      : (context.deviceLost ?? null);
  const deviceOwner =
    error?.deviceOwner !== undefined
      ? error.deviceOwner
      : (context.deviceOwner ?? null);
  result.uncapturedErrors = sanitizeUncapturedErrors(uncapturedErrors);
  result.deviceLost = sanitizeDeviceLost(deviceLost);
  result.deviceOwner =
    deviceOwner == null ? null : String(deviceOwner).slice(0, 64);
  result.verboseLogging =
    (error?.verboseLogging ?? context.verboseLogging) === true;
  result.ortLogs = result.verboseLogging
    ? sanitizeLogLines(error?.ortLogs ?? context.ortLogs, MAX_LOG_LINES)
    : [];
  result.placementLogs = result.verboseLogging
    ? sanitizeLogLines(
        error?.placementLogs ?? context.placementLogs,
        MAX_PLACEMENT_LINES,
      )
    : [];
  return result;
}
