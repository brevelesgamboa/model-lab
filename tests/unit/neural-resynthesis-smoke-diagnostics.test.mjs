import test from "node:test";
import assert from "node:assert/strict";
import {
  assertCleanDeviceDiagnostics,
  createSmokeConsoleMonitor,
} from "../../verification/neural-resynthesis/smoke-diagnostics.mjs";

test("smoke scans ORT errors on all channels before shader and ANSI exclusions", () => {
  const monitor = createSmokeConsoleMonitor();
  const start = "=== WebGPU Shader code shader-1 Start ===";
  const end = "=== WebGPU Shader code shader-1 End ===";
  assert.equal(monitor.capture("error", start), null);
  for (const channel of ["log", "debug", "info", "warn", "error"]) {
    assert.equal(
      monitor.capture(
        channel,
        "\u001b[1;31m2026-12-22 [E:onnxruntime:, run] failed\u001b[0m",
      ).kind,
      "ort",
    );
    assert.equal(
      monitor.capture(
        channel,
        "2026-12-22 [W:onnxruntime:, run] warning\n[E:onnxruntime:, run] real error",
      ).kind,
      "ort",
    );
    assert.equal(
      monitor.capture(channel, "[F:onnxruntime:, run] fatal").kind,
      "ort",
    );
  }
  assert.equal(
    monitor.capture("error", "@compute @workgroup_size(64) fn main() {}"),
    null,
  );
  assert.equal(monitor.capture("error", end), null);
  assert.equal(
    monitor.capture("error", "ordinary error after shader dump").kind,
    "console",
  );
  assert.equal(monitor.snapshot().ortErrors, 15);
});

test("smoke catches validation failures inside shader dumps without flagging validationMode", () => {
  const monitor = createSmokeConsoleMonitor();
  monitor.capture("log", "=== WebGPU Shader code shader-2 Start ===");
  for (const message of [
    "GPUValidationError: invalid binding",
    "WebGPUValidationError: invalid texture",
    "Validation Error: bad command",
    "[Invalid CommandBuffer]",
    "wgpu_core::device validation failed",
    "GPU validation failure",
  ])
    assert.equal(monitor.capture("warn", message).kind, "validation", message);
  // Track an end marker even when an error shares the same message.
  assert.equal(
    monitor.capture(
      "log",
      "GPUValidationError\n=== WebGPU Shader code shader-2 End ===",
    ).kind,
    "validation",
  );
  assert.equal(monitor.capture("error", "ordinary error").kind, "console");
  assert.equal(monitor.capture("info", "validationMode:full"), null);
  for (const severity of ["I", "V", "W"]) {
    assert.equal(
      monitor.capture(
        "error",
        `\u001b[0;93m2026-12-22 12:00:00 [${severity}:onnxruntime:, run] harmless\u001b[0m`,
      ),
      null,
    );
  }
});

test("smoke independently requires clean, present device diagnostics for every snapshot", () => {
  assert.doesNotThrow(() =>
    assertCleanDeviceDiagnostics({ uncapturedErrors: [], deviceLost: null }),
  );
  for (const value of [
    {},
    { uncapturedErrors: [] },
    { deviceLost: null },
    { uncapturedErrors: [{ message: "bad binding" }], deviceLost: null },
    { uncapturedErrors: [], deviceLost: { reason: "unknown" } },
    {
      uncapturedErrors: [],
      deviceLost: null,
      failedNeuralAttempt: {
        uncapturedErrors: [],
        deviceLost: { reason: "lost" },
      },
    },
  ])
    assert.throws(
      () => assertCleanDeviceDiagnostics(value, "snapshot.json"),
      /snapshot.json.*not clean/,
    );
});
