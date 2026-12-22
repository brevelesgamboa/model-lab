// Keep console transport separate from severity encoded inside an ORT message.
export function createSmokeConsoleMonitor() {
  let inShaderDump = false;
  const counts = {
    messages: 0,
    ortErrors: 0,
    validationErrors: 0,
    consoleErrors: 0,
  };
  return {
    capture(consoleMethod, message) {
      counts.messages++;
      const text = String(message).replace(/\u001b\[[0-9;:]*m/g, "");
      const wasShaderDump = inShaderDump;
      const start = /=== WebGPU Shader code [^\n]* Start ===/.test(text);
      const end = /=== WebGPU Shader code [^\n]* End ===/.test(text);
      if (start) inShaderDump = true;
      if (end) inShaderDump = false;
      // Search the ENTIRE message on EVERY channel before any exclusion.
      if (/\[(?:E|F):[^\]]*\]/i.test(text)) {
        counts.ortErrors++;
        return { kind: "ort", consoleMethod, message: text };
      }
      if (
        /(?:Web)?GPUValidationError\b|\bvalidation[\s_-]+(?:error|failed|failure)\b|\[Invalid\b/i.test(
          text,
        )
      ) {
        counts.validationErrors++;
        return { kind: "validation", consoleMethod, message: text };
      }
      if (wasShaderDump || start || end || !text.trim()) return null;
      if (
        /^\s*(?:\d{4}-\d{2}-\d{2}[^\n]*?)?\[(?:I|V|W):onnxruntime:/i.test(text)
      )
        return null;
      if (consoleMethod !== "error") return null;
      counts.consoleErrors++;
      return { kind: "console", consoleMethod, message: text };
    },
    snapshot() {
      return { ...counts };
    },
  };
}

export function assertCleanDeviceDiagnostics(
  diagnostics,
  label = "diagnostics",
) {
  if (
    !Array.isArray(diagnostics?.uncapturedErrors) ||
    diagnostics.uncapturedErrors.length ||
    diagnostics.deviceLost !== null
  ) {
    throw new Error(
      `${label}: device diagnostics are not clean: ${JSON.stringify({
        uncapturedErrors: diagnostics?.uncapturedErrors,
        deviceLost: diagnostics?.deviceLost,
      })}`,
    );
  }
  if (diagnostics.failedNeuralAttempt)
    assertCleanDeviceDiagnostics(
      diagnostics.failedNeuralAttempt,
      `${label}.failedNeuralAttempt`,
    );
}
