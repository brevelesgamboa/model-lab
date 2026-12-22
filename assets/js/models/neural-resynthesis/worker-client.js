export function isNeuralCancellation(error) {
  return (
    error?.name === "AbortError" ||
    ["STALE_REPLY", "NEURAL_CANCELLED"].includes(error?.code)
  );
}
function closeFrame(message) {
  message?.frame?.close?.();
  message?.bitmap?.close?.();
}
export function neuralWorkerUrl(base = import.meta.url) {
  return new URL("./neural.worker.js", base);
}
export class NeuralWorkerClient {
  constructor({
    workerFactory = (url) => new Worker(url, { type: "module" }),
    workerUrl = neuralWorkerUrl(),
    onProgress,
    onDeviceEvent,
    timeoutMs = 120_000,
  } = {}) {
    this.worker = workerFactory(workerUrl);
    this.onProgress = onProgress;
    this.onDeviceEvent = onDeviceEvent;
    this.timeoutMs = timeoutMs;
    this.pending = new Map();
    this.sequence = 0;
    this.closed = false;
    this.worker.addEventListener("message", ({ data }) => {
      if (data?.type === "uncapturederror") {
        this.onDeviceEvent?.({
          type: "uncapturederror",
          requestId: data.id ?? null,
          entry: data.error ?? null,
        });
        return;
      }
      if (data?.type === "device-lost") {
        const deviceLost = data.error?.deviceLost ?? {
          atMs: data.error?.atMs ?? null,
          reason: data.error?.reason ?? null,
          message: data.error?.message || "WebGPU device lost.",
        };
        this.onDeviceEvent?.({
          type: "device-lost",
          requestId: data.id ?? null,
          deviceLost,
          uncapturedErrors: data.error?.uncapturedErrors,
          deviceOwner: data.error?.deviceOwner,
        });
        if (this.pending.size) {
          const error = Object.assign(
            new Error(data.error?.message || "WebGPU device lost."),
            {
              code: "DEVICE_LOST",
              deviceLost,
              ...(data.error?.uncapturedErrors !== undefined
                ? { uncapturedErrors: data.error.uncapturedErrors }
                : {}),
              ...(data.error?.deviceOwner !== undefined
                ? { deviceOwner: data.error.deviceOwner }
                : {}),
            },
          );
          this._rejectAll(error);
        }
        return;
      }
      const request = this.pending.get(data?.id);
      if (!request) {
        closeFrame(data);
        return;
      }
      if (data.type === "progress") {
        this.onProgress?.({ ...data.progress, requestId: data.id });
        return;
      }
      this.pending.delete(data.id);
      clearTimeout(request.timer);
      if (data.type === "error") {
        const error = Object.assign(
          new Error(data.error?.message || "Neural worker failed."),
          data.error,
        );
        request.reject(error);
      } else request.resolve(data);
    });
    this.worker.addEventListener("error", (event) =>
      this._rejectAll(
        Object.assign(
          new Error(event.message || "Neural worker could not start."),
          { code: "WORKER_ERROR" },
        ),
      ),
    );
    this.worker.addEventListener("messageerror", () =>
      this._rejectAll(
        Object.assign(
          new Error("Neural worker message could not be decoded."),
          { code: "WORKER_MESSAGE_ERROR" },
        ),
      ),
    );
  }
  _rejectAll(error, preserveRelease = false) {
    for (const [id, pending] of this.pending) {
      if (preserveRelease && pending.type === "dispose") continue;
      this.pending.delete(id);
      clearTimeout(pending.timer);
      pending.reject(error);
    }
  }
  request(type, payload = {}, transfer = []) {
    if (this.closed && type !== "dispose")
      return Promise.reject(
        new DOMException("Neural worker is closed.", "AbortError"),
      );
    const id = ++this.sequence;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(
          Object.assign(new Error(`Neural worker ${type} timed out.`), {
            code:
              type === "dispose"
                ? "NEURAL_RELEASE_UNCONFIRMED"
                : "WORKER_TIMEOUT",
          }),
        );
      }, this.timeoutMs);
      this.pending.set(id, { type, resolve, reject, timer });
      try {
        this.worker.postMessage({ ...payload, id, type }, transfer);
      } catch (error) {
        clearTimeout(timer);
        this.pending.delete(id);
        reject(error);
      }
    });
  }
  initialize(options) {
    return this.request("initialize", options);
  }
  async roundTrip(frame, options = {}) {
    try {
      return await this.request("run", { frame, ...options }, [frame]);
    } catch (error) {
      frame.close?.();
      throw error;
    }
  }
  async fullDenoise(frame, options = {}) {
    try {
      return await this.request("run", { frame, ...options }, [frame]);
    } catch (error) {
      frame.close?.();
      throw error;
    }
  }
  cancel() {
    if (this.closed) return;
    this._rejectAll(
      new DOMException("Neural operation cancelled.", "AbortError"),
      true,
    );
    try {
      this.worker.postMessage({ type: "cancel", id: ++this.sequence });
    } catch {
      // Disposal still attempts an acknowledged release after a transport fault.
    }
  }
  dispose() {
    if (this.disposal) return this.disposal;
    this.cancel();
    this.closed = true;
    return (this.disposal = (async () => {
      try {
        const reply = await this.request("dispose");
        if (reply.type !== "disposed")
          throw Object.assign(
            new Error("Neural worker release was not acknowledged."),
            { code: "NEURAL_RELEASE_UNCONFIRMED" },
          );
      } catch (error) {
        if (error.code === "NEURAL_RELEASE_UNCONFIRMED") throw error;
        throw Object.assign(
          new Error("Neural worker release could not be confirmed.", {
            cause: error,
          }),
          { code: "NEURAL_RELEASE_UNCONFIRMED" },
        );
      } finally {
        this.worker.terminate();
        this._rejectAll(
          new DOMException("Neural worker disposed.", "AbortError"),
        );
      }
    })());
  }
}
