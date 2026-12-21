const cancelled = () =>
  new DOMException("Neural operation cancelled.", "AbortError");
export function strictWebGpuSessionOptions(externalData = []) {
  return {
    executionProviders: ["webgpu"],
    extra: { session: { disable_cpu_ep_fallback: "1" } },
    ...(externalData.length
      ? {
          externalData: externalData.map(({ path, data }) => {
            if (
              typeof path !== "string" ||
              !path ||
              /[\\:%?#\u0000-\u001f]/.test(path) ||
              path.split("/").some((p) => !p || p === "." || p === "..") ||
              !(data instanceof Uint8Array || data instanceof ArrayBuffer)
            )
              throw new Error("Invalid external-data location or bytes.");
            return { path, data };
          }),
        }
      : {}),
  };
}
export function disposeTensorValues(outputs, excluded = new Set()) {
  for (const value of new Set(Object.values(outputs || {})))
    if (!excluded.has(value)) value?.dispose?.();
}
// Owns sessions, never inputs. Cancellation fences publication; release waits
// for active ORT execution, which cannot safely be interrupted by destroying it.
export function createSessionPipeline({
  getRuntime,
  enabled = false,
  onProgress,
} = {}) {
  const sessions = new Map();
  let epoch = 0,
    active = null,
    closed = false,
    disposal;
  const check = (token, signal) => {
    if (closed || token !== epoch || signal?.aborted) throw cancelled();
  };
  const release = async (collection) => {
    for (const session of collection.values()) {
      try {
        await session.release?.();
      } catch {
        /* Release remaining sessions. */
      }
    }
    collection.clear();
  };
  async function operation(fn) {
    if (!enabled) {
      const error = new Error(
        "Neural execution is unavailable in Milestone A. Use Shader Baseline.",
      );
      error.code = "NEURAL_UNAVAILABLE";
      throw error;
    }
    if (closed) throw cancelled();
    if (active) throw new Error("A neural operation is already running.");
    const task = Promise.resolve().then(fn);
    active = task;
    try {
      return await task;
    } finally {
      if (active === task) active = null;
    }
  }
  return {
    get status() {
      return {
        enabled,
        closed,
        busy: Boolean(active),
        roles: [...sessions.keys()],
      };
    },
    initialize(graphs, { signal } = {}) {
      return operation(async () => {
        if (sessions.size || !Array.isArray(graphs) || !graphs.length)
          throw new Error("Invalid session initialization.");
        const token = epoch,
          pending = new Map(),
          roles = new Set();
        check(token, signal);
        for (const graph of graphs) {
          if (
            !["unet", "vae_encoder", "vae_decoder", "upscaler"].includes(
              graph.role,
            ) ||
            roles.has(graph.role) ||
            !(
              graph.model instanceof Uint8Array ||
              graph.model instanceof ArrayBuffer
            ) ||
            !graph.model.byteLength
          )
            throw new Error("Invalid or duplicate graph.");
          roles.add(graph.role);
          strictWebGpuSessionOptions(graph.externalData);
        }
        try {
          const runtime = await getRuntime();
          check(token, signal);
          for (const graph of graphs) {
            check(token, signal);
            const session = await runtime.InferenceSession.create(
              graph.model,
              strictWebGpuSessionOptions(graph.externalData),
            );
            pending.set(graph.role, session);
            check(token, signal);
            onProgress?.({ phase: "session-ready", role: graph.role });
          }
          for (const [role, session] of pending) sessions.set(role, session);
          pending.clear();
          return [...sessions.keys()];
        } catch (error) {
          await release(pending);
          throw error;
        }
      });
    },
    run(role, feeds, { signal, runOptions } = {}) {
      return operation(async () => {
        const token = epoch;
        check(token, signal);
        const session = sessions.get(role);
        if (!session) throw new Error(`Session is not initialized: ${role}`);
        const outputs = await session.run(feeds, runOptions);
        try {
          check(token, signal);
        } catch (error) {
          disposeTensorValues(outputs, new Set(Object.values(feeds || {})));
          throw error;
        }
        return outputs;
      });
    },
    cancel() {
      epoch++;
    },
    dispose() {
      if (disposal) return disposal;
      closed = true;
      epoch++;
      return (disposal = (async () => {
        try {
          await active;
        } catch {
          /* Still release sessions after failure. */
        }
        await release(sessions);
      })());
    },
  };
}
