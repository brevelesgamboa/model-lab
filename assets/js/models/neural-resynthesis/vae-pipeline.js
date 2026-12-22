import { strictWebGpuSessionOptions } from "./session-pipeline.js";
import {
  mapLatentScaling,
  posteriorMean,
  toFloat32,
  toTensorData,
} from "./tensor-utils.js";
import { prepareGraphBytes } from "./posterior-mean.js";
export const neuralAbort = () =>
  new DOMException("Neural operation cancelled.", "AbortError");
const shape = (entry) => entry?.dims ?? entry?.shape;
function tensorSpec(entry, dims) {
  return (
    entry &&
    typeof entry.name === "string" &&
    entry.name.length > 0 &&
    ["float16", "float32"].includes(entry.dtype) &&
    shape(entry)?.join(",") === dims
  );
}
export function validateVaeArtifacts(manifest, profile = "vae_roundtrip") {
  if (profile !== "vae_roundtrip") {
    const error = new Error("Full Denoise is pending Milestone B2.");
    error.code = "FULL_DENOISE_PENDING";
    throw error;
  }
  if (manifest?.version !== 2)
    throw new Error(
      "Revalidate this legacy pack as version 2 before neural execution.",
    );
  const references = manifest.profiles?.[profile]?.artifacts;
  if (!references)
    throw new Error("The pack does not provide the VAE Round-Trip profile.");
  const get = (role) =>
    manifest.artifacts.find(
      (a) => a.id === references[role] && a.kind === "graph",
    );
  const encoder = get("vae_encoder"),
    decoder = get("vae_decoder");
  if (!encoder || !decoder)
    throw new Error(
      "The VAE profile requires both encoder and decoder graphs.",
    );
  for (const graph of [encoder, decoder])
    if (
      !Array.isArray(graph.contract?.inputs) ||
      graph.contract.inputs.length !== 1 ||
      !Array.isArray(graph.contract.outputs) ||
      graph.contract.outputs.length !== 1
    )
      throw new Error(
        "A verified single-input/single-output VAE tensor contract is required.",
      );
  const ei = encoder.contract.inputs[0],
    eo = encoder.contract.outputs[0],
    di = decoder.contract.inputs[0],
    dout = decoder.contract.outputs[0];
  if (
    !tensorSpec(ei, "1,3,512,512") ||
    !(tensorSpec(eo, "1,4,64,64") || tensorSpec(eo, "1,8,64,64")) ||
    !tensorSpec(di, "1,4,64,64") ||
    !tensorSpec(dout, "1,3,512,512")
  )
    throw new Error(
      "The VAE graph contract must accept fixed 512×512 images and 64×64 latents.",
    );
  if (
    encoder.contract.imageRange !== "minus-one-to-one" ||
    decoder.contract.imageRange !== "minus-one-to-one"
  )
    throw new Error(
      "The VAE image normalization contract must explicitly declare minus-one-to-one.",
    );
  // Check scaling/representation before allocating a GPU session.
  mapLatentScaling(
    new Float32Array([0]),
    encoder.scaling ?? {},
    decoder.scaling ?? {},
  );
  posteriorMean(
    new Float32Array(shape(eo).reduce((a, b) => a * b, 1)),
    shape(eo),
    encoder.scaling.representation,
  );
  // Profile references establish logical roles even in local manifests that
  // omit the optional artifact.role field. Keep cached manifest objects intact.
  return {
    encoder: { ...encoder, role: "vae_encoder" },
    decoder: { ...decoder, role: "vae_decoder" },
  };
}
export function validateSessionContract(session, contract) {
  for (const [kind, expected] of [
    ["input", contract.inputs],
    ["output", contract.outputs],
  ]) {
    const names = session[`${kind}Names`],
      metadata = session[`${kind}Metadata`];
    if (
      !Array.isArray(names) ||
      names.length !== expected.length ||
      expected.some((e, i) => names[i] !== e.name)
    )
      throw new Error(`Unexpected VAE ${kind} tensor names.`);
    for (const spec of expected) {
      const actual = Array.isArray(metadata)
        ? metadata.find((m) => m.name === spec.name)
        : metadata?.[spec.name];
      const actualShape = actual?.shape ?? actual?.dimensions;
      if (
        !actual ||
        actual.type !== spec.dtype ||
        !Array.isArray(actualShape) ||
        actualShape.length !== shape(spec).length ||
        actualShape.some(
          (v, i) => typeof v === "number" && v !== shape(spec)[i],
        )
      )
        throw new Error(
          `Unexpected VAE ${kind} tensor metadata: ${spec.name}.`,
        );
    }
  }
}
// Sequential sessions deliberately have zero encoder/decoder residency overlap.
// All inputs/outputs and session releases are owned here; source file buffers
// are never posted to the UI thread.
export function createVaePipeline({ loader, getRuntime, onProgress } = {}) {
  let selection,
    environment,
    active,
    verboseLogging = false,
    closed = false,
    epoch = 0,
    disposal;
  const check = (token) => {
    if (closed || token !== epoch) throw neuralAbort();
  };
  async function ownedOperation(fn) {
    if (closed) throw neuralAbort();
    if (active) throw new Error("A neural operation is already running.");
    const task = Promise.resolve().then(fn);
    active = task;
    try {
      return await task;
    } finally {
      if (active === task) active = null;
    }
  }
  async function execute(graph, floatData, token, context) {
    check(token);
    const { runtime, device } = environment;
    let session, input, outputs;
    try {
      onProgress?.({ phase: "loading-session", role: graph.role ?? graph.id });
      let model = new Uint8Array(
        await (
          await loader.readArtifact(selection.id, graph.path)
        ).arrayBuffer(),
      );
      model = await prepareGraphBytes(model, graph);
      const externalData = [];
      for (const sidecar of graph.externalData ?? []) {
        check(token);
        externalData.push({
          path: sidecar.location,
          data: new Uint8Array(
            await (
              await loader.readArtifact(selection.id, sidecar.path)
            ).arrayBuffer(),
          ),
        });
      }
      check(token);
      const role = graph.role ?? graph.id,
        sessionOptions = strictWebGpuSessionOptions(
          externalData,
          device,
          graph,
          { verboseLogging },
        );
      if (verboseLogging)
        Object.assign(sessionOptions, {
          logSeverityLevel: 0,
          logVerbosityLevel: 1,
          logId: `neural-resynthesis:${role}`,
        });
      onProgress?.({
        phase: "session-create",
        role,
        requestId: context.requestId ?? null,
        passId: context.passId ?? null,
        ...(sessionOptions.freeDimensionOverrides
          ? {
              freeDimensionOverrides: {
                ...sessionOptions.freeDimensionOverrides,
              },
            }
          : {}),
      });
      try {
        session = await runtime.InferenceSession.create(model, sessionOptions);
        environment.observeDevice?.(runtime.env?.webgpu?.device);
      } catch (error) {
        environment.observeDevice?.(runtime.env?.webgpu?.device);
        // A cancellation during session creation must not turn a stale failure
        // into a provider failure or trigger Shader Baseline fallback.
        check(token);
        if (
          error?.name === "AbortError" ||
          ["STALE_REPLY", "NEURAL_CANCELLED"].includes(error?.code)
        )
          throw error;
        const failure =
            error instanceof Error
              ? error
              : Object.assign(new Error(error?.message ?? String(error)), {
                  ...(typeof error?.name === "string"
                    ? { name: error.name }
                    : {}),
                  ...(error?.code !== undefined ? { code: error.code } : {}),
                }),
          annotation = {
            failedRole: role,
            failedStage: "session-create",
            requestId: context.requestId ?? null,
            passId: context.passId ?? null,
            sourceSha256: graph.source?.sha256 ?? null,
            transformIdentity: graph.contract.transform?.kind ?? null,
          };
        Object.assign(failure, annotation);
        onProgress?.({
          phase: "session-create-failed",
          role,
          ...annotation,
          message: failure.message,
        });
        throw failure;
      }
      model = null;
      check(token);
      validateSessionContract(session, graph.contract);
      const inputSpec = graph.contract.inputs[0],
        outputSpec = graph.contract.outputs[0];
      input = new runtime.Tensor(
        inputSpec.dtype,
        toTensorData(floatData, inputSpec.dtype),
        shape(inputSpec),
      );
      onProgress?.({
        phase: "running",
        role: graph.role ?? graph.id,
        inputMetadata: session.inputMetadata,
        outputMetadata: session.outputMetadata,
      });
      outputs = await session.run({ [inputSpec.name]: input });
      check(token);
      const tensor = outputs[outputSpec.name];
      if (
        !tensor ||
        tensor.type !== outputSpec.dtype ||
        tensor.dims?.join(",") !== shape(outputSpec).join(",")
      )
        throw new Error(`Unexpected VAE output tensor: ${outputSpec.name}.`);
      const data =
        typeof tensor.getData === "function"
          ? await tensor.getData()
          : tensor.data;
      check(token);
      // Copy out before releasing the session and tensor GPU backing.
      return toFloat32(data, outputSpec.dtype).slice();
    } finally {
      const cleanupErrors = [];
      try {
        for (const tensor of new Set([
          ...Object.values(outputs ?? {}),
          input,
        ])) {
          try {
            await tensor?.dispose?.();
          } catch (error) {
            cleanupErrors.push(error);
          }
        }
      } finally {
        if (session) {
          try {
            onProgress?.({
              phase: "releasing-session",
              role: graph.role ?? graph.id,
            });
          } catch (error) {
            cleanupErrors.push(error);
          }
          try {
            await session.release();
          } catch (error) {
            cleanupErrors.push(error);
          }
        }
      }
      if (cleanupErrors.length)
        throw Object.assign(
          new AggregateError(cleanupErrors, "VAE resource cleanup failed."),
          { code: "NEURAL_CLEANUP_FAILED" },
        );
    }
  }
  return {
    initialize({
      packId,
      profile = "vae_roundtrip",
      verboseLogging: enableVerboseLogging = false,
    }) {
      return ownedOperation(async () => {
        if (selection) throw new Error("VAE pipeline is already initialized.");
        const token = epoch,
          record = await loader.inspect(packId);
        check(token);
        if (!record?.verified || !record.executionReady)
          throw new Error("A verified, executable version 2 pack is required.");
        const graphs = validateVaeArtifacts(record.manifest, profile);
        verboseLogging = enableVerboseLogging === true;
        environment = await getRuntime({ verboseLogging });
        check(token);
        if (
          !environment.device &&
          environment.deviceOwner !== "onnxruntime-web"
        )
          throw new Error(
            "An ORT-owned or validated WebGPU device environment is required.",
          );
        selection = { id: record.id, ...graphs };
        return {
          profile,
          adapter: environment.adapterInfo,
          deviceOwner: environment.deviceOwner ?? null,
          contracts: {
            encoder: graphs.encoder.contract,
            decoder: graphs.decoder.contract,
          },
          scaling: {
            encoder: graphs.encoder.scaling,
            decoder: graphs.decoder.scaling,
          },
        };
      });
    },
    getDeviceDiagnostics() {
      return environment?.getDeviceDiagnostics?.() ?? null;
    },
    roundTrip(input, context = {}) {
      return ownedOperation(async () => {
        if (!selection) throw new Error("VAE pipeline is not initialized.");
        const token = epoch;
        if (!(input instanceof Float32Array) || input.length !== 3 * 512 * 512)
          throw new Error("Round-Trip input must be float32 [1,3,512,512].");
        const { encoder, decoder } = selection;
        const encoded = await execute(encoder, input, token, context);
        check(token);
        const latent = posteriorMean(
          encoded,
          shape(encoder.contract.outputs[0]),
          encoder.scaling.representation,
        );
        const scaled = mapLatentScaling(
          latent,
          encoder.scaling,
          decoder.scaling,
        );
        const result = await execute(decoder, scaled, token, context);
        check(token);
        return result;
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
          /* Await release after failure/cancellation. */
        }
        if (
          environment?.device &&
          environment.deviceOwner !== "onnxruntime-web"
        )
          environment.device.destroy();
        environment = null;
        selection = null;
      })());
    },
  };
}
