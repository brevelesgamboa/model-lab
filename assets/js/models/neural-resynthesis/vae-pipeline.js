import { strictWebGpuSessionOptions } from "./session-pipeline.js";
import { isNeuralCancellation } from "./worker-client.js";
import {
  addNoise,
  buildAlphasCumprod,
  createSeededRng,
  lcmStep,
  resolvePassSeed,
  sampleGaussian,
  setLcmTimesteps,
} from "./lcm-scheduler.js";
import {
  mapLatentScaling,
  posteriorMean,
  toFloat32,
  toTensorData,
} from "./tensor-utils.js";
import { prepareGraphBytes } from "./posterior-mean.js";
const neuralAbort = () =>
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
  if (!["vae_roundtrip", "full_denoise"].includes(profile)) {
    const error = new Error(`Unsupported neural profile: ${profile}.`);
    error.code = "UNSUPPORTED_PROFILE";
    throw error;
  }
  if (manifest?.version !== 2)
    throw new Error(
      "Revalidate this legacy pack as version 2 before neural execution.",
    );
  const profileSpec = manifest.profiles?.[profile];
  const references = profileSpec?.artifacts;
  if (!references) {
    const error = new Error(
      profile === "full_denoise"
        ? "The selected pack does not provide the Full Denoise profile."
        : "The pack does not provide the VAE Round-Trip profile.",
    );
    error.code =
      profile === "full_denoise"
        ? "FULL_DENOISE_PACK_REQUIRED"
        : "MISSING_PROFILE";
    throw error;
  }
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
  let unet = null;
  if (profile === "full_denoise") {
    const rawUnet = get("unet");
    if (!rawUnet)
      throw new Error("The Full Denoise profile requires a UNet graph.");
    if (
      !Array.isArray(rawUnet.contract?.inputs) ||
      rawUnet.contract.inputs.length !== 3 ||
      !Array.isArray(rawUnet.contract?.outputs) ||
      rawUnet.contract.outputs.length !== 1
    )
      throw new Error(
        "A verified 3-input/1-output UNet tensor contract is required.",
      );
    const byName = (name) =>
      rawUnet.contract.inputs.find((entry) => entry.name === name);
    const sample = byName("sample"),
      timestep = byName("timestep"),
      hidden = byName("encoder_hidden_states"),
      out = rawUnet.contract.outputs[0];
    if (
      !tensorSpec(sample, "1,4,64,64") ||
      !tensorSpec(timestep, "1") ||
      !tensorSpec(hidden, "1,77,768") ||
      !tensorSpec(out, "1,4,64,64")
    )
      throw new Error(
        "The UNet graph contract must accept sample [1,4,64,64], timestep [1], and encoder_hidden_states [1,77,768].",
      );
    mapLatentScaling(
      new Float32Array([0]),
      encoder.scaling ?? {},
      rawUnet.scaling ?? {},
    );
    mapLatentScaling(
      new Float32Array([0]),
      rawUnet.scaling ?? {},
      decoder.scaling ?? {},
    );
    unet = { ...rawUnet, role: "unet" };
  }
  // Profile references establish logical roles even in local manifests that
  // omit the optional artifact.role field. Keep cached manifest objects intact.
  return {
    encoder: { ...encoder, role: "vae_encoder" },
    decoder: { ...decoder, role: "vae_decoder" },
    ...(unet ? { unet } : {}),
    requiresShaderF16: profileSpec.requiresShaderF16 === true,
    minBufferBytes: Number.isFinite(Number(profileSpec.minBufferBytes))
      ? Number(profileSpec.minBufferBytes)
      : 128 * 1024 * 1024,
  };
}
export function validateSessionContract(session, contract, roleLabel = "VAE") {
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
      throw new Error(`Unexpected ${roleLabel} ${kind} tensor names.`);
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
          `Unexpected ${roleLabel} ${kind} tensor metadata: ${spec.name}.`,
        );
    }
  }
}
// Sequential sessions deliberately have zero encoder/UNet/decoder residency
// overlap. All inputs/outputs and session releases are owned here; source file
// buffers are never posted to the UI thread. Only vae_encoder bytes are cached
// in worker memory for multi-pass runs and cleared unconditionally in dispose().
export function createVaePipeline({
  loader,
  getRuntime,
  onProgress,
  graphByteCache = new Map(),
} = {}) {
  let selection,
    environment,
    active,
    verboseLogging = false,
    closed = false,
    epoch = 0,
    disposal,
    fatalFailure,
    fatalCleanup;
  const check = (token) => {
    if (closed || token !== epoch) throw neuralAbort();
    if (fatalFailure) throw fatalFailure;
  };
  async function ownedOperation(fn) {
    if (closed) throw neuralAbort();
    if (fatalFailure) throw fatalFailure;
    if (active) throw new Error("A neural operation is already running.");
    const task = Promise.resolve().then(fn);
    active = task;
    try {
      return await task;
    } catch (error) {
      // fn owns session/tensor cleanup: its rejection follows awaited release.
      if (!isNeuralCancellation(error)) {
        fatalFailure ??= error;
        graphByteCache.clear();
      }
      throw error;
    } finally {
      if (active === task) active = null;
    }
  }
  async function withSession(graph, token, context, runWithSession) {
    check(token);
    const { runtime, device } = environment;
    const role = graph.role ?? graph.id;
    const roleLabel = role === "unet" ? "UNet" : "VAE";
    const cacheable = role === "vae_encoder";
    const cacheKey = `${selection.id}:${graph.id}:${graph.source?.sha256 ?? ""}:${graph.contract?.transform?.kind ?? ""}`;
    let session, operationError;
    try {
      const cached = cacheable && graphByteCache.has(cacheKey);
      onProgress?.({ phase: "loading-session", role, cached });
      let model;
      if (cached) {
        model = graphByteCache.get(cacheKey);
      } else {
        model = new Uint8Array(
          await (
            await loader.readArtifact(selection.id, graph.path)
          ).arrayBuffer(),
        );
        model = await prepareGraphBytes(model, graph);
        if (cacheable) graphByteCache.set(cacheKey, model);
      }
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
      const sessionOptions = strictWebGpuSessionOptions(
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
      validateSessionContract(session, graph.contract, roleLabel);
      return await runWithSession(session, runtime, role);
    } catch (error) {
      operationError = error;
      throw error;
    } finally {
      const cleanupErrors = [];
      if (session) {
        try {
          onProgress?.({
            phase: "releasing-session",
            role,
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
      if (cleanupErrors.length)
        throw Object.assign(
          new AggregateError(
            [...(operationError ? [operationError] : []), ...cleanupErrors],
            "VAE resource cleanup failed.",
          ),
          { code: "NEURAL_CLEANUP_FAILED" },
        );
    }
  }
  async function execute(graph, floatData, token, context) {
    return withSession(graph, token, context, async (session, runtime, role) => {
      const inputSpec = graph.contract.inputs[0],
        outputSpec = graph.contract.outputs[0];
      let input, outputs;
      const cleanupErrors = [];
      try {
        input = new runtime.Tensor(
          inputSpec.dtype,
          toTensorData(floatData, inputSpec.dtype),
          shape(inputSpec),
        );
        onProgress?.({
          phase: "running",
          role,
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
        for (const tensor of new Set([...Object.values(outputs ?? {}), input])) {
          try {
            await tensor?.dispose?.();
          } catch (error) {
            cleanupErrors.push(error);
          }
        }
        if (cleanupErrors.length)
          throw Object.assign(
            new AggregateError(cleanupErrors, "VAE resource cleanup failed."),
            { code: "NEURAL_CLEANUP_FAILED" },
          );
      }
    });
  }
  async function executeUnetLoop(
    graph,
    initialSample,
    conditioningData,
    timesteps,
    alphasCumprod,
    rng,
    token,
    context,
  ) {
    return withSession(graph, token, context, async (session, runtime, role) => {
      const byName = (name) =>
        graph.contract.inputs.find((entry) => entry.name === name);
      const sampleSpec = byName("sample"),
        timestepSpec = byName("timestep"),
        condSpec = byName("encoder_hidden_states"),
        outputSpec = graph.contract.outputs[0];
      let condTensor, operationError;
      const cleanupErrors = [];
      let sample = initialSample;
      try {
        condTensor = new runtime.Tensor(
          condSpec.dtype,
          toTensorData(conditioningData, condSpec.dtype),
          shape(condSpec),
        );
        for (let stepIndex = 0; stepIndex < timesteps.length; stepIndex++) {
          check(token);
          const timestep = timesteps[stepIndex];
          const isLast = stepIndex === timesteps.length - 1;
          const nextTimestep = isLast ? null : timesteps[stepIndex + 1];
          let sampleTensor, timestepTensor, outputs;
          try {
            sampleTensor = new runtime.Tensor(
              sampleSpec.dtype,
              toTensorData(sample, sampleSpec.dtype),
              shape(sampleSpec),
            );
            timestepTensor = new runtime.Tensor(
              timestepSpec.dtype,
              toTensorData(new Float32Array([timestep]), timestepSpec.dtype),
              shape(timestepSpec),
            );
            onProgress?.({
              phase: "running",
              role,
              step: stepIndex + 1,
              totalSteps: timesteps.length,
              timestep,
              inputMetadata: session.inputMetadata,
              outputMetadata: session.outputMetadata,
            });
            outputs = await session.run({
              [sampleSpec.name]: sampleTensor,
              [timestepSpec.name]: timestepTensor,
              [condSpec.name]: condTensor,
            });
            check(token);
            const tensor = outputs[outputSpec.name];
            if (
              !tensor ||
              tensor.type !== outputSpec.dtype ||
              tensor.dims?.join(",") !== shape(outputSpec).join(",")
            )
              throw new Error(
                `Unexpected UNet output tensor: ${outputSpec.name}.`,
              );
            const data =
              typeof tensor.getData === "function"
                ? await tensor.getData()
                : tensor.data;
            check(token);
            const noisePred = toFloat32(data, outputSpec.dtype).slice();
            const stepNoise = isLast
              ? null
              : sampleGaussian(sample.length, rng);
            sample = lcmStep({
              sample,
              noisePred,
              timestep,
              nextTimestep,
              noise: stepNoise,
              isLast,
              alphasCumprod,
            });
          } finally {
            for (const tensor of new Set([
              ...Object.values(outputs ?? {}),
              sampleTensor,
              timestepTensor,
            ])) {
              try {
                await tensor?.dispose?.();
              } catch (error) {
                cleanupErrors.push(error);
              }
            }
          }
          if (cleanupErrors.length) break;
        }
        return sample;
      } catch (error) {
        operationError = error;
        throw error;
      } finally {
        try {
          await condTensor?.dispose?.();
        } catch (error) {
          cleanupErrors.push(error);
        }
        if (cleanupErrors.length)
          throw Object.assign(
            new AggregateError(
              [...(operationError ? [operationError] : []), ...cleanupErrors],
              "UNet tensor cleanup failed.",
            ),
            { code: "NEURAL_CLEANUP_FAILED" },
          );
      }
    });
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
        environment = await getRuntime({
          verboseLogging,
          requiresShaderF16: graphs.requiresShaderF16,
          minBufferBytes: graphs.minBufferBytes,
        });
        check(token);
        if (
          !environment.device &&
          environment.deviceOwner !== "onnxruntime-web"
        )
          throw new Error(
            "An ORT-owned or validated WebGPU device environment is required.",
          );
        selection = { id: record.id, profile, ...graphs };
        return {
          profile,
          adapter: environment.adapterInfo,
          deviceOwner: environment.deviceOwner ?? null,
          contracts: {
            encoder: graphs.encoder.contract,
            ...(graphs.unet ? { unet: graphs.unet.contract } : {}),
            decoder: graphs.decoder.contract,
          },
          scaling: {
            encoder: graphs.encoder.scaling,
            ...(graphs.unet ? { unet: graphs.unet.scaling } : {}),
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
    fullDenoise(
      input,
      {
        conditioning,
        strength = 0.55,
        steps = 4,
        seed = 42,
        seedMode = "fixed",
        pass = 1,
        requestId = null,
        passId = pass,
      } = {},
    ) {
      return ownedOperation(async () => {
        if (!selection || !selection.unet)
          throw new Error("Full Denoise pipeline is not initialized.");
        const token = epoch;
        if (!(input instanceof Float32Array) || input.length !== 3 * 512 * 512)
          throw new Error("Full Denoise input must be float32 [1,3,512,512].");
        if (
          !conditioning ||
          !(conditioning.data instanceof Float32Array) ||
          conditioning.data.length !== 77 * 768
        )
          throw new Error(
            "Full Denoise requires float32 [1,77,768] conditioning.",
          );
        const schedule = setLcmTimesteps(steps, { strength });
        const resolvedSeed = resolvePassSeed(seed, seedMode, pass);
        const context = { requestId, passId };
        const { encoder, unet, decoder } = selection;
        const encoded = await execute(encoder, input, token, context);
        check(token);
        const latent = posteriorMean(
          encoded,
          shape(encoder.contract.outputs[0]),
          encoder.scaling.representation,
        );
        let decoderInput;
        if (schedule.bypass) {
          onProgress?.({
            phase: "unet-bypassed",
            role: "unet",
            reason: schedule.reason,
          });
          decoderInput = mapLatentScaling(
            latent,
            encoder.scaling,
            decoder.scaling,
          );
        } else {
          const alphasCumprod = buildAlphasCumprod();
          const rng = createSeededRng(resolvedSeed);
          const scaledLatent = mapLatentScaling(
            latent,
            encoder.scaling,
            unet.scaling,
          );
          const initNoise = sampleGaussian(scaledLatent.length, rng);
          const noisyLatent = addNoise(
            scaledLatent,
            initNoise,
            alphasCumprod[schedule.timesteps[0]],
          );
          const denoised = await executeUnetLoop(
            unet,
            noisyLatent,
            conditioning.data,
            schedule.timesteps,
            alphasCumprod,
            rng,
            token,
            context,
          );
          check(token);
          decoderInput = mapLatentScaling(
            denoised,
            unet.scaling,
            decoder.scaling,
          );
        }
        const image = await execute(decoder, decoderInput, token, context);
        check(token);
        return {
          image,
          lcm: {
            strength: Number(strength),
            steps: Number(steps),
            seedMode,
            seed: resolvedSeed,
            timesteps: [...schedule.timesteps],
            effectiveSteps: schedule.effectiveSteps,
            bypass: schedule.bypass,
            reason: schedule.reason,
          },
        };
      });
    },
    cancel() {
      epoch++;
    },
    fail(error) {
      // Separate fatal state from explicit cancellation: a user's Cancel must
      // still fence publication as AbortError, including a concurrent loss.
      fatalFailure ??= error;
      const pending = active;
      return (fatalCleanup ??= (async () => {
        try {
          await pending;
        } catch {
          /* The operation owns release; fatal cleanup only drops JS bytes. */
        }
        graphByteCache.clear();
      })());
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
        graphByteCache.clear();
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
