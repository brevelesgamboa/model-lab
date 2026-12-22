import { Sha256 } from "./sha256.js";

export const BUILTIN_CONDITIONING_CONTRACT =
  "sd15-clip-vit-l14-dreamshaper8-lcm-a310400-f32-v1";
export const BUILTIN_CONDITIONING_IDS = Object.freeze([
  "neutral",
  "weathered-natural",
  "micro-detail",
  "empty-prompt",
]);
export const BUILTIN_CONDITIONING_MANIFEST_URL = new URL(
  "../../../embeddings/neural-resynthesis/manifest.json",
  import.meta.url,
);
const DIMENSIONS = [1, 77, 768];
const BYTES = 236544;

// This is the provider boundary for B2 and future live prompts. The recipient
// owns a fresh typed array; transferring its buffer cannot detach a cache entry.
export function conditioningTensorPacket(presetId, bytes, expectedSha256) {
  if (!BUILTIN_CONDITIONING_IDS.includes(presetId))
    throw new Error("Unknown bundled conditioning preset.");
  const source = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (
    source.byteLength !== BYTES ||
    !/^[a-f0-9]{64}$/.test(expectedSha256 || "") ||
    new Sha256().update(source).digestHex() !== expectedSha256
  )
    throw new Error("Conditioning byte count or checksum does not match.");
  const view = new DataView(
    source.buffer,
    source.byteOffset,
    source.byteLength,
  );
  const data = new Float32Array(BYTES / 4);
  for (let index = 0; index < data.length; index++) {
    data[index] = view.getFloat32(index * 4, true);
    if (!Number.isFinite(data[index]))
      throw new Error("Conditioning contains a non-finite value.");
  }
  return {
    version: 1,
    conditioningContractId: BUILTIN_CONDITIONING_CONTRACT,
    kind: "embedding",
    presetId,
    dtype: "float32",
    dimensions: [...DIMENSIONS],
    data,
  };
}

// Deliberately lazy. Round-Trip does not request these files or a text encoder.
export async function loadBuiltinConditioning(
  presetId,
  {
    signal,
    fetchImpl = globalThis.fetch,
    manifestUrl = BUILTIN_CONDITIONING_MANIFEST_URL,
  } = {},
) {
  if (!BUILTIN_CONDITIONING_IDS.includes(presetId))
    throw new Error("Unknown bundled conditioning preset.");
  signal?.throwIfAborted();
  const manifestResponse = await fetchImpl(manifestUrl, { signal });
  if (!manifestResponse.ok)
    throw new Error("Conditioning manifest is unavailable.");
  const manifest = await manifestResponse.json();
  const preset = manifest.presets?.find((item) => item.id === presetId);
  if (
    manifest.version !== 1 ||
    manifest.conditioningContractId !== BUILTIN_CONDITIONING_CONTRACT ||
    !preset ||
    preset.path !== `${presetId}.f32` ||
    preset.dtype !== "float32" ||
    preset.byteOrder !== "little-endian" ||
    preset.bytes !== BYTES ||
    String(preset.dimensions) !== String(DIMENSIONS)
  )
    throw new Error("Bundled conditioning contract does not match.");
  const response = await fetchImpl(new URL(preset.path, manifestUrl), {
    signal,
  });
  if (!response.ok) throw new Error("Conditioning tensor is unavailable.");
  const bytes = await response.arrayBuffer();
  signal?.throwIfAborted();
  return conditioningTensorPacket(presetId, bytes, preset.sha256);
}
