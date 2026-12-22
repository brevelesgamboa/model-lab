import { Sha256 } from "./sha256.js";

// This is a byte-pinned adaptation of the public SimianLuo encoder only. Its
// exported graph samples mean + std * RandomNormalLike. A scalar float zero
// broadcasts through that multiplication, exposing the deterministic mean.
// No VAE scaling is applied here and no other graph is eligible for rewriting.
export const POSTERIOR_MEAN_TRANSFORM = Object.freeze({
  kind: "simian-posterior-mean-v1",
  sourceSHA256:
    "f90150f8c77f4d7087939b1cbb74cc0fbcc2997b02559e750776cec0e210be52",
  derivedSHA256:
    "7e2952f35e5f6a74d8e210f08c5c9e6e1951cd5780a62ec5ccbc941ecb7ff611",
  sourceBytes: 136775724,
  derivedBytes: 136775707,
});
const fromHex = (value) =>
  Uint8Array.from(value.match(/../g), (byte) => Number.parseInt(byte, 16));
const ORIGINAL_NODE = fromHex(
  "0a192f436f6e7374616e744f6653686170655f6f75747075745f30121a2f52616e646f6d4e6f726d616c4c696b655f6f75747075745f301a112f52616e646f6d4e6f726d616c4c696b65221052616e646f6d4e6f726d616c4c696b652a0c0a0564747970651801a00102",
);
// onnx.helper.make_node('Constant', [], ['/RandomNormalLike_output_0'],
// name='/ModelLabPosteriorMeanZero', value_float=0.0), ONNX 1.22.0.
const CONSTANT_NODE = fromHex(
  "121a2f52616e646f6d4e6f726d616c4c696b655f6f75747075745f301a1a2f4d6f64656c4c6162506f73746572696f724d65616e5a65726f2208436f6e7374616e742a150a0b76616c75655f666c6f61741500000000a00101",
);
const decoder = new TextDecoder();
function mismatch(message) {
  const error = new Error(message);
  error.code = "GRAPH_TRANSFORM_MISMATCH";
  throw error;
}
function equal(a, b) {
  return a.length === b.length && a.every((value, index) => value === b[index]);
}
function varint(bytes, start, end) {
  let value = 0,
    multiplier = 1,
    position = start;
  for (let index = 0; index < 10 && position < end; index++) {
    const byte = bytes[position++];
    value += (byte & 127) * multiplier;
    if (!Number.isSafeInteger(value))
      mismatch("Unsupported ONNX varint range.");
    if (!(byte & 128)) return { value, position };
    multiplier *= 128;
  }
  mismatch("Malformed ONNX varint.");
}
function encodeVarint(value) {
  const result = [];
  do {
    const byte = value % 128;
    value = Math.floor(value / 128);
    result.push(byte | (value ? 128 : 0));
  } while (value);
  return new Uint8Array(result);
}
function* fields(bytes, start, end) {
  let position = start;
  while (position < end) {
    const offset = position,
      tag = varint(bytes, position, end);
    position = tag.position;
    const number = Math.floor(tag.value / 8),
      wire = tag.value % 8;
    if (number < 1) mismatch("Invalid ONNX field tag.");
    let payloadStart = position;
    if (wire === 0) position = varint(bytes, position, end).position;
    else if (wire === 1) position += 8;
    else if (wire === 5) position += 4;
    else if (wire === 2) {
      const length = varint(bytes, position, end);
      payloadStart = length.position;
      position = payloadStart + length.value;
    } else mismatch("Unsupported ONNX wire type.");
    if (position > end) mismatch("Truncated ONNX field.");
    yield {
      number,
      wire,
      start: offset,
      tagEnd: tag.position,
      payloadStart,
      end: position,
    };
  }
}
/** Narrow wire primitive, exported for small fixtures; execution uses the hash
 * checks in prepareGraphBytes before and after calling this function. */
export function rewritePosteriorMeanGraph(bytes) {
  if (!(bytes instanceof Uint8Array)) mismatch("Expected ONNX bytes.");
  const graphs = [...fields(bytes, 0, bytes.length)].filter(
    (field) => field.number === 7 && field.wire === 2,
  );
  if (graphs.length !== 1) mismatch("Expected exactly one ONNX graph.");
  const graph = graphs[0];
  let candidate = null,
    randomCount = 0;
  for (const node of fields(bytes, graph.payloadStart, graph.end))
    if (node.number === 1 && node.wire === 2) {
      const opTypes = [...fields(bytes, node.payloadStart, node.end)].filter(
        (field) => field.number === 4 && field.wire === 2,
      );
      if (opTypes.length !== 1) mismatch("Invalid ONNX node operator.");
      if (
        decoder.decode(
          bytes.subarray(opTypes[0].payloadStart, opTypes[0].end),
        ) === "RandomNormalLike"
      ) {
        randomCount++;
        if (!equal(bytes.subarray(node.payloadStart, node.end), ORIGINAL_NODE))
          mismatch("The random node differs from the pinned Simian encoder.");
        candidate = node;
      }
    }
  if (randomCount !== 1 || !candidate)
    mismatch("Expected the single pinned RandomNormalLike node.");
  const nodeLength = encodeVarint(CONSTANT_NODE.length),
    graphLength =
      graph.end -
      graph.payloadStart +
      candidate.tagEnd -
      candidate.start +
      nodeLength.length +
      CONSTANT_NODE.length -
      (candidate.end - candidate.start),
    graphLengthBytes = encodeVarint(graphLength);
  const pieces = [
    bytes.subarray(0, graph.tagEnd),
    graphLengthBytes,
    bytes.subarray(graph.payloadStart, candidate.tagEnd),
    nodeLength,
    CONSTANT_NODE,
    bytes.subarray(candidate.end),
  ];
  const result = new Uint8Array(
    pieces.reduce((size, piece) => size + piece.length, 0),
  );
  let position = 0;
  for (const piece of pieces) {
    result.set(piece, position);
    position += piece.length;
  }
  return result;
}
async function sha256(bytes) {
  const hash = new Sha256(),
    size = 4 * 1024 * 1024;
  for (let offset = 0; offset < bytes.length; offset += size) {
    hash.update(bytes.subarray(offset, offset + size));
    if (offset + size < bytes.length)
      await new Promise((resolve) => setTimeout(resolve, 0));
  }
  return hash.digestHex();
}
export async function prepareGraphBytes(input, artifact) {
  const transform = artifact?.contract?.transform;
  if (!transform) return input;
  if (transform.kind !== POSTERIOR_MEAN_TRANSFORM.kind)
    mismatch("Unsupported graph transform.");
  for (const key of ["sourceSHA256", "derivedSHA256"])
    if (
      transform[key] !== undefined &&
      transform[key] !== POSTERIOR_MEAN_TRANSFORM[key]
    )
      mismatch("Transform pins differ from the built-in verified adaptation.");
  if (
    artifact.role !== "vae_encoder" ||
    artifact.source?.sha256 !== POSTERIOR_MEAN_TRANSFORM.sourceSHA256
  )
    mismatch("This transform is restricted to the pinned Simian VAE encoder.");
  const bytes = input instanceof ArrayBuffer ? new Uint8Array(input) : input;
  if (
    !(bytes instanceof Uint8Array) ||
    bytes.length !== POSTERIOR_MEAN_TRANSFORM.sourceBytes ||
    (await sha256(bytes)) !== POSTERIOR_MEAN_TRANSFORM.sourceSHA256
  )
    mismatch("Encoder bytes do not match the pinned transform source.");
  const result = rewritePosteriorMeanGraph(bytes);
  if (
    result.length !== POSTERIOR_MEAN_TRANSFORM.derivedBytes ||
    (await sha256(result)) !== POSTERIOR_MEAN_TRANSFORM.derivedSHA256
  )
    mismatch("Adapted encoder does not match the pinned derived graph.");
  return result;
}
