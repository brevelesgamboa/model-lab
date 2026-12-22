import test from "node:test";
import assert from "node:assert/strict";
import {
  POSTERIOR_MEAN_TRANSFORM,
  prepareGraphBytes,
  rewritePosteriorMeanGraph,
} from "../../assets/js/models/neural-resynthesis/posterior-mean.js";
const hex = (value) => Uint8Array.from(Buffer.from(value, "hex"));
const random = hex(
  "0a192f436f6e7374616e744f6653686170655f6f75747075745f30121a2f52616e646f6d4e6f726d616c4c696b655f6f75747075745f301a112f52616e646f6d4e6f726d616c4c696b65221052616e646f6d4e6f726d616c4c696b652a0c0a0564747970651801a00102",
);
const constant = hex(
  "121a2f52616e646f6d4e6f726d616c4c696b655f6f75747075745f301a1a2f4d6f64656c4c6162506f73746572696f724d65616e5a65726f2208436f6e7374616e742a150a0b76616c75655f666c6f61741500000000a00101",
);
const concat = (...values) =>
  Uint8Array.from(values.flatMap((value) => [...value]));
function varint(value) {
  const result = [];
  do {
    const byte = value % 128;
    value = Math.floor(value / 128);
    result.push(byte | (value ? 128 : 0));
  } while (value);
  return result;
}
const field = (number, bytes) =>
  concat(varint(number * 8 + 2), varint(bytes.length), bytes);
const text = (value) => new TextEncoder().encode(value);
function model(nodes = [random], extra = new Uint8Array(260).fill(31)) {
  return concat(
    [8, 8],
    field(2, text("immutable producer")),
    field(
      7,
      concat(
        field(2, text("graph")),
        ...nodes.map((node) => field(1, node)),
        field(5, extra),
      ),
    ),
    field(14, [8, 13]),
  );
}
const artifact = () => ({
  role: "vae_encoder",
  source: { sha256: POSTERIOR_MEAN_TRANSFORM.sourceSHA256 },
  contract: { transform: { ...POSTERIOR_MEAN_TRANSFORM } },
});
test("the narrow posterior-mean rewrite replaces only the pinned random node, preserving unrelated graph/model bytes", () => {
  const source = model(),
    original = source.slice(),
    actual = rewritePosteriorMeanGraph(source),
    expected = model([constant]);
  assert.deepEqual(actual, expected);
  assert.deepEqual(source, original);
  assert.notEqual(actual.buffer, source.buffer);
  // Constant value_float uses fixed32 little-endian IEEE 754 zero, not a shape
  // allocation. ONNX Mul broadcasts that scalar onto posterior stddev.
  assert.ok(
    Buffer.from(actual).includes(Buffer.from("1500000000a00101", "hex")),
  );
});
test("protobuf graph and node lengths are updated across varint length boundaries", () => {
  for (const size of [0, 5, 127, 128, 16360, 16384]) {
    const padding = new Uint8Array(size).fill(42);
    assert.deepEqual(
      rewritePosteriorMeanGraph(model([random], padding)),
      model([constant], padding),
    );
  }
});
test("rewriting rejects changed, absent, duplicate, or already adapted random nodes", () => {
  const modified = random.slice();
  modified[modified.length - 1] ^= 1;
  for (const nodes of [[modified], [], [random, random], [constant]])
    assert.throws(() => rewritePosteriorMeanGraph(model(nodes)), {
      code: "GRAPH_TRANSFORM_MISMATCH",
    });
  assert.throws(
    () =>
      rewritePosteriorMeanGraph(
        concat(field(7, field(1, random)), field(7, field(1, random))),
      ),
    { code: "GRAPH_TRANSFORM_MISMATCH" },
  );
});
test("malformed or truncated ONNX wire data fails closed", () => {
  for (const bytes of [
    new Uint8Array(),
    hex("3a80"),
    hex("3a7f00"),
    hex("3a0100"),
    hex("3a010b"),
    new Uint8Array([255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]),
  ])
    assert.throws(() => rewritePosteriorMeanGraph(bytes), {
      code: "GRAPH_TRANSFORM_MISMATCH",
    });
});
test("graph preparation leaves artifacts without an explicit transform unchanged", async () => {
  const source = model();
  assert.equal(
    await prepareGraphBytes(source, { role: "vae_decoder" }),
    source,
  );
  assert.equal(await prepareGraphBytes(source.buffer, {}), source.buffer);
});
test("execution preparation cannot opt arbitrary sources or transform digests into the pinned adaptation", async () => {
  const source = model(),
    mutations = [
      (a) => {
        a.role = "vae_decoder";
      },
      (a) => {
        a.source.sha256 = "0".repeat(64);
      },
      (a) => {
        a.contract.transform.sourceSHA256 = "0".repeat(64);
      },
      (a) => {
        a.contract.transform.derivedSHA256 = "0".repeat(64);
      },
      (a) => {
        a.contract.transform.kind = "untrusted-transform";
      },
    ];
  for (const mutate of mutations) {
    const candidate = artifact();
    mutate(candidate);
    await assert.rejects(prepareGraphBytes(source, candidate), {
      code: "GRAPH_TRANSFORM_MISMATCH",
    });
  }
  await assert.rejects(prepareGraphBytes(source, artifact()), {
    code: "GRAPH_TRANSFORM_MISMATCH",
  });
});
