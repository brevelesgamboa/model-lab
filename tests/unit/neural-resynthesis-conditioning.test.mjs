import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import {
  BUILTIN_CONDITIONING_CONTRACT,
  BUILTIN_CONDITIONING_IDS,
  BUILTIN_CONDITIONING_MANIFEST_URL,
  conditioningTensorPacket,
  loadBuiltinConditioning,
} from "../../assets/js/models/neural-resynthesis/builtin-conditioning.js";

const assetRoot = new URL(
  "../../assets/embeddings/neural-resynthesis/",
  import.meta.url,
);
const manifest = JSON.parse(
  await readFile(new URL("manifest.json", assetRoot), "utf8"),
);
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");

test("bundled CLIP outputs have pinned provenance, exact bytes and finite float32 values", async () => {
  assert.equal(manifest.conditioningContractId, BUILTIN_CONDITIONING_CONTRACT);
  assert.equal(
    manifest.source.commitSHA,
    "a310400909a293a7a937a54854910ed06469192b",
  );
  assert.equal(
    manifest.source.artifacts.find(
      (item) => item.repoPath === "text_encoder.onnx",
    ).bytes,
    246275486,
  );
  assert.deepEqual(
    manifest.presets.map((item) => item.id),
    BUILTIN_CONDITIONING_IDS,
  );
  let total = 0;
  const checksums = new Set();
  for (const preset of manifest.presets) {
    const bytes = await readFile(new URL(preset.path, assetRoot));
    assert.equal(bytes.length, 236544);
    assert.equal(digest(bytes), preset.sha256);
    const packet = conditioningTensorPacket(preset.id, bytes, preset.sha256);
    assert.equal(packet.dtype, "float32");
    assert.deepEqual(packet.dimensions, [1, 77, 768]);
    assert.equal(packet.data.length, 59136);
    assert.ok(packet.data.every(Number.isFinite));
    assert.ok(packet.data.some((value) => value !== 0));
    assert.equal(preset.inputIds.length, 77);
    assert.equal(preset.inputIds[0], 49406);
    assert.equal(preset.inputIds.at(-1), 49407);
    total += bytes.length;
    checksums.add(preset.sha256);
  }
  assert.equal(total, 946176);
  assert.equal(checksums.size, 4);
});

test("Empty Prompt is the actual empty CLIP sequence output and owns transferable bytes", async () => {
  const preset = manifest.presets.find((item) => item.id === "empty-prompt");
  assert.equal(preset.prompt, "");
  assert.deepEqual(preset.inputIds, [49406, ...Array(76).fill(49407)]);
  assert.equal(
    preset.sha256,
    "62beb902cce96251eeae6ce8e162ff6466923fa2852b248214e3f9dcf30c0c1e",
  );
  const bytes = await readFile(new URL(preset.path, assetRoot));
  const first = conditioningTensorPacket(preset.id, bytes, preset.sha256);
  const second = conditioningTensorPacket(preset.id, bytes, preset.sha256);
  const original = second.data[0];
  first.data[0] = 0;
  assert.equal(second.data[0], original);
  assert.notEqual(first.data.buffer, second.data.buffer);
  assert.throws(
    () => conditioningTensorPacket(preset.id, bytes.subarray(4), preset.sha256),
    /checksum/,
  );
  const corrupt = bytes.slice();
  corrupt[corrupt.length - 1] ^= 1;
  assert.throws(
    () => conditioningTensorPacket(preset.id, corrupt, preset.sha256),
    /checksum/,
  );
});

test("conditioning provider loads only a selected small tensor and resolves project subpaths", async () => {
  assert.equal(
    BUILTIN_CONDITIONING_MANIFEST_URL.pathname.endsWith(
      "/assets/embeddings/neural-resynthesis/manifest.json",
    ),
    true,
  );
  const requests = [];
  const url = new URL(
    "https://example.org/model-lab/assets/embeddings/neural-resynthesis/manifest.json",
  );
  const packet = await loadBuiltinConditioning("neutral", {
    manifestUrl: url,
    fetchImpl: async (request) => {
      requests.push(String(request));
      if (String(request) === url.href) return Response.json(manifest);
      return new Response(await readFile(new URL("neutral.f32", assetRoot)));
    },
  });
  assert.equal(packet.presetId, "neutral");
  assert.deepEqual(requests, [url.href, new URL("neutral.f32", url).href]);
  assert.ok(requests.every((request) => !request.includes("text_encoder")));
});

test("conditioning provider rejects an incompatible manifest, corrupt tensor and cancellation", async () => {
  let fetchedTensor = false;
  await assert.rejects(
    loadBuiltinConditioning("neutral", {
      fetchImpl: async () =>
        Response.json({
          ...manifest,
          conditioningContractId: "different-clip",
        }),
    }),
    /contract/,
  );
  await assert.rejects(
    loadBuiltinConditioning("neutral", {
      fetchImpl: async (request) => {
        if (String(request).endsWith("manifest.json"))
          return Response.json(manifest);
        fetchedTensor = true;
        return new Response(new Uint8Array(236544));
      },
    }),
    /checksum/,
  );
  assert.equal(fetchedTensor, true);
  const aborted = new AbortController();
  aborted.abort();
  await assert.rejects(
    loadBuiltinConditioning("neutral", {
      signal: aborted.signal,
      fetchImpl: () => assert.fail("Cancelled provider must not fetch."),
    }),
    { name: "AbortError" },
  );
});

test("offline generator requires explicit source files and is absent from build scripts", async () => {
  const generator = await readFile(
    new URL("../../tools/generate-resynthesis-embeddings.py", import.meta.url),
    "utf8",
  );
  const pkg = JSON.parse(
    await readFile(new URL("../../package.json", import.meta.url), "utf8"),
  );
  assert.ok(generator.includes('os.environ["HF_HUB_OFFLINE"] = "1"'));
  assert.ok(
    generator.includes('parser.add_argument("--encoder", required=True'),
  );
  assert.equal(
    Object.values(pkg.scripts).some((command) =>
      command.includes("generate-resynthesis-embeddings"),
    ),
    false,
  );
});
