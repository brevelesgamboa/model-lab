import test from "node:test";
import assert from "node:assert/strict";
import { verifyArtifactHead } from "../../tools/verify-resynthesis-delivery.mjs";

const file = {
  path: "vae/model.onnx",
  url: "https://huggingface.co/example/model/resolve/0123456789012345678901234567890123456789/vae/model.onnx",
  bytes: 123,
  sha256: "a".repeat(64),
};

test("HEAD delivery verifier records redirects and CORS without fetching model bodies or leaking signed query strings", async () => {
  const requests = [];
  const result = await verifyArtifactHead(file, {
    origin: "http://localhost:8787",
    fetchImpl: async (url, options) => {
      requests.push({ url: String(url), options });
      if (requests.length === 1)
        return new Response(null, {
          status: 302,
          headers: {
            location: "https://cas-bridge.xethub.hf.co/object?signature=secret",
          },
        });
      return new Response(null, {
        headers: {
          "access-control-allow-origin": "*",
          "content-length": "123",
          "accept-ranges": "bytes",
          etag: '"abc"',
          "access-control-expose-headers": "Content-Length, ETag",
        },
      });
    },
  });
  assert.equal(requests.length, 2);
  assert.ok(
    requests.every(
      (item) =>
        item.options.method === "HEAD" && item.options.redirect === "manual",
    ),
  );
  assert.ok(
    requests.every(
      (item) => item.options.headers.Origin === "http://localhost:8787",
    ),
  );
  assert.equal(result.chain[1].acceptRanges, "bytes");
  assert.deepEqual(result.issues, []);
  assert.equal(JSON.stringify(result).includes("secret"), false);
});

test("HEAD verifier reports missing browser CORS and byte mismatch, and blocks insecure redirects", async () => {
  const result = await verifyArtifactHead(file, {
    origin: "https://example.github.io",
    fetchImpl: async () =>
      new Response(null, { headers: { "content-length": "999" } }),
  });
  assert.equal(result.issues.length, 2);
  await assert.rejects(
    verifyArtifactHead(file, {
      origin: "https://example.github.io",
      fetchImpl: async () =>
        new Response(null, {
          status: 302,
          headers: { location: "http://insecure.example/object" },
        }),
    }),
    /HTTPS/,
  );
});
