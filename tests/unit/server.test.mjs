import test from "node:test";
import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { createStaticServer } from "../../server.mjs";

test("static server serves public assets and rejects private and encoded paths", async (context) => {
  const server = await createStaticServer(new URL("../../", import.meta.url));
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  context.after(
    () =>
      new Promise((resolve) => {
        server.close(resolve);
        server.closeAllConnections();
      }),
  );
  const base = "http://127.0.0.1:" + server.address().port;
  const response = await fetch(base + "/");
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("x-content-type-options"), "nosniff");
  for (const target of [
    "/LICENSE",
    "/assets/studies/neural-resynthesis/NOTICE.md",
    "/assets/embeddings/neural-resynthesis/NOTICE.md",
  ]) {
    const licenseResponse = await fetch(base + target);
    assert.equal(licenseResponse.status, 200, target);
    assert.equal(
      licenseResponse.headers.get("content-type"),
      "text/plain; charset=utf-8",
      target,
    );
    assert.ok((await licenseResponse.text()).length > 0, target);
  }
  for (const target of [
    "/models/digiface/NOTICE.txt",
    "/runtime-check.html",
    "/assets/studies/private.svg",
    "/.git/config",
    "/%2egit/config",
    "/tools/check.mjs",
    "/tools/offline-trainer/train_texture_nca.py",
    "/%74ools/check.mjs",
    "/node_modules/package.json",
    "/models/classic-googlenet/deploy.prototxt",
    "/missing",
  ]) {
    assert.equal((await fetch(base + target)).status, 404, target);
  }
  const sceneResponse = await fetch(
    base + "/assets/studies/neural-resynthesis/geometry.svg",
  );
  assert.equal(sceneResponse.status, 200);
  assert.equal(sceneResponse.headers.get("content-type"), "image/svg+xml");
  const embedding = await fetch(
    base + "/assets/embeddings/neural-resynthesis/empty-prompt.f32",
  );
  assert.equal(embedding.status, 200);
  assert.equal((await embedding.arrayBuffer()).byteLength, 77 * 768 * 4);
  const pyResponse = await fetch(
    base + "/assets/downloads/train_texture_nca.py",
  );
  assert.equal(pyResponse.status, 200);
  assert.match(pyResponse.headers.get("content-type") || "", /^text\//);
  assert.match(await pyResponse.text(), /latent-field-texture-nca-v1/);
  assert.equal((await fetch(base, { method: "POST" })).status, 405);
  assert.equal((await fetch(base, { method: "HEAD" })).status, 200);
});
test("starting with a missing build fails explicitly", async () => {
  await assert.rejects(
    createStaticServer(new URL("../../missing-build/", import.meta.url)),
    /ENOENT/,
  );
});

test("the optional MI-GAN file supports HEAD and GET without exposing sibling model files", async (context) => {
  const root = await mkdtemp(path.join(tmpdir(), "dome-server-"));
  await mkdir(path.join(root, "models/inpainting"), { recursive: true });
  await writeFile(path.join(root, "index.html"), "test");
  await writeFile(
    path.join(root, "models/inpainting/migan_pipeline_v2.onnx"),
    new Uint8Array([1, 2, 3]),
  );
  await writeFile(path.join(root, "models/inpainting/private.txt"), "private");
  const server = await createStaticServer(root);
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  context.after(async () => {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
    await rm(root, { recursive: true, force: true });
  });
  const base = "http://127.0.0.1:" + server.address().port;
  const url = base + "/models/inpainting/migan_pipeline_v2.onnx";
  const head = await fetch(url, { method: "HEAD" });
  assert.equal(head.status, 200);
  assert.equal(head.headers.get("content-length"), "3");
  assert.equal((await head.arrayBuffer()).byteLength, 0);
  assert.deepEqual(
    new Uint8Array(await (await fetch(url)).arrayBuffer()),
    new Uint8Array([1, 2, 3]),
  );
  assert.equal(
    (await fetch(base + "/models/inpainting/private.txt")).status,
    404,
  );
});
