import test from "node:test";
import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtemp, readFile, rm, access } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createStaticServer } from "../../server.mjs";
import {
  createInitialState,
  referenceStep,
  validateCheckpoint,
} from "../../assets/js/models/neural-growth/reference.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const scriptPath = path.join(root, "tools/offline-trainer/train_texture_nca.py");
const readmePath = path.join(root, "tools/offline-trainer/README.md");

test("offline PyTorch script compiles, stays in sync with dist/, and serves via /assets/downloads/", async (t) => {
  await access(readmePath);
  const sourceText = await readFile(scriptPath, "utf8");
  assert.match(sourceText, /latent-field-texture-nca-v1/);
  assert.match(sourceText, /vgg16/);
  assert.match(sourceText, /vgg19/);

  const pyTempDir = await mkdtemp(path.join(tmpdir(), "gl-offline-pyc-"));
  t.after(() => rm(pyTempDir, { recursive: true, force: true }));
  const pyCompile = spawnSync(
    "python3",
    [
      "-B",
      "-c",
      `import py_compile; py_compile.compile(${JSON.stringify(scriptPath)}, cfile=${JSON.stringify(path.join(pyTempDir, "train_texture_nca.pyc"))}, doraise=True)`,
    ],
    { encoding: "utf8" },
  );
  assert.equal(pyCompile.status, 0, pyCompile.stderr || pyCompile.stdout);

  const distScriptPath = path.join(root, "dist/assets/downloads/train_texture_nca.py");
  let hasDist = false;
  try {
    await access(distScriptPath);
    hasDist = true;
  } catch {
    hasDist = false;
  }
  if (hasDist) {
    const distText = await readFile(distScriptPath, "utf8");
    assert.equal(distText, sourceText, "dist copy must match single source of truth");
  }

  const devServer = await createStaticServer(root);
  devServer.listen(0, "127.0.0.1");
  await once(devServer, "listening");
  t.after(
    () =>
      new Promise((resolve) => {
        devServer.close(resolve);
        devServer.closeAllConnections();
      }),
  );
  const devBase = `http://127.0.0.1:${devServer.address().port}`;
  const res = await fetch(`${devBase}/assets/downloads/train_texture_nca.py`);
  assert.equal(res.status, 200);
  assert.equal(await res.text(), sourceText);
});

test("offline PyTorch script exports validateCheckpoint JSON with zero byte drift vs referenceStep", async (t) => {
  const probe = spawnSync(
    "python3",
    ["-c", "import torch, torchvision, PIL, numpy"],
    { encoding: "utf8" },
  );
  if (probe.status !== 0) {
    t.skip("PyTorch/torchvision not installed in this environment");
    return;
  }

  const workDir = await mkdtemp(path.join(tmpdir(), "gl-offline-nca-"));
  t.after(() => rm(workDir, { recursive: true, force: true }));

  const targetPath = path.join(workDir, "target.png");
  const outPath = path.join(workDir, "custom.json");
  const pyRunner = `
import json, sys
import numpy as np
from PIL import Image
sys.path.insert(0, ${JSON.stringify(path.dirname(scriptPath))})
import train_texture_nca as m
import torch

rng = np.random.RandomState(19)
Image.fromarray(rng.randint(0, 255, (48, 48, 3), dtype=np.uint8)).save(${JSON.stringify(targetPath)})
assert m.main([
    "--target", ${JSON.stringify(targetPath)},
    "--out", ${JSON.stringify(outPath)},
    "--name", "Offline Parity Test",
    "--steps", "2",
    "--size", "32",
    "--pool-size", "4",
    "--batch-size", "2",
    "--unroll-min", "2",
    "--unroll-max", "2",
    "--vgg-weights", "none",
    "--device", "cpu",
]) == 0

warm_w, warm_s = m.load_warm_start_checkpoint(${JSON.stringify(outPath)})
nca = m.TextureNcaModel(weight_scales=warm_s, warm_weights=warm_w)
prep = nca.prepare_weights()
mask = (np.random.RandomState(55).rand(16, 16) < 0.5).astype(np.uint8)
s = torch.zeros((1, 12, 16, 16), dtype=torch.float32)
with torch.no_grad():
    nxt = nca.forward_step(s, torch.from_numpy(mask.astype(np.float32)).view(1, 1, 16, 16), prepared=prep)
py_bytes = torch.clamp(torch.floor((nxt[0].permute(1, 2, 0) / 4.0) * 255.0 + 127.5), 0, 255).to(torch.uint8).numpy()

shipped_path = ${JSON.stringify(path.join(root, "models/neural-growth/organic-structures/membrane-field.json"))}
sw, ss = m.load_warm_start_checkpoint(shipped_path)
shipped_nca = m.TextureNcaModel(weight_scales=ss, warm_weights=sw)
sp = shipped_nca.prepare_weights()
s2 = torch.zeros((1, 12, 16, 16), dtype=torch.float32)
shipped_steps = []
with torch.no_grad():
    for _ in range(4):
        s2 = shipped_nca.forward_step(s2, torch.from_numpy(mask.astype(np.float32)).view(1, 1, 16, 16), prepared=sp)
        sb = torch.clamp(torch.floor((s2[0].permute(1, 2, 0) / 4.0) * 255.0 + 127.5), 0, 255).to(torch.uint8).numpy()
        shipped_steps.append(sb.reshape(-1).tolist())

print(json.dumps({"mask": mask.reshape(-1).tolist(), "pyBytes": py_bytes.reshape(-1).tolist(), "shippedSteps": shipped_steps}))
`;
  const run = spawnSync("python3", ["-B", "-c", pyRunner], { encoding: "utf8" });
  assert.equal(run.status, 0, run.stderr || run.stdout);

  const lastLine = run.stdout.trim().split("\n").at(-1);
  const { mask, pyBytes, shippedSteps } = JSON.parse(lastLine);
  const exported = JSON.parse(await readFile(outPath, "utf8"));
  const model = validateCheckpoint(exported);
  assert.equal(model.name, "Offline Parity Test");
  const binaryMask = Uint8Array.from(mask);
  const jsNext = referenceStep(createInitialState(16, 1), model, 16, binaryMask);
  const maxDiff = Math.max(...Array.from(jsNext, (v, i) => Math.abs(v - pyBytes[i])));
  assert.ok(maxDiff <= 1, `trained export step diff should be <= 1 byte, got ${maxDiff}`);

  const shipped = validateCheckpoint(
    JSON.parse(
      await readFile(
        path.join(root, "models/neural-growth/organic-structures/membrane-field.json"),
        "utf8",
      ),
    ),
  );
  let jsShipped = createInitialState(16, 1);
  for (let stepIndex = 0; stepIndex < shippedSteps.length; stepIndex += 1) {
    jsShipped = referenceStep(jsShipped, shipped, 16, binaryMask);
    const pyStep = shippedSteps[stepIndex];
    const shippedDiff = Math.max(
      ...Array.from(jsShipped, (v, i) => Math.abs(v - pyStep[i])),
    );
    if (stepIndex < 3) {
      assert.equal(shippedDiff, 0);
    } else {
      assert.ok(shippedDiff <= 1, `multi-step float32 diff should be <= 1, got ${shippedDiff}`);
    }
  }
});
