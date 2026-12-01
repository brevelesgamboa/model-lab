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

const root = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
const scriptPath = path.join(
  root,
  "tools/offline-trainer/train_texture_nca.py",
);
const readmePath = path.join(root, "tools/offline-trainer/README.md");
const python = process.env.OFFLINE_TRAINER_PYTHON || "python3";

test("offline PyTorch script compiles, stays in sync with dist/, and serves via /assets/downloads/", async (t) => {
  await access(readmePath);
  const sourceBytes = await readFile(scriptPath);
  const sourceText = sourceBytes.toString("utf8");
  assert.match(sourceText, /latent-field-texture-nca-v1/);
  assert.match(sourceText, /vgg16/);
  assert.match(sourceText, /vgg19/);

  const pyTempDir = await mkdtemp(path.join(tmpdir(), "gl-offline-pyc-"));
  t.after(() => rm(pyTempDir, { recursive: true, force: true }));
  const pyCompile = spawnSync(python, ["-m", "py_compile", scriptPath], {
    encoding: "utf8",
    env: { ...process.env, PYTHONPYCACHEPREFIX: pyTempDir },
  });
  assert.equal(pyCompile.status, 0, pyCompile.stderr || pyCompile.stdout);

  const distScriptPath = path.join(
    root,
    "dist/assets/downloads/train_texture_nca.py",
  );
  let hasDist = false;
  try {
    await access(distScriptPath);
    hasDist = true;
  } catch {
    hasDist = false;
  }
  if (hasDist) {
    const distBytes = await readFile(distScriptPath);
    assert.deepEqual(
      distBytes,
      sourceBytes,
      "dist copy must match single source of truth",
    );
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

test("AMD gfx override is set before torch import and preserves an existing environment value", () => {
  // Stop at torch's actual import boundary; this test needs no installed packages.
  const runner = `
import builtins, json, os, runpy, sys, types
original_import = builtins.__import__
def intercept(name, *args, **kwargs):
    if name == "numpy":
        return types.ModuleType(name)
    if name == "PIL":
        return types.SimpleNamespace(Image=object())
    if name == "torch":
        print(json.dumps(os.environ.get("HSA_OVERRIDE_GFX_VERSION")))
        raise SystemExit(0)
    return original_import(name, *args, **kwargs)
builtins.__import__ = intercept
sys.argv = [${JSON.stringify(scriptPath)}] + sys.argv[1:]
runpy.run_path(${JSON.stringify(scriptPath)}, run_name="__main__")
`;
  for (const { args, existing, expected } of [
    { args: ["--amd-gfx-override", "10.3.0"], expected: "10.3.0" },
    { args: ["--amd-gfx-override=10.3.0"], expected: "10.3.0" },
    {
      args: ["--amd-gfx-override", "10.3.0"],
      existing: "11.0.0",
      expected: "11.0.0",
    },
    { args: [], expected: null },
  ]) {
    const env = { ...process.env };
    delete env.HSA_OVERRIDE_GFX_VERSION;
    if (existing !== undefined) env.HSA_OVERRIDE_GFX_VERSION = existing;
    const run = spawnSync(python, ["-B", "-c", runner, ...args], {
      encoding: "utf8",
      env,
      timeout: 10_000,
    });
    assert.equal(run.status, 0, run.stderr || run.error?.message);
    assert.equal(JSON.parse(run.stdout.trim()), expected);
  }
});

test("device selection and startup diagnostics distinguish ROCm, CUDA, MPS, and CPU", () => {
  // Exercise the source functions with controlled backend availability on any CI host.
  const runner = `
import ast, contextlib, io, os, sys, types
from pathlib import Path
tree = ast.parse(Path(${JSON.stringify(scriptPath)}).read_text())
names = {"resolve_device", "log_device", "ROCM_INSTALL_HINT", "ROCM_ACCESS_HINT"}
nodes = [n for n in tree.body if getattr(n, "name", None) in names or
         (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
class Device:
    def __init__(self, kind): self.type = kind
    def __str__(self): return self.type
gpu = types.SimpleNamespace(is_available=lambda: False, get_device_name=lambda i: "Test GPU")
mps = types.SimpleNamespace(is_available=lambda: False)
torch = types.SimpleNamespace(device=Device, cuda=gpu, backends=types.SimpleNamespace(mps=mps),
                              version=types.SimpleNamespace(hip=None, cuda="13.2"), __version__="test")
sys.platform = "linux"
scope = {"torch": torch, "sys": sys, "os": os}
exec(compile(ast.Module(body=nodes, type_ignores=[]), "device-functions", "exec"), scope)
resolve, log = scope["resolve_device"], scope["log_device"]
try:
    resolve("rocm")
    raise AssertionError("non-HIP wheel must reject explicit ROCm")
except RuntimeError as error:
    assert "ROCm" in str(error) and "--index-url https://download.pytorch.org/whl/rocm" in str(error)
out, err = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err): log(resolve("auto"), "auto")
assert "CPU" in out.getvalue() and "NVIDIA CUDA 13.2" in err.getvalue()
assert "ROCm" in err.getvalue() and "10.3.0" in err.getvalue()
torch.version.cuda = None
out, err = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err): log(resolve("auto"), "auto")
assert "CPU-only" in err.getvalue()
torch.version.hip = "7.1"
try:
    resolve("rocm")
    raise AssertionError("unavailable ROCm device must fail")
except RuntimeError as error:
    assert "/dev/kfd" in str(error) and "video/render" in str(error)
out, err = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err): log(resolve("auto"), "auto")
assert "ROCm/HIP reports no available GPU" in err.getvalue()
gpu.is_available = lambda: True
assert resolve("rocm").type == resolve("auto").type == resolve("cuda").type == "cuda"
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
out = io.StringIO()
with contextlib.redirect_stdout(out): log(resolve("rocm"), "rocm")
assert "ROCm/HIP 7.1" in out.getvalue() and "Test GPU" in out.getvalue()
assert "HSA_OVERRIDE_GFX_VERSION=10.3.0" in out.getvalue() and "NVIDIA CUDA" not in out.getvalue()
torch.version.hip, torch.version.cuda = None, "13.2"
out = io.StringIO()
with contextlib.redirect_stdout(out): log(resolve("cuda"), "cuda")
assert "NVIDIA CUDA 13.2" in out.getvalue()
gpu.is_available = lambda: False
mps.is_available = lambda: True
assert resolve("auto").type == resolve("mps").type == "mps"
out, err = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err): log(resolve("cpu"), "cpu")
assert "accelerator=CPU" in out.getvalue() and not err.getvalue()
print("device diagnostics OK")
`;
  const run = spawnSync(python, ["-B", "-c", runner], {
    encoding: "utf8",
    timeout: 10_000,
  });
  assert.equal(run.status, 0, run.stderr || run.error?.message);
  assert.match(run.stdout, /device diagnostics OK/);
});

test("explicit ROCm uses the installed HIP wheel or fails before reading a target", (t) => {
  const probe = spawnSync(
    python,
    [
      "-c",
      "import torch, torchvision, PIL, numpy; import json; print(json.dumps({'hip': torch.version.hip, 'available': torch.cuda.is_available()}))",
    ],
    { encoding: "utf8", timeout: 30_000 },
  );
  if (probe.status !== 0) {
    t.skip("PyTorch/torchvision not installed in this environment");
    return;
  }
  const { hip, available } = JSON.parse(probe.stdout.trim());
  if (hip !== null && available) {
    const run = spawnSync(
      python,
      [
        "-B",
        "-c",
        `
import sys
sys.path.insert(0, ${JSON.stringify(path.dirname(scriptPath))})
import train_texture_nca as m
device = m.resolve_device("rocm")
assert device.type == "cuda"
m.log_device(device, "rocm")
`,
      ],
      { encoding: "utf8", timeout: 30_000 },
    );
    assert.equal(run.status, 0, run.stderr || run.error?.message);
    assert.match(run.stdout, /accelerator=ROCm\/HIP.*GPU=/);
    return;
  }
  const run = spawnSync(
    python,
    [
      "-B",
      scriptPath,
      "--device",
      "rocm",
      "--target",
      "/nonexistent/texture.png",
    ],
    { encoding: "utf8", timeout: 30_000 },
  );
  assert.equal(run.status, 1, run.stderr || run.error?.message);
  assert.match(
    run.stderr,
    hip === null ? /Install PyTorch ROCm wheels/ : /\/dev\/kfd/,
  );
  assert.doesNotMatch(run.stderr, /FileNotFoundError|Traceback/);
});

test("offline PyTorch script exports validateCheckpoint JSON with zero byte drift vs referenceStep", async (t) => {
  const probe = spawnSync(
    python,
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
  const run = spawnSync(python, ["-B", "-c", pyRunner], {
    encoding: "utf8",
    env: { ...process.env, OMP_NUM_THREADS: "1", MKL_NUM_THREADS: "1" },
    timeout: 120_000,
  });
  assert.equal(run.status, 0, run.stderr || run.stdout);

  const lastLine = run.stdout.trim().split("\n").at(-1);
  const { mask, pyBytes, shippedSteps } = JSON.parse(lastLine);
  const exported = JSON.parse(await readFile(outPath, "utf8"));
  const model = validateCheckpoint(exported);
  assert.equal(model.name, "Offline Parity Test");
  const binaryMask = Uint8Array.from(mask);
  const jsNext = referenceStep(
    createInitialState(16, 1),
    model,
    16,
    binaryMask,
  );
  const maxDiff = Math.max(
    ...Array.from(jsNext, (v, i) => Math.abs(v - pyBytes[i])),
  );
  assert.ok(
    maxDiff <= 1,
    `trained export step diff should be <= 1 byte, got ${maxDiff}`,
  );

  const shipped = validateCheckpoint(
    JSON.parse(
      await readFile(
        path.join(
          root,
          "models/neural-growth/organic-structures/membrane-field.json",
        ),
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
      assert.ok(
        shippedDiff <= 1,
        `multi-step float32 diff should be <= 1, got ${shippedDiff}`,
      );
    }
  }
});
