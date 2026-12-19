import test from "node:test";
import assert from "node:assert/strict";
import { once } from "node:events";
import { request as httpRequest } from "node:http";
import { mkdtemp, readFile, rm, access } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { Script } from "node:vm";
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
    assert.ok(
      distBytes.equals(sourceBytes),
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
        return types.SimpleNamespace(Image=object(), ImageOps=object())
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

# Native display decoding includes VISUALIZE's highlight curve, before VGG normalization.
decoded = (torch.arange(256, dtype=torch.float32) - 127) * 4 / 255
rgb_state = decoded.view(1, 1, 16, 16).repeat(1, 3, 1, 1)
raw = decoded.numpy() * .5 + .5
expected_rgb = np.clip(raw / (1 + np.maximum(raw - .5, 0) * .85), 0, 1)
np.testing.assert_allclose(m.native_rgb(rgb_state)[0, 0].numpy().reshape(-1), expected_rgb, atol=1e-7)
assert m.qat_strength(1, 2, .5) == 0 and m.qat_strength(2, 2, .5) == 1
assert m.qat_strength(1, 2, 0) == 1
axis = torch.arange(32, dtype=torch.float32)
coarse = torch.sin(axis * (2 * np.pi / 16)).view(1, 1, 1, 32).expand(1, 3, 32, 32)
stripes = torch.sin(axis * (2 * np.pi / 3)).view(1, 1, 1, 32).expand(1, 3, 32, 32)
assert m.spatially_collapsed(stripes, coarse), "fine stripes must not pass for a coarse target"
assert not m.spatially_collapsed(coarse, coarse)
assert not m.spatially_collapsed(stripes, stripes), "genuinely striped targets remain valid"
probe_model = m.TextureNcaModel()
probe_state = torch.zeros(1, 12, 16, 16)
probe_model.forward_step(probe_state, torch.ones(1, 1, 16, 16), quantization=0).square().mean().backward()
assert probe_model.w1.grad.abs().sum() > 0, "first layer must get gradients from step one"
crop_image = Image.new("RGB", (80, 40), (40, 80, 120))
assert m.prepare_target_image(crop_image, 32, crop=(.25, 0, 1)).shape == (1, 3, 32, 32)
try:
    m.prepare_target_image(crop_image, 32, crop=(.9, .9, 1))
    raise AssertionError("out-of-image crop must fail")
except ValueError:
    pass

rng = np.random.RandomState(19)
Image.fromarray(rng.randint(0, 255, (48, 48, 3), dtype=np.uint8)).save(${JSON.stringify(targetPath)})
style_probe = m.VggStyleLoss(m.load_target_image(${JSON.stringify(targetPath)}, 32), device=torch.device("cpu"), vgg_weights="none")
assert sum(isinstance(layer, torch.nn.AvgPool2d) for layer in style_probe.vgg) == 4
assert all(isinstance(style_probe.vgg[i], torch.nn.ReLU) for i in style_probe.taps)
for mode in ("swl", "hybrid", "gram"):
    style_probe.loss_mode = mode
    pred = torch.zeros((1, 3, 32, 32), requires_grad=True)
    rng_before = torch.random.get_rng_state().clone()
    value, layers = style_probe.style_loss(pred, random_roll=False, return_layers=True)
    assert torch.equal(torch.random.get_rng_state(), rng_before), "validation must not change training RNG"
    assert torch.isfinite(value) and len(layers) == 5
    assert layers["conv5_1"].item() > 0
    assert abs(sum(float(v) for v in layers.values()) - value.item()) < 1e-5
    value.backward()
    assert torch.isfinite(pred.grad).all()
del style_probe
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
    "--loss", "swl",
    "--avg-pool",
    "--qat-warmup", "0.5",
    "--vgg-layer-weights", "1,2,1,0,0",
    "--vgg-padding", "reflect",
    "--rgb-overflow-weight", "0.02",
    "--rgb-mean-weight", "0.1",
    "--crop", "0,0,0.75",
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
  assert.equal(exported.source.quantization, "RGBA8-STE");
  assert.equal(exported.source.objective, "offline-pytorch-vgg16-swl");
  assert.equal(exported.source.training_mode, "bounded-float");
  assert.equal(exported.source.effective_qat_strength, 0);
  assert.equal(exported.source.avg_pool, true);
  assert.equal(exported.source.qat_warmup, 0.5);
  assert.deepEqual(exported.source.crop, [0, 0, 0.75]);
  assert.deepEqual(exported.source.vgg_layer_weights, [1, 2, 1, 0, 0]);
  assert.equal(exported.source.vgg_padding, "reflect");
  assert.equal(exported.source.rgb_overflow_weight, 0.02);
  assert.equal(exported.source.rgb_mean_weight, 0.1);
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

test("texture quality options validate settings and preserve useful RGB gradients", (t) => {
  const probe = spawnSync(
    python,
    ["-B", "-c", "import torch, torchvision, PIL, numpy"],
    {
      encoding: "utf8",
      timeout: 30_000,
    },
  );
  if (probe.status !== 0) {
    t.skip("PyTorch/torchvision not installed in this environment");
    return;
  }
  const runner = `
import sys
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, ${JSON.stringify(path.dirname(scriptPath))})
import train_texture_nca as m

args = m.parse_args([])
m.validate_training_args(args)
assert args.loss == "hybrid" and args.training_mode == "bounded-float"
assert args.vgg_layer_weights == (.5, 1, 1.5, 1.5, 1.5)
assert args.vgg_padding == "circular"
assert args.rgb_overflow_weight == 0 and args.rgb_mean_weight == 0
invalid_mode = m.parse_args([])
invalid_mode.training_mode = "invalid"
try:
    m.validate_training_args(invalid_mode)
except ValueError:
    pass
else:
    raise AssertionError("accepted invalid training_mode")
assert m.parse_vgg_layer_weights("1,2,0,0,0") == (1, 2, 0, 0, 0)
for value in ("1,2", "0,0,0,0,0", "1,-1,1,1,0", "1,nan,1,1,0",
              "1,inf,1,1,0", [True, 1, 1, 1, 0], {}, None):
    try:
        m.parse_vgg_layer_weights(value)
    except ValueError:
        pass
    else:
        raise AssertionError(f"accepted invalid layer weights: {value}")
assert m.parse_vgg_layer_weights([1e308] * 5) == (1e308,) * 5
for key in ("rgb_overflow_weight", "rgb_mean_weight"):
    for value in (-.1, float("nan"), float("inf"), True, "0.1", None):
        invalid = m.parse_args([])
        setattr(invalid, key, value)
        try:
            m.validate_training_args(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid {key}: {value}")
for mode in ("edge", None):
    invalid = m.parse_args([])
    invalid.vgg_padding = mode
    try:
        m.validate_training_args(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted invalid padding")

small = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
for mode in ("circular", "reflect"):
    torch.testing.assert_close(m.pad_vgg_input(small, 1, mode), F.pad(small, (1, 1, 1, 1), mode=mode))
wide = torch.randn(1, 3, 16, 24, requires_grad=True)
padded = m.pad_vgg_input(wide, 16, "reflect")
expected = np.pad(wide.detach().numpy(), ((0, 0), (0, 0), (16, 16), (16, 16)), mode="reflect")
np.testing.assert_array_equal(padded.detach().numpy(), expected)
padded.sum().backward()
assert torch.isfinite(wide.grad).all() and torch.all(wide.grad > 0)

torch.manual_seed(19)
target = torch.rand(1, 3, 16, 24) * 2 - 1
for mode in ("circular", "reflect"):
    with patch.object(m, "pad_vgg_input", wraps=m.pad_vgg_input) as padding:
        style = m.VggStyleLoss(target, device=torch.device("cpu"), vgg_weights="none",
                               padding_mode=mode, projections=8, layer_weights=(1, 1, 1, 1, 0))
        assert style.layer_indices == (0, 1, 2, 3)
        assert max(style.taps) == m.VGG_TAP_INDICES["vgg16"][3]
        assert len(style.vgg) == max(style.taps) + 1
        pred = torch.zeros((2, 3, 32, 40), requires_grad=True)
        value, terms = style.style_loss(pred, random_roll=False, return_layers=True)
        assert len(terms) == 5 and terms["conv5_1"].item() == 0
        value.backward()
        assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
        assert all(parameter.grad is None for parameter in style.vgg.parameters())
        assert padding.call_count == 2
        assert all(call.args[2] == mode for call in padding.call_args_list)
    expected_gradient = pred.grad.clone()
    for weights in ((1e308, 1e308, 1e308, 1e308, 0),
                    (1e-320, 1e-320, 1e-320, 1e-320, 0)):
        style.layer_weights = m.parse_vgg_layer_weights(weights)
        pred.grad = None
        scaled = style.style_loss(pred, random_roll=False)
        scaled.backward()
        torch.testing.assert_close(scaled, value.detach())
        torch.testing.assert_close(pred.grad, expected_gradient)
    del style
style = m.VggStyleLoss(target, device=torch.device("cpu"), vgg_weights="none",
                       layer_weights=(0, 0, 1, 0, 0), projections=8)
assert style.layer_indices == (2,) and len(style.target_feats) == 1
pred = torch.zeros((1, 3, 16, 24), requires_grad=True)
value, terms = style.style_loss(pred, random_roll=False, return_layers=True)
assert value.item() > 0 and terms["conv3_1"].item() == value.item()
assert all(term.item() == 0 for name, term in terms.items() if name != "conv3_1")
value.backward()
assert pred.grad.abs().sum() > 0
for weight in (1e308, 1e-320):
    style.layer_weights = m.parse_vgg_layer_weights([0, 0, weight, 0, 0])
    scaled = style.style_loss(pred.detach(), random_roll=False)
    torch.testing.assert_close(scaled, value.detach())
del style
style = m.VggStyleLoss(target, device=torch.device("cpu"), vgg_weights="none",
                       layer_weights=(0, 0, 0, 0, 1), projections=8)
assert style.layer_indices == (4,) and max(style.taps) == m.VGG_TAP_INDICES["vgg16"][4]
pred = torch.zeros((1, 3, 32, 40), requires_grad=True)
value, terms = style.style_loss(pred, random_roll=False, return_layers=True)
assert value.item() > 0 and terms["conv5_1"].item() == value.item()
assert all(term.item() == 0 for name, term in terms.items() if name != "conv5_1")
value.backward()
assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
del style

valid_rgb = torch.tensor([0., .5, 1.], requires_grad=True)
loss = m.rgb_overflow_loss(valid_rgb)
loss.backward()
assert loss.item() == 0 and torch.count_nonzero(valid_rgb.grad) == 0
invalid_rgb = torch.tensor([-.5, 1.5], requires_grad=True)
m.rgb_overflow_loss(invalid_rgb).backward()
assert invalid_rgb.grad[0] < 0 and invalid_rgb.grad[1] > 0
state = torch.full((1, 12, 16, 16), -4., requires_grad=True)
m.native_rgb(state).sum().backward()
assert torch.count_nonzero(state.grad) == 0
state.grad = None
m.rgb_overflow_loss(state[:, :3] * .5 + .5).backward()
assert torch.all(state.grad[:, :3] < 0)
assert torch.count_nonzero(state.grad[:, 3:]) == 0
colors = torch.stack((torch.zeros(3, 4, 4), torch.ones(3, 4, 4))).requires_grad_()
mean_loss = m.rgb_mean_loss(colors, torch.full((1, 3, 8, 8), .5))
assert mean_loss.item() == .25
mean_loss.backward()
assert torch.all(colors.grad[0] < 0) and torch.all(colors.grad[1] > 0)
assert m.rgb_mean_loss(torch.full((1, 3, 4, 4), .5), torch.full((1, 3, 8, 8), .5)).item() == 0
print("quality settings and gradient checks OK")
`;
  const run = spawnSync(python, ["-B", "-c", runner], {
    encoding: "utf8",
    env: { ...process.env, OMP_NUM_THREADS: "1", MKL_NUM_THREADS: "1" },
    timeout: 120_000,
  });
  assert.equal(run.status, 0, run.stderr || run.stdout);
  assert.match(run.stdout, /quality settings and gradient checks OK/);
});

async function waitForCondition(condition, timeout = 30_000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await condition();
    if (value) return value;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  throw new Error("Timed out waiting for the offline workbench");
}

test("single-sample training retains history and previews reuse live startup validation", (t) => {
  const probe = spawnSync(
    python,
    ["-B", "-c", "import torch, torchvision, PIL, numpy"],
    {
      encoding: "utf8",
      timeout: 30_000,
    },
  );
  if (probe.status !== 0) {
    t.skip("PyTorch/torchvision not installed in this environment");
    return;
  }
  const runner = `
import contextlib, io, sys
from unittest.mock import patch
import torch
sys.path.insert(0, ${JSON.stringify(path.dirname(scriptPath))})
import train_texture_nca as m

class Style:
    def __init__(self, target, **kwargs): pass
    def style_loss(self, rgb, **kwargs):
        loss = rgb.square().mean()
        return loss, {"test": loss.detach()}

for batch_size in (1, 2):
    starts, validated, previews = [], [], []
    def forward(model, state, mask, **kwargs):
        starts.append(state.detach().clone())
        return state + .125 + .001 * (model.w1.sum() + model.w2.sum())
    def evaluate(model, style, weights, *, eval_size):
        assert eval_size == 128
        rgb = torch.full((1, 3, eval_size, eval_size), float(len(validated)))
        validated.append(rgb)
        return float(len(validated)), False, rgb
    def rollout(model, weights, *, size, quantization):
        assert quantization == 0, "quantized previews must reuse validation"
        assert size == 128
        return torch.zeros((1, 12, size, size))
    def encode(rgb):
        previews.append(rgb)
        return "data:image/png;base64,test"
    args = m.parse_args(["--steps", "31", "--size", "16", "--pool-size", str(batch_size),
                         "--batch-size", str(batch_size), "--unroll-min", "1", "--unroll-max", "1",
                         "--preview-interval", "1", "--training-mode", "qat", "--qat-warmup", "0"])
    with patch.object(m, "VggStyleLoss", Style), \\
         patch.object(m.TextureNcaModel, "forward_step", forward), \\
         patch.object(m, "evaluate_quantized_candidate", evaluate), \\
         patch.object(m, "rollout_state", rollout), \\
         patch.object(m, "png_data_url", encode), contextlib.redirect_stdout(io.StringIO()):
        checkpoint = m.train(args, torch.device("cpu"), target_rgb=torch.zeros((1, 3, 16, 16)),
                             publish=lambda *a, **k: None, write_output=False)
    assert torch.count_nonzero(starts[0][0]) == 0
    if batch_size == 1:
        assert torch.count_nonzero(starts[1][0]) > 0
        assert torch.count_nonzero(starts[15][0]) > 0
        assert torch.count_nonzero(starts[16][0]) == 0
    else:
        assert all(torch.count_nonzero(state[0]) == 0 for state in starts)
    quant_previews = previews[3::3]
    assert len(quant_previews) == 31
    assert all(quant_previews[i] is validated[i] for i in range(30))
    assert quant_previews[30] is validated[31], "EMA must not replace the live preview"
    assert checkpoint["startup"]["gridSize"] == checkpoint["source"]["validation_size"] == 128
print("pool and preview regression checks OK")
`;
  const run = spawnSync(python, ["-B", "-c", runner], {
    encoding: "utf8",
    env: { ...process.env, OMP_NUM_THREADS: "1", MKL_NUM_THREADS: "1" },
    timeout: 30_000,
  });
  assert.equal(run.status, 0, run.stderr || run.stdout);
  assert.match(run.stdout, /pool and preview regression checks OK/);
});

test(
  "local --ui serves standalone HTML and supports cropped training, stop, and best JSON download",
  { timeout: 120_000 },
  async (t) => {
    const probe = spawnSync(
      python,
      ["-c", "import torch, torchvision, PIL, numpy"],
      {
        encoding: "utf8",
        timeout: 30_000,
      },
    );
    if (probe.status !== 0) {
      t.skip("PyTorch/torchvision not installed in this environment");
      return;
    }
    const child = spawn(
      python,
      [
        "-u",
        "-B",
        scriptPath,
        "--ui",
        "--port",
        "0",
        "--no-browser",
        "--device",
        "cpu",
      ],
      {
        env: { ...process.env, OMP_NUM_THREADS: "1", MKL_NUM_THREADS: "1" },
        stdio: ["ignore", "pipe", "pipe"],
      },
    );
    let output = "";
    let spawnError;
    child.on("error", (error) => {
      spawnError = error;
    });
    child.stdout.on("data", (chunk) => {
      output += chunk;
    });
    child.stderr.on("data", (chunk) => {
      output += chunk;
    });
    t.after(async () => {
      if (child.exitCode === null && child.signalCode === null) {
        child.kill("SIGINT");
        try {
          await waitForCondition(
            () => child.exitCode !== null || child.signalCode !== null,
          );
        } finally {
          if (child.exitCode === null && child.signalCode === null)
            child.kill("SIGKILL");
        }
      }
    });
    const base = await waitForCondition(() => {
      if (spawnError) throw spawnError;
      if (child.exitCode !== null) throw Error(output);
      return output.match(/workbench=(http:\/\/[^\s]+)/)?.[1];
    });
    const rootResponse = await fetch(base);
    assert.equal(rootResponse.status, 200);
    assert.match(rootResponse.headers.get("content-type"), /text\/html/);
    const html = await rootResponse.text();
    assert.match(html, /Float rollout/);
    assert.match(html, /Quantized rollout/);
    assert.doesNotMatch(html, /<script[^>]+src=|<link[^>]+href=/i);
    new Script(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
    const info = await (await fetch(`${base}/api/info`)).json();
    assert.equal(info.device, "cpu");
    assert.equal(info.accelerator, "CPU");
    for (const key of [
      "torch_version",
      "hip",
      "cuda",
      "mps_available",
      "device_name",
      "hsa_override",
      "server_version",
    ]) {
      assert.ok(Object.hasOwn(info, key), key);
    }
    assert.equal(info.defaults.loss, "hybrid");
    assert.equal(info.defaults.training_mode, "bounded-float");
    assert.equal(info.defaults.avg_pool, true);
    assert.equal(info.defaults.unroll_max, 96);
    assert.deepEqual(info.defaults.vgg_layer_weights, [0.5, 1, 1.5, 1.5, 1.5]);
    assert.equal(info.defaults.vgg_padding, "circular");
    assert.equal(info.defaults.rgb_overflow_weight, 0);
    assert.equal(info.defaults.rgb_mean_weight, 0);
    for (const id of [
      "training_mode",
      "vgg_layer_weights",
      "vgg_padding",
      "rgb_overflow_weight",
      "rgb_mean_weight",
    ]) {
      assert.ok(html.includes(`id="${id}"`));
    }
    const idle = await (await fetch(`${base}/api/status`)).json();
    assert.equal(idle.state, "idle");
    assert.deepEqual(idle.history, []);
    assert.equal((await fetch(`${base}/api/checkpoint`)).status, 404);
    const getWithHeaders = (headers) =>
      new Promise((resolve, reject) => {
        const request = httpRequest(
          `${base}/api/info`,
          { headers },
          (response) => {
            let body = "";
            response.setEncoding("utf8");
            response.on("data", (chunk) => {
              body += chunk;
            });
            response.on("end", () =>
              resolve({ status: response.statusCode, body }),
            );
          },
        );
        request.on("error", reject);
        request.end();
      });
    for (const headers of [
      { Host: "[" },
      { Host: "127.0.0.1:invalid" },
      { Host: "127.0.0.1:65536" },
      { Host: "user@127.0.0.1" },
      { Host: "127.0.0.1/path" },
      { Origin: "http://[" },
      { Origin: "http://127.0.0.1:invalid" },
    ]) {
      const response = await getWithHeaders(headers);
      assert.equal(response.status, 400, JSON.stringify(headers));
      assert.match(JSON.parse(response.body).error, /Malformed/);
    }
    for (const headers of [
      { Host: "example.invalid" },
      { Origin: "null" },
      { Origin: `${base}/path` },
    ]) {
      assert.equal((await getWithHeaders(headers)).status, 403);
    }
    assert.equal(
      (await fetch(`${base}/api/info`, { headers: { Origin: base } })).status,
      200,
    );
    assert.equal(
      (
        await fetch(`${base}/api/info`, {
          headers: { Origin: "https://example.invalid" },
        })
      ).status,
      403,
    );
    const post = (route, body) =>
      fetch(`${base}${route}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    const bytes = await readFile(
      path.join(
        root,
        "prototypes/neural-growth/training/targets/membrane-field.png",
      ),
    );
    const request = {
      target: `data:image/png;base64,${bytes.toString("base64")}`,
      crop: { x: 0.1, y: 0.1, size: 0.75 },
      params: {
        steps: 10,
        size: 32,
        pool_size: 4,
        batch_size: 2,
        unroll_min: 2,
        unroll_max: 2,
        vgg_weights: "none",
        loss: "swl",
        avg_pool: true,
        qat_warmup: 0.25,
        preview_interval: 1,
        name: "UI Export Test",
        vgg_layer_weights: [1, 1, 1, 1, 0],
        vgg_padding: "reflect",
        rgb_overflow_weight: 0.02,
        rgb_mean_weight: 0.1,
      },
      warm_start: JSON.parse(
        await readFile(
          path.join(
            root,
            "models/neural-growth/organic-structures/membrane-field.json",
          ),
          "utf8",
        ),
      ),
    };
    assert.equal(
      (
        await post("/api/start", {
          ...request,
          params: { ...request.params, lr: -1 },
        })
      ).status,
      400,
    );
    assert.equal(
      (
        await post("/api/start", {
          ...request,
          crop: { x: 0.99, y: 0.99, size: 1 },
        })
      ).status,
      400,
    );
    assert.equal(
      (
        await post("/api/start", {
          ...request,
          warm_start: { format: "invalid" },
        })
      ).status,
      400,
    );
    const preview = await (await post("/api/preview-target", request)).json();
    const png = Buffer.from(preview.target.split(",")[1], "base64");
    assert.equal(png.readUInt32BE(16), 32);
    assert.equal(png.readUInt32BE(20), 32);
    assert.equal((await post("/api/start", request)).status, 202);
    assert.equal((await post("/api/start", request)).status, 409);
    assert.equal((await post("/api/stop", {})).status, 200);
    const done = await waitForCondition(async () => {
      const state = await (await fetch(`${base}/api/status`)).json();
      if (state.state === "error") throw Error(`${state.error}\n${output}`);
      return state.state === "done" ? state : false;
    }, 60_000);
    assert.ok(done.step >= 1 && done.step <= 10);
    assert.equal(done.eta_seconds, 0);
    assert.equal(typeof done.qat_active, "boolean");
    assert.ok(Number.isFinite(done.val_loss));
    assert.equal(done.previews.target, preview.target);
    assert.deepEqual(Object.keys(done.layer_losses), [
      "conv1_1",
      "conv2_1",
      "conv3_1",
      "conv4_1",
      "conv5_1",
    ]);
    for (const [key, length] of [
      ["layer1", 49 * 96],
      ["layer2", 97 * 12],
    ]) {
      assert.equal(done.weight_stats[key].histogram.length, 32);
      assert.equal(
        done.weight_stats[key].histogram.reduce((a, b) => a + b, 0),
        length,
      );
    }
    for (const key of ["target", "pool", "rollout_float", "rollout_quant"]) {
      assert.match(done.previews[key], /^data:image\/png;base64,/);
    }
    const download = await fetch(`${base}/api/checkpoint`);
    assert.equal(download.status, 200);
    assert.match(
      download.headers.get("content-disposition"),
      /attachment; filename="ui-export-test.json"/,
    );
    const checkpoint = await download.json();
    assert.equal(validateCheckpoint(checkpoint).name, "UI Export Test");
    assert.equal(checkpoint.source.quantization, "RGBA8-STE");
    assert.equal(checkpoint.source.training_mode, "bounded-float");
    assert.equal(checkpoint.source.effective_qat_strength, 0);
    assert.deepEqual(checkpoint.source.vgg_layer_weights, [1, 1, 1, 1, 0]);
    assert.equal(checkpoint.source.vgg_padding, "reflect");
    assert.equal(checkpoint.source.rgb_mean_weight, 0.1);
    assert.equal(checkpoint.source.rgb_overflow_weight, 0.02);
    assert.equal(
      checkpoint.source.validation_size,
      checkpoint.startup.gridSize,
    );
    for (const key of ["rollout_float", "rollout_quant"]) {
      const png = Buffer.from(done.previews[key].split(",")[1], "base64");
      assert.equal(png.readUInt32BE(16), checkpoint.startup.gridSize);
      assert.equal(png.readUInt32BE(20), checkpoint.startup.gridSize);
    }
  },
);
