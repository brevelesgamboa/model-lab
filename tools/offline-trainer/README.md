# Offline texture trainer

- Train texture models with PyTorch and VGG.
- Export `latent-field-texture-nca-v1` checkpoints for gl-bench.
- The downloaded Python file runs independently.
- These examples run from the repository root.

## Install

```sh
python -m venv .venv-trainer
. .venv-trainer/bin/activate
python -m pip install torch torchvision pillow numpy
```

- NVIDIA GPUs require compatible CUDA wheels.
- Select wheels through the [PyTorch installer](https://pytorch.org/get-started/locally/).
- Apple Silicon uses MPS when available.
- AMD GPUs require ROCm wheels and working host drivers.
- Create a fresh environment for ROCm installation.

```sh
python3 -m venv .venv-rocm
. .venv-rocm/bin/activate
python -m pip install \
  torch==2.13.0 \
  torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/rocm7.1
python -m pip install pillow numpy
```

- These ROCm 7.1 versions passed earlier RX 6700 XT checks.
- PyTorch exposes HIP devices through its CUDA API.
- Supported devices: `auto`, `cuda`, `rocm`, `mps`, and `cpu`.
- Explicit `--device rocm` checks HIP support before loading the target.
- Startup logs show the backend, GPU, and compatibility override.
- The RX 6700 XT uses the `gfx1031` architecture.
- Try `--amd-gfx-override 10.3.0` for compatibility with `gfx1030` kernels.
- An existing `HSA_OVERRIDE_GFX_VERSION` takes priority.
- The script applies this setting before importing PyTorch.
- Imported Python programs must set this environment variable before importing the trainer.
- Check device access with `ls -l /dev/kfd /dev/dri`.
- Device owners control access through the `video` and `render` groups.
- Containers require access to these device nodes and groups.
- Consult [AMD's Linux prerequisites](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/prerequisites.html).

```sh
HSA_OVERRIDE_GFX_VERSION=10.3.0 python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Train and export

```sh
python tools/offline-trainer/train_texture_nca.py \
  --target texture.png \
  --out custom.json
```

- The first pretrained VGG run downloads ImageNet weights.
- Later runs reuse torchvision's local cache.
- Use `--vgg-weights none` for smoke tests.
- Open gl-bench's **Texture Trainer**.
- Choose **Import Checkpoint JSON** and load the exported file.

Resume from an exported checkpoint:

```sh
python tools/offline-trainer/train_texture_nca.py \
  --target texture.png \
  --warm-start custom.json \
  --out resumed.json
```

## Open the workbench

```sh
python tools/offline-trainer/train_texture_nca.py \
  --ui \
  --device rocm \
  --amd-gfx-override 10.3.0
```

- The workbench opens at `http://127.0.0.1:7860`.
- Use `--no-browser` to skip opening a browser.
- Use `--port 0` to select an available port.
- Keep the server on trusted local machines.
- The server has no authentication.
- Upload a target image or load one through `--target`.
- Uploads allow 16 MiB and 32 megapixels.
- The default crop selects the image center.
- Crop `x` and `y` use fractions of image width and height.
- Crop `size` uses a fraction of the shorter image edge.
- Use `--aspect-mode stretch` to stretch the whole target.
- Load existing checkpoints through the warm-start file picker.

The workbench displays:

- Target and training pool images.
- Current float and quantized previews after 96 updates.
- Training charts and individual layer losses.
- Weight byte histograms.
- Timing, QAT strength, and checkpoint details.

Preview and download behavior:

- Float and quantized previews use identical update masks.
- Previews show the current live model.
- Downloads select the best validated live or EMA checkpoint.
- **Stop** finishes the current update and validates its weights.
- Downloads remain available after successful validation, including later training errors.
- Ctrl+C requests a stop and waits for the current update.
- Workbench files require explicit `--out` or `--preview-dir` paths.
- CLI options supply the workbench defaults.
- `--target` is optional with `--ui`.

## Training defaults

| Flag | Default |
| --- | --- |
| `--backbone` | `vgg16` |
| `--steps` | `2500` |
| `--size` | `128` |
| `--pool-size` | `256` |
| `--batch-size` | `4` |
| `--lr` | `0.002` |
| `--seed` | `20261006` |
| `--loss` | `hybrid` |
| `--training-mode` | `bounded-float` |
| `--avg-pool` | Enabled |
| `--projections` | `128` |
| `--qat-warmup` | `0.25` |
| `--unroll-min` | `32` |
| `--unroll-max` | `96` |
| `--val-interval` | `100` |
| `--preview-interval` | `25` |
| `--aspect-mode` | `crop` |
| `--vgg-weights` | `default` |
| `--vgg-layer-weights` | `0.5,1,1.5,1.5,1.5` |
| `--vgg-padding` | `circular` |
| `--rgb-overflow-weight` | `0` |
| `--rgb-mean-weight` | `0` |

- `--backbone vgg19` selects VGG19.
- `--preview-dir ./previews` saves PNG snapshots.
- `--name` sets the checkpoint's display name.
- The learning rate holds for half the run, then decays through cosine scheduling.

## Loss and validation

- `swl` uses sliced Wasserstein loss.
- `hybrid` adds Gram loss with weight `0.5`.
- `gram` uses Gram loss alone.
- `--no-avg-pool` selects MaxPool.
- VGG features follow ReLU at the selected layers.
- Each layer uses target RMS normalization.
- Layer weights normalize before aggregation.
- `--vgg-layer-weights` sets weights from `conv1_1` through `conv5_1`.
- Supply five finite, nonnegative numbers separated by commas.
- At least one weight must exceed zero.
- Zero weights disable their layer losses.
- Feature extraction stops after the deepest active layer.

| Layer | Weight |
| --- | --- |
| `conv1_1` | `0.5` |
| `conv2_1` | `1.0` |
| `conv3_1` | `1.5` |
| `conv4_1` | `1.5` |
| `conv5_1` | `1.5` |

- `--vgg-padding circular` wraps the VGG input around its edges.
- `--vgg-padding reflect` mirrors the VGG input at its edges.
- Both modes apply equal padding to targets and training images.
- Reflection supports padding wider than the original image.
- NCA state updates keep their existing browser behavior.
- `--rgb-overflow-weight` penalizes raw RGB values outside zero and one.
- This penalty preserves inward gradients when display clamping blocks them.
- `--rgb-mean-weight` penalizes each sample's mean color error.
- Its default value of zero disables that penalty.
- Both RGB weights default to zero.
- Both RGB weights must be finite and nonnegative.
- Exports record these loss settings in `source`.

- Training draws new SWL projections.
- Validation uses fixed projections without reseeding training randomness.
- Validation uses the exported 128-pixel startup grid.
- Exports record this size in `source.validation_size`.
- Step one, the final step, and requested stops always validate.
- Workbench previews also trigger validation.
- Spatial checks compare fine contrast and contrast after eight-pixel pooling.
- Inspect rollouts when judging texture quality.

## State updates and quantization

- Unroll options control local updates within each training iteration.
- Larger batches reset their first pool state every training step.
- Batches containing one sample reset every 16 training steps.
- Periodic damage trains recovery.
- `--training-mode bounded-float` runs continuous updates with active weight, activation, and state clamps.
- `--training-mode qat` enables the warmup and quantized training schedule.
- `--qat-warmup` applies when `--training-mode qat` is selected.
- Bounded float mode keeps one training phase and preserves pool history.
- QAT uses float updates during the first half of warmup.
- Quantization increases during the second half.
- Full quantization follows warmup.
- `--qat-warmup 0` enables full quantization immediately in QAT mode.
- Pool states reset when quantization phases change.
- Every validation and export uses full quantization.

## Cropping and browser format

- `--crop x,y,size` selects a square patch.
- Coordinates must stay within `0..1`.
- The positive crop size must fit inside the image.
- Example: `--crop 0.1,0.15,0.6`.
- Exports use the `latent-field-texture-nca-v1` format.
- Models contain 12 state channels.
- Perception uses four fixed filters sized 3 by 3.
- Dense layer shapes are `[49, 96]` and `[97, 12]`.
- Layers store quantized weight bytes and their scales.
- RGB decoding starts with `state[:3] * 0.5 + 0.5`.
- `native_rgb()` applies the highlight curve and clamps values.
- Palette and display controls stay outside the training objective.

## Local API

| Method | Path | Result |
| --- | --- | --- |
| `GET` | `/api/info` | Device details, versions, and defaults |
| `GET` | `/api/status` | Training metrics, history, and PNG data URLs |
| `GET` | `/api/checkpoint` | Best validated checkpoint |
| `GET` | `/api/target` | Target supplied through the CLI |
| `POST` | `/api/start` | Start training |
| `POST` | `/api/stop` | Stop training |
| `POST` | `/api/preview-target` | Preview target cropping |

- POST bodies use `Content-Type: application/json`.
- `/api/checkpoint` returns `404` before validation produces a checkpoint.
- `/api/start` returns `202` when training starts.
- `/api/start` returns `409` while training is busy.
- Start requests accept a target path or image data URL.
- Requests accept optional `crop`, `params`, and `warm_start` objects.
- `params` uses CLI names with underscores.
- `warm_start` contains an exported checkpoint dictionary.
- The server checks parameter bounds, crop bounds, weight bytes, and request sizes.
- The server validates Host headers and supplied Origin headers.
- One worker runs training.
- Status history holds at most 2,000 points.

```json
{
  "target": "/absolute/path/texture.jpg",
  "crop": { "x": 0.1, "y": 0.1, "size": 0.75 },
  "params": {
    "backbone": "vgg16",
    "loss": "hybrid",
    "training_mode": "bounded-float",
    "steps": 2500,
    "size": 128,
    "batch_size": 4,
    "pool_size": 256,
    "qat_warmup": 0.25,
    "avg_pool": true,
    "vgg_layer_weights": [0.5, 1, 1.5, 1.5, 1.5],
    "vgg_padding": "circular",
    "rgb_overflow_weight": 0,
    "rgb_mean_weight": 0
  },
  "warm_start": null
}
```

## Tests

```sh
node --test tests/unit/offline-trainer.test.mjs
npm test
```

- CPU CI tests use cached pip downloads.
- Smoke tests use random VGG weights.
- Texture quality checks require pretrained VGG weights.
- CI checks the Python API and exported checkpoint parity.
- Browser workbench checks use an optional local Python server.

Start the server in one terminal:

```sh
python tools/offline-trainer/train_texture_nca.py \
  --ui --device cpu --no-browser --port 7860
```

Run the browser check in another terminal:

```sh
OFFLINE_TRAINER_UI_URL=http://127.0.0.1:7860 \
  npm run test:browser -- tests/browser/views.spec.mjs --grep 'local workbench'
```

## Previous cracked texture comparison

- Target: `cracked_0127.jpg`.
- Hardware: RX 6700 XT.
- PyTorch version: `2.14.1+rocm7.2`.
- Both runs used 2,500 updates and identical 128-pixel center crops.
- Both used batch size 4 and pool size 256.
- Both used seed `20261006`.
- Unroll lengths ranged from 32 through 64.
- Baseline settings used hybrid loss and MaxPool.
- Candidate settings used SWL, AvgPool, and `qat_warmup=0.25`.
- Shared evaluation used fixed SWL projections and three seeds.
- Rollout ages were 48, 96, and 192 updates.
- Both exports failed spatial checks.
- Mean shared SWL fell from `0.4527` to `0.2748`.
- Candidate pooled contrast measured `0.0536` with eight-pixel pooling.
- Target pooled contrast measured `0.1240`.
- The passing contrast threshold was `0.0620`.
- The new checkpoint still lacked the target's broad crack pattern.

An earlier striped checkpoint showed:

- Validation loss `0.646354` after 2,300 updates.
- Second-layer bytes from `91` through `154`.
- Narrow byte ranges can represent normal updates.
- Nonzero output initialization allows gradients through the first layer.

## References

- [Sliced Wasserstein texture loss](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis)
- [Neural cellular automata textures](https://distill.pub/2020/selforg/textures/)
- [PyTorch HIP behavior](https://docs.pytorch.org/docs/stable/notes/hip.html)
