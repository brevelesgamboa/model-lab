# Offline GPU Texture NCA Trainer (`train_texture_nca.py`)

Single-file, zero-repo-dependency PyTorch + VGG trainer that exports directly to
gl-bench's quantized `latent-field-texture-nca-v1` JSON format (`12` channels,
fixed 4×3×3 perception filters, `[49, 96]` and `[97, 12]` uint8-STE dense layers).

## Install

```bash
pip install torch torchvision pillow numpy
```

For NVIDIA GPUs, install the matching CUDA wheel from <https://pytorch.org/get-started/locally/>.
Apple Silicon Macs automatically use `--device mps` under `--device auto`.

## AMD Radeon (ROCm on Linux)

AMD GPUs need a **ROCm-enabled PyTorch wheel**. The default Linux PyPI wheel may
be an NVIDIA CUDA build; a CUDA or CPU-only build has `torch.version.hip is None`
and cannot use a Radeon GPU. Create an isolated environment so an existing
CUDA/CPU installation does not satisfy pip's requirements:

```bash
python3 -m venv .venv-rocm
. .venv-rocm/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/rocm7.1
python -m pip install pillow numpy
```

This pins a ROCm 7.1 pair verified on an RX 6700 XT. For other stacks, select a
compatible ROCm wheel index using the [PyTorch installer](https://pytorch.org/get-started/locally/).
The environment still needs a working host AMD driver and access to `/dev/kfd`
and `/dev/dri/renderD*`; installing wheels does not install kernel drivers.

For **RX 6700 XT (`gfx1031`)**, try the `gfx1030` compatibility override
`HSA_OVERRIDE_GFX_VERSION=10.3.0`. This is a compatibility workaround, not a
guarantee of official GPU/OS support; AMD describes it in its
[PyTorch on Radeon presentation](https://www.amd.com/content/dam/amd/en/documents/developer/webinars/rocm/pytorch-on-radeon-and-instinct-gpus.pdf).
Verify the same Python environment you will use for training:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 python -c "import torch; print('torch:', torch.__version__, 'hip:', torch.version.hip, 'available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
HSA_OVERRIDE_GFX_VERSION=10.3.0 python -c "import torch; import torch.nn.functional as F; x = torch.randn(1, 12, 16, 16, device='cuda', requires_grad=True); w = torch.randn(48, 1, 3, 3, device='cuda', requires_grad=True); F.conv2d(x, w, padding=1, groups=12).square().mean().backward(); torch.cuda.synchronize(); assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all(); print('conv2d + backward OK')"
python train_texture_nca.py --target texture.png --out custom.json --device rocm --amd-gfx-override 10.3.0
```

Expect a non-`None` HIP version, availability `True`, and your Radeon device name.
PyTorch intentionally uses its `torch.cuda` API and `"cuda"` device for
[ROCm/HIP](https://docs.pytorch.org/docs/stable/notes/hip.html).
The trainer logs the actual backend, GPU name, and active override. Explicit
`--device rocm` exits with installation/access guidance if ROCm is unavailable;
`--device auto` uses ROCm when available and explains any CPU fallback.

`--amd-gfx-override` is read from the command line **before importing torch**;
an existing `HSA_OVERRIDE_GFX_VERSION` value takes precedence. If importing the
trainer into another Python program, set the environment variable before imports
instead of passing this option later to `main()`.

If device access is denied, check `groups` and `ls -l /dev/kfd /dev/dri`.
Ask your administrator to add your account to the device-owning `video` and/or
`render` groups, then log out and back in. Containers also need those device nodes
and group permissions passed through. See AMD's
[Linux prerequisites](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/prerequisites.html).

## Quick Start

```bash
python train_texture_nca.py --target texture.png --out custom.json
```

Then in gl-bench **Texture Trainer**, click **Import Checkpoint JSON** and select `custom.json`.

## Useful Options

- `--backbone vgg16|vgg19`: Perceptual feature extractor (`vgg16` default).
- `--steps 2500`: Training iterations (hold LR for 50%, then cosine decay to `0.1 * lr`).
- `--size 128`: Training patch/grid size (`128` default).
- `--pool-size 256 --batch-size 4`: Sample pool capacity and batch size.
- `--warm-start existing.json`: Fine-tune from any exported `latent-field-texture-nca-v1` checkpoint.
- `--device auto|cuda|rocm|mps|cpu`: Force accelerator or CPU (`rocm` requires HIP).
- `--amd-gfx-override 10.3.0`: Pre-import AMD compatibility override for RX 6700 XT.
- `--preview-dir ./previews`: Save batch and best validated fresh-start PNG rollouts.
