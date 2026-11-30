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
- `--device auto|cuda|mps|cpu`: Force accelerator or CPU.
- `--preview-dir ./previews`: Save batch and best validated fresh-start PNG rollouts.
