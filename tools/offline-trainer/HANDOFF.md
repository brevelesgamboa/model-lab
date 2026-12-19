# Offline Trainer Handoff (Temporary)

Delete this file before merging `fix/offline-trainer-texture-quality` into `main`.

## Resume on your laptop

```sh
git fetch origin
git checkout fix/offline-trainer-texture-quality
npm ci
npm run build
npm test
```

- `main` stays unchanged at `2453c8e`.
- PR #22 uses branch `feat/offline-trainer-vgg-fixes-and-debug-ui` at `489309c`.
- PR #22 URL: `https://github.com/brevelesgamboa/model-lab/pull/22`.
- This branch (`fix/offline-trainer-texture-quality`) starts from `489309c`.

## What PR #22 (`489309c`) fixed

- Soft freeze and unfreeze brushes now cover the full circle boundary in `runtime.js`.
- That fixes the protected-byte failure on pixel `(8,16)` in `neural-growth-ui.spec.mjs`.
- `runNcaTrainingSession()` in `nca-trainer.js` now emits progress before checkpoint validation.
- That fixes the step-count timeout in `views.spec.mjs`.
- Focused browser tests (6 total) passed locally with unchanged limits.
- All 307 unit tests and the build passed on `489309c`.
- Check GitHub Actions on PR #22 before merging it into `main`.

## What this branch saves

- `tools/offline-trainer/train_texture_nca.py` adds four loss options and UI controls.
- `--vgg-layer-weights` sets weights for `conv1_1` through `conv5_1` (default `0.5,1,1.5,1.5,1.5`).
- `--vgg-padding` chooses `circular` (default) or `reflect` padding.
- `--rgb-overflow-weight` penalizes raw RGB values outside `0..1` (default `0`).
- `--rgb-mean-weight` penalizes sample mean RGB error (default `0`).
- Restored defaults match the baseline (`0.5,1,1.5,1.5,1.5`, `circular`, `0`, `0`).
- `tools/offline-trainer/README.md` documents the new flags and JSON API fields.
- `tests/unit/offline-trainer.test.mjs` covers validation, padding, and gradient paths.
- `tests/browser/views.spec.mjs` checks all four new controls in the optional `--ui` test.
- Build passed and all 308 unit tests passed on these files.
- `dist/assets/downloads/train_texture_nca.py` matches `tools/offline-trainer/train_texture_nca.py`.

## Prior 5,000-step tile comparison (`cracked-0122.png`)

All runs below used `128x128`, seed `20261006`, VGG16 SWL, AvgPool, and `qat_warmup=0.25`.
Evaluation used 96 steps, fixed projections, and layer weights `0.5,1,1.5,1.5,1.5`.

| Run | Shared SWL | `conv1_1` | `conv2_1` | `conv3_1` | `conv4_1` | `conv5_1` | Pooled contrast | Anisotropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped `cracked-0122.json` | `0.0534` | `0.0173` | `0.0110` | `0.0236` | `0.0413` | `0.1356` | `0.0627` | `0.0349` |
| Baseline (`0.5,1,1.5,1.5,1.5`) | `0.2752` | `0.0306` | `0.0477` | `0.1185` | `0.4909` | `0.4494` | `0.0663` | `0.1329` |
| Candidate (`1,1,1,1,0`, overflow `0.01`) | `0.4553` | `0.0253` | `0.0260` | `0.1230` | `0.4293` | `1.2430` | `0.0538` | `0.2639` |

- Shipped `cracked-0122.json` passes all three goals (`SWL < 0.12`, `conv4_1 < 0.10`, `anisotropy < 0.05`).
- Candidate lowered `conv1_1`, `conv2_1`, `conv4_1`, RGB mean error, and clipping.
- Setting `conv5_1` to `0` raised `conv5_1` loss to `1.2430` and increased diagonal stripes.
- Both QAT runs missed closed crack polygons.

## RX 6700 XT ablation series (2,500 steps each)

Completed runs on the desktop host (saved in host `/tmp/nca-tile-test/ablation/`):

| Run | Loss | Scales | Training mode | Shared SWL | `conv4_1` | Anisotropy | Pooled contrast | Wall time |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A-gram` | `gram` | `4,2` | QAT (`0.25`) | `0.3263` | `0.5654` | `0.1354` | `0.0550` | `783s` |
| `A-hybrid` | `hybrid` | `4,2` | QAT (`0.25`) | `0.2743` | `0.4930` | `0.1163` | `0.0694` | `844s` |
| `A-swl` | `swl` | `4,2` | QAT (`0.25`) | `0.2850` | `0.4949` | `0.1923` | `0.0489` | `837s` |
| `B-tight-scales` | `hybrid` | `2,1.25` | QAT (`0.25`) | `0.2753` | `0.4806` | `0.1399` | `0.0712` | `845s` |

- `A-hybrid` won Part A (`shared_swl 0.2743`, lowest anisotropy `0.1163`).
- Tighter scales alone (`2,1.25`) matched `A-hybrid` closely (`0.2753` vs `0.2743`).
- All four QAT runs stayed far above the shipped model on `conv4_1`.

## Major finding: `C-bounded-float`

- `C-bounded-float` runs `hybrid` loss with scales `4,2` and `qat_strength = 0.0` during training.
- Weight, activation, and state clamps stay active during training.
- Validation and checkpoint export still run with full uint8 quantization.
- Pool phase resets stay disabled because training stays in one float regime.
- At step `1800/2500`, quantized `val_loss` reached `0.0728` (`ema@1800`, `collapsed=False`).
- Training `conv4_1` dropped near `0.023` to `0.031`.
- That beat every QAT run by nearly `4x`.
- `C-bounded-float` was still running on the desktop host when this file was saved.
- `D-propagation` (`batch_size=8`, `pool_size=1024`, `unroll_max=96`, activation checkpointing) runs next.
- Desktop results stay under host `/tmp/nca-tile-test/ablation/`.

## Next steps on your laptop

1. Check GitHub Actions results on PR #22 and merge it when green.
2. Check finished `C-bounded-float` and `D-propagation` logs on the desktop when home.
3. Add a bounded-float training option (constant `qat_strength=0.0` with quantized validation) to `train_texture_nca.py`.
4. Test bounded-float training plus `hybrid` loss and tight scales (`2,1.25`).
5. Run a `5,000` or `10,000` step confirmation on `cracked-0122.png`.
6. Check `shared_swl < 0.12`, `conv4_1 < 0.10`, and `anisotropy < 0.05` across three seeds.
7. Visually inspect the exported 96-step rollout and test `Import Checkpoint JSON` in Lab.
8. Test the winning recipe on a real custom photo or seamless tile.
9. Delete `tools/offline-trainer/HANDOFF.md` before merging this branch into `main`.

## Useful commands

```sh
# Offline trainer unit tests (uses CPU when no GPU is present)
node --test tests/unit/offline-trainer.test.mjs

# AMD Linux ROCm training (RX 6700 XT)
python3 tools/offline-trainer/train_texture_nca.py \
  --target models/neural-growth/previews/cracked-0122.png \
  --out /tmp/cracked-test.json \
  --loss hybrid \
  --device rocm --amd-gfx-override 10.3.0
```
