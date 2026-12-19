# Offline Trainer Handoff (Temporary)

Delete this file before merging `fix/offline-trainer-texture-quality` into `main`.

## Current state

- `main` stays unchanged at `2453c8e`.
- PR #22 uses branch `feat/offline-trainer-vgg-fixes-and-debug-ui` at `489309c`.
- PR #22 URL: `https://github.com/brevelesgamboa/model-lab/pull/22`.
- This branch (`fix/offline-trainer-texture-quality`) builds on `489309c`.
- `tools/offline-trainer/train_texture_nca.py` now defaults to `--training-mode bounded-float` and `--loss hybrid`.
- Bounded float mode keeps weight, activation, and state clamps active during training.
- Every validation and export still uses full uint8 quantization.
- Pool history stays intact across the whole run in bounded float mode.
- `--training-mode qat` preserves the previous warmup and quantized schedule.
- `--vgg-layer-weights`, `--vgg-padding`, `--rgb-overflow-weight`, and `--rgb-mean-weight` remain available.
- Defaults stay `0.5,1,1.5,1.5,1.5`, `circular`, `0`, and `0`.
- `npm run build` passed and `dist/assets/downloads/train_texture_nca.py` matches the source.
- All 308 unit tests passed with zero failures and zero skips.

## Desktop RX 6700 XT ablation results (`cracked-0122.png`, 2,500 steps)

All runs used `128x128`, seed `20261006`, batch `4`, pool `256`, unroll `32..64`, and VGG16 AvgPool.
Evaluation used three rollout seeds, `96` steps, and layer weights `0.5,1,1.5,1.5,1.5`.

| Run | Loss | Scales | Mode | Shared SWL | `conv1_1` | `conv2_1` | `conv3_1` | `conv4_1` | `conv5_1` | Pooled contrast | Anisotropy |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target | | | | `0.0000` | | | | | | `0.0719` | `0.0166` |
| Shipped `cracked-0122.json` | | | | `0.0534` | `0.0173` | `0.0110` | `0.0236` | `0.0413` | `0.1356` | `0.0627` | `0.0349` |
| `A-gram` | `gram` | `4,2` | QAT | `0.3263` | `0.0309` | `0.0399` | `0.1964` | `0.5654` | `0.5068` | `0.0550` | `0.1354` |
| `A-hybrid` | `hybrid` | `4,2` | QAT | `0.2743` | `0.0429` | `0.0531` | `0.1154` | `0.4930` | `0.4392` | `0.0694` | `0.1163` |
| `A-swl` | `swl` | `4,2` | QAT | `0.2850` | `0.0390` | `0.0445` | `0.1371` | `0.4949` | `0.4653` | `0.0489` | `0.1923` |
| `B-tight-scales` | `hybrid` | `2,1.25` | QAT | `0.2753` | `0.0300` | `0.0393` | `0.1401` | `0.4806` | `0.4443` | `0.0712` | `0.1399` |
| `C-bounded-float` | `hybrid` | `4,2` | bounded-float | `0.0308` | `0.0031` | `0.0057` | `0.0125` | `0.0239` | `0.0822` | `0.0718` | `0.0586` |
| `final-confirm` (default CLI) | `hybrid` | `4,2` | bounded-float | `0.0379` | `0.0046` | `0.0076` | `0.0164` | `0.0375` | `0.0911` | `0.0806` | `0.0682` |

- `C-bounded-float` finished in `998.9s` (`16.6 min`).
- `final-confirm` ran the production CLI defaults directly in `16.6 min`.
- `final-confirm` passed `validateCheckpoint()` with `training_mode: "bounded-float"` and `effective_qat_strength: 0`.
- Both bounded-float runs produced sharp closed cracks across all three rollout seeds.
- Both bounded-float runs beat the shipped Distill model on every VGG layer.
- `D-propagation` (QAT mode) was stopped early after `C-bounded-float` solved the bottleneck.

## Remaining polish notes

- `final-confirm` anisotropy measured `0.0682` (target `0.0166`, shipped `0.0349`).
- A few crack borders show slight green and magenta fringing at `2,500` steps.
- `C-bounded-float` mean RGB matched closely (`0.507, 0.524, 0.540` vs `0.505, 0.516, 0.520`).
- `final-confirm` mean RGB ran slightly bright (`0.541, 0.553, 0.572`).
- Desktop GPU outputs remain under host `/tmp/nca-tile-test/ablation/` and `/tmp/nca-tile-test/final-confirm/`.

## Next steps when back on desktop or laptop

1. Check PR #22 GitHub Actions status and merge PR #22 when green.
2. On laptop (no GPU): review code, docs, and run `npm test`.
3. On desktop GPU: test `5,000` to `10,000` steps with bounded-float mode to lower anisotropy under `0.05`.
4. Test a small `--rgb-mean-weight` or `--rgb-overflow-weight` to reduce crack border tinting.
5. Import `/tmp/nca-tile-test/final-confirm/checkpoint.json` into Lab via `Import Checkpoint JSON`.
6. Test bounded-float defaults on a custom photo or seamless tile.
7. Delete `tools/offline-trainer/HANDOFF.md` before merging into `main`.

## Useful commands

```sh
git fetch origin
git checkout fix/offline-trainer-texture-quality
npm ci && npm run build && npm test

# Default bounded-float + hybrid ROCm training (RX 6700 XT)
python3 tools/offline-trainer/train_texture_nca.py \
  --target models/neural-growth/previews/cracked-0122.png \
  --out /tmp/cracked-bounded-float.json \
  --steps 2500 --device rocm --amd-gfx-override 10.3.0
```
