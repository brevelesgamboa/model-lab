# Offline Trainer Handoff (Temporary)

Delete this file before merging `fix/offline-trainer-texture-quality` into `main`.

## Laptop verification — December 20, 2026

- The real laptop repository is `/home/sparky/Documents/Projects/model-lab`.
- Local readiness branch: `laptop/readiness-2026-12-20`, based on the pushed
  quality handoff at `fe3217f`. These laptop fixes have not been pushed.
- Installed the locked npm dependencies and a project-specific Node
  `24.24.0` under `~/.local/share/model-lab/`. The system Node remains version 22.
- `npm run build`: PASS, including lint, source checks, and model integrity.
- `npm test`: PASS, all 308 tests, zero failures and zero skips. Installed
  PyTorch/torchvision are available and the backend tests ran on CPU.
- Focused browser verification: PASS, all 18 checks. Covered startup/navigation,
  360/900/1440 layouts, saved runs and PNG export, geometry, brush coordinates
  and coverage, original checkpoints, browser trainer lifecycle, checkpoint
  persistence/import/export, and the optional Python workbench roundtrip.
- Repaired stale browser expectations for the added control, explicit brush
  options, solid freeze boundary, and workbench startup without a target.
- Replaced the geometry test's obsolete linear coefficient expectation with an
  independent angular CPU reference. This exposed and fixed raw geometry
  strength clamping before its spatial falloff.
- The full browser suite, long Inception runs, and desktop texture-quality
  experiments are outside this laptop smoke verification. The historical
  GitHub CI status below remains a record of the older remote run.
- Laptop launcher: `bash ../gl-bench/start-laptop.sh` from this repository, or
  `bash ./start-laptop.sh` from the `gl-bench` launcher workspace. It selects
  the project-specific Node runtime and serves the app on port 8080.
- Optional CPU workbench: add `--trainer` to the launcher (port 7860).
- Proposed future feature work is saved in `ROADMAP.md` under "Proposed laptop
  track". The user wants non-training features and has deferred desktop
  training experiments. No features in that proposed track were implemented.
- The desktop's `/tmp/nca-tile-test/` experiment files are still separate from
  this checkout. They are not needed for the proposed laptop feature work.
- The optional MI-GAN model was already present locally and is included in the
  successful laptop build.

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
- No active training processes remain running on the desktop host.
- Stale worktree `/tmp/nca-tile-test/pr22-worktree` can be pruned later with `git worktree prune`.

## What is saved on this branch

- `tools/offline-trainer/train_texture_nca.py` defaults to `--training-mode bounded-float` and `--loss hybrid`.
- Bounded float mode keeps weight, activation, and state clamps active during training.
- Every validation and export uses full uint8 quantization.
- Pool history stays continuous across bounded float runs.
- `--training-mode qat` keeps the previous warmup and quantized schedule.
- `--vgg-layer-weights`, `--vgg-padding`, `--rgb-overflow-weight`, and `--rgb-mean-weight` remain available.
- Defaults stay `0.5,1,1.5,1.5,1.5`, `circular`, `0`, and `0`.
- `tools/offline-trainer/README.md` documents every flag and JSON API field.
- `tests/unit/offline-trainer.test.mjs` covers validation, padding, gradients, and API defaults.
- `tests/browser/views.spec.mjs` checks the four new controls in the optional `--ui` test.
- `npm run build` passed and `dist/assets/downloads/train_texture_nca.py` matches source.
- All 308 unit tests passed with zero failures and zero skips.

## Desktop RX 6700 XT results (`cracked-0122.png`, 2,500 steps)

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
- `final-confirm` ran production CLI defaults directly in `16.6 min`.
- `final-confirm` passed `validateCheckpoint()` with `training_mode: "bounded-float"` and `effective_qat_strength: 0`.
- Both bounded-float runs produced sharp closed cracks across all three rollout seeds.
- Both bounded-float runs beat the shipped Distill model on every VGG layer.
- `D-propagation` (QAT mode) stopped early after `C-bounded-float` beat QAT by nearly `9x`.
- `final-confirm` anisotropy measured `0.0682` (target `0.0166`, shipped `0.0349`).
- A few crack borders show slight green and magenta fringing at `2,500` steps.
- `C-bounded-float` mean RGB matched closely (`0.507, 0.524, 0.540` vs `0.505, 0.516, 0.520`).
- `final-confirm` mean RGB ran brighter (`0.541, 0.553, 0.572`).

## PR #22 CI status at `489309c` (run `50538632907`)

- `Static checks, build, and unit tests`: PASS.
- `Offline trainer backend`: PASS.
- `Browser tests (3/4)`: PASS (protected-byte rescue test now passes).
- `Browser tests (1/4)`: FAIL (2 tests).
  - `tests/browser/geometry-integration.spec.mjs:97`: got `4`, expected `<= 1`.
  - `tests/browser/inception-ui.spec.mjs:3`: timed out at octave `2/3` (`COMPLETE` pending).
- `Browser tests (2/4)`: FAIL (4 tests).
  - `tests/browser/neural-growth-ui.spec.mjs:703`: expected `15` controls, received `16`.
  - `tests/browser/neural-growth-ui.spec.mjs:830`: pointer coordinate check received `+5`.
  - `tests/browser/neural-growth-ui.spec.mjs:1253`: viewport timeout (`45000ms`).
  - `tests/browser/neural-growth-ui.spec.mjs:1629`: brush pattern parity check failed (`+52` diff).
- `Browser tests (4/4)`: FAIL (1 test).
  - `tests/browser/views.spec.mjs:131`: `#trainer-continue` stayed disabled after stop.

## What else needs work (laptop safe, no GPU required)

1. Fix `neural-growth-ui.spec.mjs:1629` after PR #22 changed soft freeze/unfreeze to solid circles.
2. Fix `views.spec.mjs:131` so `#trainer-continue` reliably enables after stop in CI.
3. Update `neural-growth-ui.spec.mjs:703` expected control count (`15` vs `16`).
4. Check `geometry-integration.spec.mjs:97` (`4` vs `<= 1`) and `neural-growth-ui.spec.mjs:830` (`+5`).
5. Relax or investigate CI timeouts in `inception-ui.spec.mjs:3` and `neural-growth-ui.spec.mjs:1253`.
6. Re-run the optional workbench test in `views.spec.mjs` to cover `training_mode`.
7. Check `README.md` and `ROADMAP.md` for stale sections from Nov 24 to Dec 19 work.
8. Add Texture Trainer, `--ui` workbench, rewind brush, photo seeding, and vitality HUD to `ROADMAP.md`.
9. Verify saved-run roundtrip for rewind brush, photo anchor, and `low/mid/high` audio presets.
10. Audit and prune old merged local branches (`feature/cortical-dream-dome`, `feature/dream-guidance-quality`, `phase-4-visual-fidelity`, `neural-growth-training`).
11. Keep `tools/offline-trainer/HANDOFF.md` until ready, then delete it before merging into `main`.

## Desktop-only local work (needs RX 6700 XT later)

1. Back up `/tmp/nca-tile-test/final-confirm/checkpoint.json` before rebooting (it lives in `/tmp`).
2. Back up `/tmp/nca-tile-test/ablation/C-bounded-float/final-quantized.json` and `evaluate.py` if needed.
3. Run `5,000` to `10,000` bounded-float steps on `cracked-0122.png` to lower anisotropy under `0.05`.
4. Test small `--rgb-mean-weight` or `--rgb-overflow-weight` values to reduce crack border tinting.
5. Retest `cracked_0127.jpg` with `bounded-float` and `reflect` padding.
6. Test `bounded-float` defaults on a custom seamless photo or texture.
7. Import `/tmp/nca-tile-test/final-confirm/checkpoint.json` into Lab via `Import Checkpoint JSON`.

## Local files absent from git

- `models/inpainting/migan_pipeline_v2.onnx` (`28 MB`, gitignored optional model).
- Desktop `/tmp/nca-tile-test/` (contains `final-confirm/`, `ablation/`, `evaluate.py`, and comparison PNGs).
- `dist/` (rebuilt by `npm run build`).
- `test-results/` (temporary Playwright outputs).

## Useful commands

```sh
# Pull and check unit tests on laptop
git fetch origin
git checkout fix/offline-trainer-texture-quality
npm ci && npm run build && npm test

# Optional workbench Playwright test on CPU
python3 tools/offline-trainer/train_texture_nca.py --ui --device cpu --no-browser --port 7860
OFFLINE_TRAINER_UI_URL=http://127.0.0.1:7860 \
  npm run test:browser -- tests/browser/views.spec.mjs --grep 'local workbench'

# Default bounded-float + hybrid ROCm training (desktop RX 6700 XT)
python3 tools/offline-trainer/train_texture_nca.py \
  --target models/neural-growth/previews/cracked-0122.png \
  --out /tmp/cracked-bounded-float.json \
  --steps 5000 --device rocm --amd-gfx-override 10.3.0
```
