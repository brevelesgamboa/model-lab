# gl-bench

A browser playground for generative graphics and neural visualization, built with vanilla JavaScript, Canvas/WebGL2, ONNX Runtime Web, and TensorFlow.js. Inference runs locally in your browser.

---

## What is Inside

- **Fractals & Chromatic Flow:** Explore animated fractals and shader fields with interactive controls.
- **Neural Growth:** Grow and brush living NCA textures with trained checkpoints, geometry transforms, and temporal effects.
- **Neural Re-Synthesis:** Inspect a still image over 1–8 progressive Shader Baseline passes, with wipe, filmstrip, drift, and edge-map views.
- **Cortical Dream Dome:** Explore a 360° panoramic photo dome with live Neural Growth NCA relief, bio-sheen, autonomous drift, audio-reactive ripples, and optional MI-GAN outpainting.
- **3D Cortical Topography:** Orbit a photo-derived surface with depth and neural relief, animated cortical waves, and pan/zoom controls.
- **Neuron Explorer:** Open the preview library from About → Neural Growth to browse InceptionV3 channels, generate/cache feature previews, and bookmark favorites.
- **Workbench:** Shared controls, Saved Runs, browser training, model-specific PNG/GIF export, and audio/LFO modulation.

---

## Getting Started

### Requirements

- Modern desktop browser with **WebGL2** support
- **Node.js 24+**

### Run locally

```sh
npm ci
npm run dev
```

Open `http://127.0.0.1:8080` in your browser.

### Build and Test

```sh
# Build static site to dist/
npm run build

# Run unit tests and browser tests (Playwright)
npm test
npx playwright install chromium
npm run test:browser
```

---

## How It Works and Performance Tips

- **Local data:** Uploaded images are processed in the browser; saved runs and preview caches use browser storage.
- **GPU and resolution:** WebGL2 is required. Lower the simulation grid or preview resolution if NCA growth or feature-preview generation becomes slow.
- **Neuron previews:** Generate previews on demand or in a cancellable background batch; enable local caching to reuse them after reload.
- **Neural Growth diagnostics:** Press **D** outside an input, or open `/?growthDebug=1`, to show the collapsible Vitality diagnostics panel. It uses cached telemetry and separates recovery blockers from field state. **Force Probe** requests one fenced asynchronous sample, including while paused. **Test Spore** uses the production dose and protection masks, requires a running clock and fresh probe, and bypasses recovery opt-in/baseline learning only. **Raw State View** shows all twelve encoded channels; normal PNG snapshots and saved settings exclude this debug view. Upstream shader NaN/Inf detection remains unavailable.

---

## Neural Re-Synthesis · Milestone A

Select **Neural Re-Synthesis** in Lab. Geometry, Still Life, and Fine Lines are
small original MIT-licensed SVG studies served locally; no weight download is
needed. PNG/JPEG/WebP uploads stay in memory. Commons has preset-query buttons
and retains per-image source/author/license attribution; it has no text field.

**Run Passes** applies local contrast at two scales, tone/color treatment, and
edge weighting over 1–8 iterations. **Original Rescue** blends the original back
on each pass. Focused Crop uses 60% of each image dimension and can be positioned
with X/Y controls. Inputs are capped at a 2048-pixel long edge; model resolution
is 25–100% of that input/crop, with a separate 1024-pixel processing cap.

Output, Wipe Compare, Filmstrip, Delta / Drift Map (absolute RGB difference ×4),
and Sobel Conditioning inspect the completed passes. Pre-Pass HUD is baked into
processing input; Post-Pass HUD is display-only. Pass settings take effect on
Run. The viewport clock and 0–60 FPS cap are independent of pass scheduling;
zero uses explicit image/inspection updates. Navigation pauses a run; switching
models cancels it and clears its source/history to release resources. PNG exports the selected
inspection at its native processing dimensions. GIF, Saved Runs, and larger
inference exports are disabled for this session-only mode.

The **Weights** drawer validates local folders containing `resynthesis-pack.json`.
The version-1 `sd15-lcm` schema requires `unet`, `vae_encoder`, and `vae_decoder`
graph roles, with an optional `upscaler`; each graph declares its relative path
and external-data sidecars. Exact bytes, SHA-256 checksums, and an immutable
revision distinguish integrity-checked packs from visibly unverified imports.
OPFS is preferred, with Cache API as an alternative; weights are streamed into
one storage backend and partial transactions are removed on cancel/failure.
Local imports validate declared files and checksums, **not** ONNX tensor/operator
compatibility. Cache checksums are integrity checks, not publisher signatures.

`createTargetPackTemplate()` in
`assets/js/models/neural-resynthesis/pack-loader.js` describes the future
`skillsafeai/dreamshaper-8-lcm-onnx-webgpu` UNet/decoder plus a compatible SD 1.5
encoder, and optional `skillsafe-ai/adcsr-x4-onnx-webgpu`. Its revisions, URLs,
sizes, and checksums are deliberately unset: these packs are not bundled,
downloaded, or executable in A. Milestone B will validate the pack and add VAE
Round-Trip / Full Denoise. Its isolated worker requires WebGPU and disables CPU
EP fallback; ORT's required asyncify WASM support binary remains shipped.
Existing TFJS/Inception, depth, and MI-GAN features keep their existing runtimes.
Retired DigiFace/Dream saved runs retain their records/thumbnails and open this
lab with defaults rather than replaying incompatible parameters.

## Project Structure

```text
assets/js/app/       UI controls, rendering loop, and view controllers
assets/js/models/    Adapters and parameter definitions for models
assets/js/core/      Runtime loaders, storage, and shared utilities
assets/js/training/  Browser-side training scripts and benchmarks
models/              Bundled neural net checkpoints and notices
tools/               Build scripts and integrity checks
tests/               Playwright browser tests and unit tests
```

---

## Credits and Attribution

This is a personal open-source project building on research and open tooling across generative art and machine learning:

- **Neural Cellular Automata:** Inspired by the work of Alexander Mordvintsev, Eyvind Niklasson, Ettore Randazzo, and the Distill team (_[Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/)_).
- **Inception feature previews:** The browser uses InceptionV3. Some imported autonomous NCA models were trained against Inception v1 (GoogLeNet) feature objectives.
- **Libraries:** [TensorFlow.js](https://www.tensorflow.org/js) and [ONNX Runtime Web](https://onnxruntime.ai/).

### License

- Application source code is licensed under **[MIT](LICENSE)**.
- Checkpoints and external datasets retain their respective research/source licenses. See `THIRD_PARTY_NOTICES.md` for details.
