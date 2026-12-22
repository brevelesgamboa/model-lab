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

## Neural Re-Synthesis · Milestones B1 + B2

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

**Processing Mode** selects Shader Baseline, **VAE Round-Trip · WebGPU**, or
**Full Denoise · WebGPU (B2)**. Both neural modes fit/pad the working input to
**512 × 512**, then remove padding and restore its working aspect ratio.
The percentage resolution control applies to Shader Baseline, including an
explicitly labelled Shader Baseline fallback. VAE Round-Trip reconstructs the
image without a UNet or Prior Preset; Full Denoise applies LCM denoising with
the selected bundled conditioning embedding. Run Passes owns a finite job:
CLOCK and tab visibility affect viewport drawing, while explicit Pause finishes
the active pass and Resume continues the remaining passes.

Neural Re-Synthesis and Neural Growth Photo Guide share one Wikimedia Commons
browser: free-text/Enter search, license filters, quick searches, and attributed
result cards. Re-Synthesis offers Still Life, Architecture, Landscape, and
Portrait chips. Review each image's source and license. Weight mutations disable
the browser and cancel stale searches/selections; only HTTP(S) result URLs are
accepted.

The **Weights** drawer downloads the explicitly requested, pinned
`SimianLuo/LCM_Dreamshaper_v7` encoder/decoder pair (334,869,412 bytes), or imports
a local folder with `resynthesis-pack.json`. The shipped v2 manifest is
`assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json`. Every graph,
sidecar or typed resource has its own repository, full commit SHA, source path,
byte count and checksum, distinct from the local cache path. Profiles reuse
artifacts. OPFS is preferred; Cache API is the alternative. Content-addressed
artifacts are shared across packs, and their owning backend is remembered.
Cross-tab Web Locks serialize storage transactions where supported; browsers
without Web Locks reject weight mutations rather than risk concurrent writes.
Staging cleanup, replacement headroom checks, cancellation, and reference-aware
removal preserve committed packs. Legacy v1 imports remain visible but cannot
execute until revalidated as v2. Checksums verify integrity, not publisher identity.
Actual session tensor names, dtypes and dimensions are checked separately on Run.

The B2 catalog entry adds the pinned `skillsafeai/dreamshaper-8-lcm-onnx-webgpu`
`int8/unet_int8.onnx` (861,356,871 bytes), reusing the exact SimianLuo VAEs
as Option A. Its manifest is `dreamshaper-8-lcm-b2.json`; total unique pack bytes
are **1,196,226,283 (~1.2 GB)**. Upgrading from B1 needs approximately **861 MB
plus storage headroom**, rather than another copy of the VAEs. OPFS replacement
retains the previous usable pack until commit; approximately 20 MB free is not
enough for a new UNet. The drawer reports insufficient headroom before fetching.
File size is not working RAM: standalone UNet execution measured approximately
**2.2 GB RSS**, and browser/session memory depends on the driver and workload.

The pinned encoder originally samples its posterior. A narrowly pinned,
checksum-verified in-memory graph adaptation replaces its random-normal node
with scalar zero, yielding the posterior mean; original cached bytes remain
unchanged. Both B1 graphs use **raw latents**: factor `0.18215` is declared per
artifact, with no extra multiplication/division for this same-repository pair.
The later DreamShaper 8 decoder has different scaling ownership and is not used
by B1 or B2 Option A. Encoder, UNet (B2), and decoder sessions load/run/release
sequentially; ORT owns their devices after hardware-adapter preflight. The
isolated worker uses ORT 1.27 with CPU EP fallback
disabled. Its asyncify WASM support binary remains necessary glue; no CPU/WASM
neural fallback is available. Unsupported providers/contracts produce an explicit
Shader Baseline fallback reason. User cancellation and stale replies do not.
Session and worker release must finish before replacement allocation.

Four real float32 `[1,77,768]` conditioning assets total **946,176 bytes** and
provide B2 conditioning without a text encoder download. Empty Prompt is the
CLIP output for `""`, not zeros.
They are not loaded or applied by VAE Round-Trip. Provenance, prompts, tokenizer
IDs, source checksums and exact generator package versions are recorded in
`assets/embeddings/neural-resynthesis/manifest.json` and `NOTICE.md`.
`tools/generate-resynthesis-embeddings.py` accepts explicitly supplied, pinned
local inputs; builds and CI never download or execute a text encoder.

The Simian repository's MIT badge does not replace DreamShaper / Stable Diffusion
Open RAIL-M ancestry restrictions; review the drawer notices and
`THIRD_PARTY_NOTICES.md`. Real GPU support and visual fidelity require the
[manual B1 smoke test](verification/neural-resynthesis/B1-SMOKE.md), tailored to
AMD Rembrandt Radeon 660M/680M with Firefox. Headless CI uses mocked neural
sessions and tests the Shader Baseline fallback; it does not certify real GPU
inference. Existing TFJS/Inception, depth and MI-GAN runtime behavior is retained.
Retired DigiFace/Dream records and thumbnails remain available and open this lab
with safe defaults.

B2 uses Diffusers **v0.35.1** LCMScheduler equations (`sigma_data=0.5`,
`timestep_scaling=10`, `scaled_linear` betas `0.00085..0.012`, no guidance).
At strength 1, four steps select `[999,759,499,259]`. The app preserves its
effective-step budget `E=floor(steps*strength)`: for E>0 it uses the reference
`set_timesteps(E, strength)` original pool and evenly spaced indices. This is
distinct from passing the unscaled UI step count to Diffusers. Strength 0 or E=0
bypasses the UNet; one requested step therefore needs strength 1. JS noise is
deterministic per seed/pass, but is not PyTorch RNG bit-identical.

Reference Firefox 162 / Radeon 680M verification placed **252 encoder / 2192
UNet / 330 decoder** nodes on WebGPU with zero Memcpy modifications. The fresh
post-audit four-pass run measured **46.524 / 33.179 / 38.616 / 31.264 seconds**
with `ignoreBlocklist=false` and encoder byte cache hits on passes 2–4.
These are hardware-specific observations, not a
performance guarantee. `verification/neural-resynthesis/run-firefox-b2-smoke.mjs`
rechecks placement, continuous four-pass execution with zero Resume clicks,
device errors, cancellation, and release before switching to Folded Fractal.
It requires Firefox 162 and reports the explicit `--ignore-blocklist` setting;
portrait checks run only when a local `--portrait FILE` is supplied and are
otherwise reported skipped. AdcSR remains deferred.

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
