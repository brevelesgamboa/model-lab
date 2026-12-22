# Third-party components and model assets

## Application code

gl-bench's own source code and documentation are MIT-licensed; see LICENSE. This grant does not automatically cover third-party components or model weights. Their applicable terms are documented below and in each model notice.

## Browser runtimes

- TensorFlow.js and its WebGPU backend, version 4.22.0: Apache-2.0. License text: licenses/tensorflow-Apache-2.0.txt. Source: https://github.com/tensorflow/tfjs/tree/tfjs-v4.22.0
- ONNX Runtime Web, version 1.27.0: MIT. License text: licenses/onnxruntime-MIT.txt. Source: https://github.com/microsoft/onnxruntime/tree/v1.27.0

Generated runtime folders retain these license files. Development dependencies are not shipped in the static build; their upstream package licenses remain in node_modules.

## Neural weights

Runtime licensing is separate from the rights to model weights and datasets.

- Inception graph: SHA-256 10256b8f8d3afd623a0ce762417a27e106c41f6f8582152fb32f6dcf03123849. Full shard inventory: tools/model-assets.json. The graph identifies InceptionV3/TF-Slim operations; this is not evidence of the checkpoint's original download source or license. Original checkpoint source, conversion history, and redistribution authority are not recorded.

The shared Inception graph's rights remain an unresolved public-release blocker. It is not represented as unrestricted open-source weights. The standalone Inception Dream and DigiFace adapters and DigiFace weights have been retired; historical verification documents are preserved.

## Texture NCA (Neural Growth)

- Published checkpoint: `models/neural-growth/checkpoint.json`, local name
  Vesicle Study, upstream `mixed4c_439`, index 41. Authors: Eyvind Niklasson,
  Alexander Mordvintsev, Ettore Randazzo, and Michael Levin.
  [Self-Organising Textures](https://distill.pub/selforg/2021/textures/).
  CC-BY-4.0 under the pinned Distill repository license; extraction does not
  train or requantize weights. Preserve [NOTICE.md](models/neural-growth/NOTICE.md)
  with redistributed copies. The project's MIT grant does not cover this asset.
- `assets/js/models/neural-growth/runtime.js` is adapted from Google Research's
  Texture NCA browser implementation under Apache-2.0. License text:
  [licenses/neural-growth-Apache-2.0.txt](licenses/neural-growth-Apache-2.0.txt).
  Pinned references, changes, hashes, numerical conventions, and reproduction
  are documented in the same model notice.

- Original Organic Structures checkpoints use original AI-generated targets and
  newly trained dense weights, initialized from scratch with no pretrained image
  network. These weights have an explicit separate MIT grant in
  [the pack notice](models/neural-growth/organic-structures/NOTICE.md). Source
  targets, generation prompts, and the development-only trainer remain in the
  source repository; they are not downloaded by the application.

Vesicle Study is a published reference, not an original gl-bench checkpoint.
Upstream terms do not independently establish all original training-data rights.
The separate Inception release review remains outstanding.

## Other external resources

3D Cortical Topography optionally downloads Depth Anything V2 Small from
[ONNX Community](https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX),
revision `c3b67641fd837b2368757101311e5d21e511441e`, using `model_q4.onnx` and
`model_q4.onnx_data`. The model repository declares Apache-2.0; upstream code
and Small checkpoint: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).
These weights are fetched by the browser and are not included in the static
build. Photos are processed locally. The topography renderer reuses the depth
map; its moving surface uses analytic log-polar wave patterns.

Cortical Dream Dome reuses the same depth service and the existing bundled
Inception graph. It runs one forward pass for a selected channel and displaces
an inward-facing sphere with the normalized activation map. Its manual
Dream mode additionally runs multi-step gradient ascent in a dedicated worker.
It defaults to luminance-only updates and mirrored spherical wrapping. Optional
MI-GAN mode protects the central photo while synthesizing its surroundings. Downloaded model files may be retained in browser Cache Storage; photos
and Dream textures are not persisted by that cache. Its rings, rays, spirals
and honeycomb are analytic
log-polar patterns inspired by
[Bressloff et al. (2001)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1088430/),
not a numerical implementation of their cortical neural-field equations.

Google Fonts supplies Gajraj One and IBM Plex Mono/Sans via optional network stylesheets; local system fonts provide fallbacks. Wikimedia Commons search returns individually licensed media; attribution/license metadata must be retained and reviewed per asset. User-provided images and browser-trained models remain the user's responsibility.

Runtime licenses do not grant rights to model weights or training data.

## Optional MI-GAN inpainter

The optional `models/inpainting/migan_pipeline_v2.onnx` comes from
[the author's model repository](https://huggingface.co/andraniksargsyan/migan/blob/main/migan_pipeline_v2.onnx),
SHA-256 `6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b`.
Upstream [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) and its weights
are MIT-licensed; see `licenses/migan-MIT.txt` and upstream `LICENSE-WEIGHTS`.
The model is not committed here or downloaded automatically. A build includes
it only if that exact file has been installed locally. The file picker also
accepts compatible pipeline exports, stores successfully compiled weights in
IndexedDB when available, and processes photos locally in a worker.
The pipeline takes uint8 NCHW RGB and a uint8 mask (255 known, 0 missing), not
normalized floats. It was designed for flat-image inpainting; a large 360 fill
may repeat textures or invent implausible content. The renderer enforces rear
and pole continuity separately.

## Neural Re-Synthesis study scenes and future packs

The three SVG studies in `assets/studies/neural-resynthesis/` are original
gl-bench procedural vector drawings under MIT; see their `NOTICE.md`. No
external photos, fonts, or weights are embedded in them. Commons selections
retain each result's attribution and source/license link in the session.

Milestone B1 optionally downloads the VAE encoder and decoder from
[SimianLuo/LCM_Dreamshaper_v7](https://huggingface.co/SimianLuo/LCM_Dreamshaper_v7/tree/a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5),
commit `a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5`. The two original ONNX files total
334,869,412 bytes; exact source paths, sizes and SHA-256 values are recorded in
`assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json` and displayed
in Weights. No VAE weights are bundled. The export is distributed by the SimianLuo
repository (ONNX export PR #11); its repository badge says MIT. That badge does
not supersede restrictions inherited through `digiplay/DreamShaper_7` and Stable
Diffusion ancestry, including CreativeML Open RAIL-M use restrictions. Read the
pinned converter card and linked upstream model card/license before using it.
A pinned in-memory graph adaptation substitutes scalar-zero noise in the encoder
to obtain a deterministic posterior mean. It is identified separately from the
unaltered cached source file, with source and derived checksums in the manifest.
This is application adaptation code, not a claim of upstream endorsement.

Four bundled conditioning tensors are generated from the pinned
`skillsafeai/dreamshaper-8-lcm-onnx-webgpu` CLIP export, commit
`a310400909a293a7a937a54854910ed06469192b`, derived from
`Lykon/dreamshaper-8-lcm` commit `4645d8bc6a8e6b106d21606d63e8460cdad4f1a6`
and OpenAI CLIP / Stable Diffusion 1.5 ancestry. These assets inherit the model
ancestry and applicable Open RAIL-M restrictions; they are not covered merely
by this application's MIT source license. Their exact prompts, input tokens,
source tokenizer and graph checksums, binary checksums, offline generator
versions, and notices appear in
`assets/embeddings/neural-resynthesis/manifest.json` and `NOTICE.md`.
The real Empty Prompt tensor encodes the empty string. The 946,176 bytes of
tensors reserve a future B2 conditioning slot and are not consumed by B1 VAE
Round-Trip. No text encoder graph is bundled or automatically downloaded by
normal builds/CI. Full Denoise, mixed decoder checks and AdcSR remain deferred.
