# B1 real WebGPU smoke test

Run this on your AMD Rembrandt / Radeon 660M or 680M in Firefox first; record the
exact GPU, OS, browser version and driver. Chrome with hardware acceleration is a
useful second browser. Do not enable unsafe WebGPU flags or accept a software
adapter as a real-GPU pass. If `navigator.gpu` is unavailable, record that browser
as unsupported and confirm the labelled Shader Baseline fallback. Record
`shader-f16` support as a capability; the initial float32 VAE pair does not require
it. Automated SwiftShader tests do not certify neural execution.

## 1. Delivery, source, and local-folder equivalence

Use Node >=24. From the repository root, perform HEAD requests only:

```sh
node tools/verify-resynthesis-delivery.mjs \
  assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json \
  --origin http://localhost:8787 \
  --origin https://YOUR_ACCOUNT.github.io > /tmp/resynthesis-head.jsonl
```

Use your actual localhost port and GitHub Pages origin (the origin excludes the
project subpath). Inspect every redirect, final host/status, allowed origin,
exact content length, range support, validators and exposed headers. Signed URL
query parameters are omitted from the report. This script never downloads
weights. HEAD success is not proof that browser GET bodies are readable.

Build and serve normally, open **Neural Re-Synthesis → Weights**, inspect the
converter/upstream license ancestry and pinned source SHAs, then explicitly
download the VAE pack. Keep DevTools Network open: verify successful readable
GET responses, no text encoder or UNet request, exact bytes and SHA-256 success,
and only one owning storage backend. Export/copy the same pinned manifest plus
its two graph files into a local folder and load that folder; its verified
artifact identities must match the browser download. Test on the actual
`/model-lab/` GitHub Pages subpath as well as localhost.

## Opt-in session-create diagnostics

Open `http://127.0.0.1:8080/?resynthesisLog=verbose#lab` (or add
`?resynthesisLog=verbose` before the hash on your GitHub Pages URL). Select
Neural Re-Synthesis and VAE Round-Trip, run once, then use **Weights → Export
Diagnostics** after any Shader Baseline fallback completes. Normal URLs leave
verbose capture off. `failedNeuralAttempt` retains the adapter/features,
role/stage, request/pass IDs, source checksum, transform identity, the event
snapshot up to failure, and the last 400 captured worker console lines. Normal
console output still appears in Firefox. Capture is installed before ORT loads;
look for earlier missing-kernel or CPU-preference messages, since strict
rejection may precede ORT's final “Node placements” report.

The checksum-verified encoder and decoder ONNX metadata use these exact symbolic
axes: encoder `sample [batch_size,num_channels,height,width]` →
`latent_sample [batch_size,num_channels_latent,height_latent,width_latent]`;
decoder reverses them. The fixed B1 contract corresponds to
`{batch_size:1,num_channels:3,height:512,width:512,num_channels_latent:4,height_latent:64,width_latent:64}`.
Session creation now applies that map only to the role-matched, checksum-pinned
Simian graphs, including local packs that reference the same artifacts. The
`session-create` event exports the applied map so a fresh Firefox capture can
confirm the updated worker ran. A session that fails creation cannot provide
actual ORT session metadata; the original symbols above were inspected directly
from the pinned ONNX files.

With verbose capture enabled, rerun once and look for
`FreeDimensionOverrideTransformer modified: 1`, followed by
`ConstantFolding modified: 1` on a later optimizer iteration. Confirm both roles
complete session creation without CPU placement, then execute the full pass.
The shipped ORT 1.27 optimizer folded both attention `ConstantOfShape`/`Mul_2`
branches in a standalone optimizer test; strict WebGPU placement still requires
this real-GPU Firefox check. The application keeps
`session.disable_cpu_ep_fallback: "1"`. ORT may materialize a 64 MiB zero attention
bias internally per sequential session; include this in peak-memory observations.

## 2. Adapter, graph I/O, and scaling

Choose **VAE Round-Trip**, **Full Frame**, one pass, **HUD Off**, and **Original
Rescue 0**. Use a local 512×512 color/gradient still first. Record the worker's
adapter/features/limits and actual ORT session metadata using **Weights → Export Diagnostics** after completion (the JSON also includes pass MSE/PSNR and initialize/pass/release timings); selecting a neural mode
alone is not evidence of WebGPU execution. The expected pinned source contracts
are float32 NCHW:

| Role    | Input                                | Output                               |
| ------- | ------------------------------------ | ------------------------------------ |
| Encoder | `sample [1,3,512,512]`, RGB `[-1,1]` | `latent_sample [1,4,64,64]`          |
| Decoder | `latent_sample [1,4,64,64]`          | `sample [1,3,512,512]`, RGB `[-1,1]` |

The upstream encoder contains random posterior sampling. B1 must use its narrowly
verified posterior-mean graph adaptation, not claim the original graph is
deterministic. Record that adaptation in the diagnostics. The same-repository
VAE pair takes/emits **raw** VAE latents; the `0.18215` diffusion scale cancels for
this Round-Trip and must not be applied twice. The future DreamShaper 8 decoder
instead accepts scaled latents and divides internally; it remains an A/B/B2
candidate. Do not substitute it silently.

To collect diagnostics without relying on private app globals, first switch the
visible app to Folded Fractal so it releases this mode. Run the following explicit
developer test in that page's DevTools console. It uses the already verified local
pack, requests no download, and releases its own worker after completion:

```js
const [{ NeuralResynthesisModel }, { PackLoader }] = await Promise.all([
  import(new URL("assets/js/models/neural-resynthesis.js", document.baseURI)),
  import(
    new URL(
      "assets/js/models/neural-resynthesis/pack-loader.js",
      document.baseURI,
    )
  ),
]);
const store = new PackLoader();
const pack = await store.inspect("simian-lcm-dreamshaper-v7-vae-b1");
if (!pack?.executionReady)
  throw new Error("Import/download and verify the B1 VAE pack first.");
const still = new Image();
still.src = new URL(
  "assets/studies/neural-resynthesis/geometry.svg",
  document.baseURI,
);
await still.decode();
const smoke = new NeuralResynthesisModel();
smoke.setSource(still, "B1 Geometry smoke");
smoke.setWeightPack(pack);
try {
  await smoke.start({
    processingMode: "vae-roundtrip",
    passes: 1,
    regionMode: "full-frame",
    hudOverlay: "off",
    originalRescue: 0,
  });
  console.log(smoke.getState(), smoke.getDiagnostics());
  if (smoke.getState().fallbackReason)
    throw new Error("Fallback is not a neural validation pass.");
} finally {
  await smoke.dispose();
}
```

Confirm each session requests only the validated WebGPU device with
`disable_cpu_ep_fallback: "1"`. An unsupported operator must produce a visible
Shader Baseline fallback, never CPU/WASM neural inference. Record initialization,
encoder execution, awaited encoder release, decoder initialization/execution and
awaited release in order. At no point should both VAE sessions remain resident.

## 3. Image fidelity and reversible sizing

Use **Geometry** as a reproducible non-square study, Full Frame, one pass, HUD
Off, Rescue 0. Export the native-size PNG. Its dimensions/aspect ratio must match
the working original after reversible fit/padding; no 512×512 stretch or retained
padding. Check wide and tall local stills too, then Focused Crop: it continues to
show the selected crop itself, not a composite into the full frame.

For Geometry Full Frame, paste this helper into the page's DevTools console and
choose the exported PNG. It compares RGB pixels against the same browser's SVG
rasterization and reports PSNR (alpha is excluded). No image is uploaded:

```js
const pick = document.createElement("input");
pick.type = "file";
pick.accept = "image/png";
pick.onchange = async () => {
  const output = await createImageBitmap(pick.files[0]);
  const original = new Image();
  original.src = new URL(
    "assets/studies/neural-resynthesis/geometry.svg",
    document.baseURI,
  );
  await original.decode();
  if (
    output.width !== original.naturalWidth ||
    output.height !== original.naturalHeight
  )
    throw new Error(
      "Unexpected native dimensions: compare matching Full Frame geometry.",
    );
  const canvas = document.createElement("canvas");
  canvas.width = output.width;
  canvas.height = output.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(original, 0, 0);
  const a = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(output, 0, 0);
  const b = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  let error = 0;
  for (let i = 0; i < a.length; i++)
    if (i % 4 !== 3) error += (a[i] - b[i]) ** 2;
  const mse = error / (canvas.width * canvas.height * 3);
  console.table({
    width: canvas.width,
    height: canvas.height,
    mse,
    psnrDb: mse ? 10 * Math.log10(255 ** 2 / mse) : Infinity,
  });
  output.close();
};
pick.click();
```

Record PSNR rather than assigning an unmeasured pass threshold. Reconstruction
loss against the original is different from numerical parity against an offline
VAE reference. For parity, feed identical preprocessed pixels through the same
posterior-mean graph/scaling contract and compare decoded float32 outputs before
RGB clamping. Repeat the same input twice: the deterministic Round-Trip outputs
must match within the recorded numerical tolerance.

## 4. Progressive lifecycle and visible semantics

1. Run eight passes; record cold initialization, each completed pass, total time,
   and browser/system GPU-memory observations. JS heap and file size are not VRAM.
2. During a slow pass, pan/inspect existing frames and confirm viewport redraws
   stay responsive. Cancel; stale progress/frames must not replace the stopped
   result or start Shader Baseline. Start again and confirm release completed
   before replacement sessions allocate.
3. Switch to another model during encoder initialization and during decoder
   execution. Return and run again; check no late frames, orphan workers, retained
   sessions, duplicate downloads or unhandled rejections. Repeat leaving/returning
   to the Lab view. Record reentry timing and memory after release settles.
4. Check Pre-Pass HUD enters the reconstruction; Post-Pass only changes display.
   Neural HUD must say VAE Round-Trip. Rescue 100 should restore the fixed working
   original; Delta remains difference from that original after Rescue, not merely
   difference from the previous pass. Wipe, Filmstrip and Conditioning stay usable.
5. Confirm percent resolution is disabled/separated for fixed 512×512 neural
   execution; Shader Baseline retains its prior behavior. Full Denoise stays
   visibly pending B2. Test deliberate missing WebGPU/session failure and verify
   the fallback explanation; user cancellation must not trigger it.

Save the HEAD report, browser/adapter metadata, graph I/O and adaptation/scaling
details, PSNR/repeatability results, timings and failures with your hardware
description. B1 code/CI completion does not certify this hardware gate.
