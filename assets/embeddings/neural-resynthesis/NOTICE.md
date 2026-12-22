# Bundled Neural Re-Synthesis conditioning

These four little-endian IEEE float32 tensors are actual outputs of the pinned
DreamShaper 8 LCM ONNX CLIP text encoder, not random vectors or zero placeholders.
Each tensor has dimensions `[1,77,768]` and is 236,544 bytes; the four binaries
total 946,176 bytes. `empty-prompt.f32` is the encoder result for the empty string,
using BOS followed by EOS/padding tokens. VAE Round-Trip does not consume these
tensors; they provide the conditioning interface reserved for Full Denoise B2.

Converter/export repository: **skillsafeai/dreamshaper-8-lcm-onnx-webgpu**, commit
`a310400909a293a7a937a54854910ed06469192b`.

Upstream ancestry: **Lykon/dreamshaper-8-lcm**, Stable Diffusion 1.5, and OpenAI
CLIP ViT-L/14. The converter identifies upstream DreamShaper commit
`4645d8bc6a8e6b106d21606d63e8460cdad4f1a6`. The export advertises
**CreativeML Open RAIL-M**. The project MIT
license applies to the generator/application code; it does not replace upstream
model licenses or their use restrictions. Treat these model-derived conditioning
assets as subject to the applicable model terms. Model access/public hosting is
not an assertion of unrestricted use. Consult the complete source notices:

- [Pinned converter/model card](https://huggingface.co/skillsafeai/dreamshaper-8-lcm-onnx-webgpu/blob/a310400909a293a7a937a54854910ed06469192b/README.md)
- [DreamShaper 8 LCM upstream card](https://huggingface.co/Lykon/dreamshaper-8-lcm)
- [CreativeML Open RAIL-M license and use restrictions](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/LICENSE)
- [OpenAI CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE)

`manifest.json` records the exact prompts, all 77 input token IDs, source sizes
and SHA-256 checksums, output checksums, output selection, tokenizer behavior,
and developer generation environment. No user text encoder download is needed.

## Reproduce explicitly, offline

Use an isolated developer environment with Python 3.11 and these pinned packages:

```sh
python3.11 -m venv /tmp/resynthesis-embedding-tools
/tmp/resynthesis-embedding-tools/bin/pip install numpy==2.4.3 onnxruntime==1.24.3 transformers==4.57.3 tokenizers==0.22.2 regex==2026.12.19
```

Manually obtain `text_encoder.onnx`, `tokenizer/vocab.json` and
`tokenizer/merges.txt` from the pinned converter commit above. Keep those files
outside this repository. The generator checks their exact bytes/checksums before
using them and never accesses the network. Run:

```sh
/tmp/resynthesis-embedding-tools/bin/python tools/generate-resynthesis-embeddings.py \
  --encoder /path/to/local/text_encoder.onnx \
  --vocab /path/to/local/tokenizer/vocab.json \
  --merges /path/to/local/tokenizer/merges.txt \
  --output /tmp/reproduced-resynthesis-embeddings
```

Compare the four output SHA-256 values with the committed manifest. Generation
uses one-thread ONNX Runtime CPU with graph optimizations disabled, solely as an
offline asset curation tool. The browser never invokes it and never uses a CPU or
WASM neural execution provider. Normal builds, prepares, checks, and CI do not
install this tooling, download the encoder, or regenerate the tensors.

Last-hidden-state float32 bytes can vary across runtime versions/hardware. A
different result must be reviewed with its environment and provenance recorded;
do not silently rewrite the committed checksums. In this reference environment,
two independent runs produced identical bytes for every preset.
