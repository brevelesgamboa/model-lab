#!/usr/bin/env python3
"""Reproduce the four B2 conditioning tensors from explicitly supplied local files.

This developer tool NEVER downloads models or tokenizers. It is not invoked by
prepare, build, check, or CI. CPU execution here curates small static assets; the
browser's neural engine remains WebGPU-only.

Reference environment: Python 3.11, numpy==2.4.3, onnxruntime==1.24.3,
transformers==4.57.3, tokenizers==0.22.2. See the asset NOTICE.md for commands.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

REPOSITORY = "skillsafeai/dreamshaper-8-lcm-onnx-webgpu"
COMMIT = "a310400909a293a7a937a54854910ed06469192b"
CONTRACT = "sd15-clip-vit-l14-dreamshaper8-lcm-a310400-f32-v1"
SOURCES = {
    "text_encoder.onnx": {
        "bytes": 246275486,
        "sha256": "43f7a91340052d59c370b842388a34d5c337fe7323b268ba8e7b55795a1ec6f5",
    },
    "tokenizer/vocab.json": {
        "bytes": 1059962,
        "sha256": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    },
    "tokenizer/merges.txt": {
        "bytes": 524619,
        "sha256": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    },
}
PRESETS = (
    ("neutral", "Neutral", "a detailed photograph, natural colors, balanced lighting"),
    (
        "weathered-natural",
        "Weathered Natural",
        "weathered natural surfaces, organic texture, subtle imperfections, natural light",
    ),
    (
        "micro-detail",
        "Micro-Detail",
        "fine intricate surface detail, crisp texture, high detail",
    ),
    ("empty-prompt", "Empty Prompt", ""),
)


def checked_file(file_path, source_path):
    """Reject a mismatched local source before importing heavy developer tools."""
    data = Path(file_path).read_bytes()
    expected = SOURCES[source_path]
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"Local {source_path} does not match the pinned source bytes/SHA-256.")
    return str(Path(file_path).resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True, type=Path, help="Existing pinned text_encoder.onnx")
    parser.add_argument("--vocab", required=True, type=Path, help="Existing pinned tokenizer/vocab.json")
    parser.add_argument("--merges", required=True, type=Path, help="Existing pinned tokenizer/merges.txt")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    encoder = checked_file(args.encoder, "text_encoder.onnx")
    vocab = checked_file(args.vocab, "tokenizer/vocab.json")
    merges = checked_file(args.merges, "tokenizer/merges.txt")
    # Even a dependency that ordinarily consults a model hub must stay offline.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import onnxruntime as ort
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer(
        vocab_file=vocab,
        merges_file=merges,
        bos_token="<|startoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        model_max_length=77,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(encoder, sess_options=options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (
        len(inputs) != 1
        or inputs[0].name != "input_ids"
        or inputs[0].type != "tensor(int64)"
        or inputs[0].shape != [1, 77]
    ):
        raise ValueError("Unexpected pinned text encoder input contract.")
    hidden_state = next((value for value in outputs if value.name == "last_hidden_state"), None)
    if hidden_state is None or hidden_state.type != "tensor(float)" or hidden_state.shape != [1, 77, 768]:
        raise ValueError("Pinned encoder has no matching float32 last_hidden_state output.")
    args.output.mkdir(parents=True, exist_ok=True)
    presets = []
    for preset_id, label, prompt in PRESETS:
        tokens = tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="np",
        )["input_ids"].astype(np.int64)
        if tokens.shape != (1, 77):
            raise ValueError("Unexpected tokenizer dimensions.")
        values = session.run(["last_hidden_state"], {"input_ids": tokens})[0]
        if values.shape != (1, 77, 768) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("Unexpected or non-finite conditioning tensor.")
        # Explicit little-endian IEEE float32, never a host-endian implicit dump.
        data = np.asarray(values, dtype="<f4").tobytes(order="C")
        filename = f"{preset_id}.f32"
        (args.output / filename).write_bytes(data)
        presets.append({
            "id": preset_id,
            "label": label,
            "prompt": prompt,
            "path": filename,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "dtype": "float32",
            "byteOrder": "little-endian",
            "dimensions": [1, 77, 768],
            "inputIds": tokens.reshape(-1).tolist(),
        })
    manifest = {
        "version": 1,
        "conditioningContractId": CONTRACT,
        "purpose": "Bundled conditioning for Milestone B2; VAE Round-Trip does not consume embeddings.",
        "source": {
            "repository": REPOSITORY,
            "commitSHA": COMMIT,
            "artifacts": [
                {"repoPath": repo_path, **metadata}
                for repo_path, metadata in SOURCES.items()
            ],
            "converter": "skillsafeai",
            "upstream": "Lykon/dreamshaper-8-lcm; Stable Diffusion 1.5 / OpenAI CLIP ViT-L/14",
            "upstreamCommitSHA": "4645d8bc6a8e6b106d21606d63e8460cdad4f1a6",
            "license": "CreativeML Open RAIL-M model ancestry; see NOTICE.md",
        },
        "generation": {
            "tool": "tools/generate-resynthesis-embeddings.py",
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "onnxruntime", "transformers", "tokenizers", "regex")
            },
            "provider": "CPUExecutionProvider (offline developer asset generation only)",
            "threads": 1,
            "graphOptimization": "ORT_DISABLE_ALL",
            "output": "last_hidden_state (final CLIP hidden state; no pooled-output substitution)",
            "encoderContract": {
                "inputs": [{"name": value.name, "dtype": value.type, "dimensions": value.shape} for value in inputs],
                "outputs": [{"name": hidden_state.name, "dtype": hidden_state.type, "dimensions": hidden_state.shape}],
            },
            "tokenization": "CLIPTokenizer; BOS 49406; EOS/pad 49407; lower-case; truncate/pad to 77",
            "network": "disabled; every model/tokenizer source is a checked local file",
        },
        "presets": presets,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    for value in presets:
        print(f"{value['id']}: {value['bytes']} bytes {value['sha256']}")


if __name__ == "__main__":
    main()
