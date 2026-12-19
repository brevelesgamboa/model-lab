#!/usr/bin/env python3
"""Standalone PyTorch + VGG Texture NCA trainer exporting gl-bench checkpoints.

Trains a 12-channel quantized Neural Cellular Automata matching gl-bench's exact
WebGL2 TextureNcaRuntime (identity, Sobel X, Sobel Y, Laplacian perception,
[49, 96] + [97, 12] dense layers with uint8 straight-through quantization, and
asynchronous 50% half-grid updates) using balanced VGG16/VGG19 Sliced
Wasserstein loss. Includes a stdlib-only local debug workbench (--ui).

Zero repository files are required at runtime. Download this single file and run:
  pip install torch torchvision pillow numpy
  python train_texture_nca.py --target texture.png --out custom.json
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

# HSA reads this during runtime initialization, so parse it before any torch import
# (including indirect imports through torchvision). The full CLI reuses this parser.
_amd_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_amd_parser.add_argument(
    "--amd-gfx-override",
    metavar="VERSION",
    help="Set HSA_OVERRIDE_GFX_VERSION before importing torch (RX 6700 XT: 10.3.0). Existing environment wins.",
)
_amd_args, _ = _amd_parser.parse_known_args()
if _amd_args.amd_gfx_override:
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", _amd_args.amd_gfx_override)

try:
    import numpy as np
    from PIL import Image, ImageOps
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as tv_models
except ImportError as exc:
    missing = exc.name or "required package"
    sys.stderr.write(
        f"Missing Python dependency ({missing}). Install dependencies with:\n"
        "  pip install torch torchvision pillow numpy\n"
        "AMD on Linux: use PyTorch ROCm wheels instead; see https://pytorch.org/get-started/locally/\n"
    )
    sys.exit(1)

CHANNELS = 12
PROFILE = "latent-field-texture-nca-v1"
STARTUP_GRID_SIZE = 128
DEFAULT_WEIGHT_SCALES = (4.0, 2.0)
PERCEPTION_FILTERS = (
    (0, 0, 0, 0, 8, 0, 0, 0, 0),
    (-1, 0, 1, -2, 0, 2, -1, 0, 1),
    (-1, -2, -1, 0, 0, 0, 1, 2, 1),
    (1, 2, 1, 2, -12, 2, 1, 2, 1),
)
VGG_TAP_INDICES = {
    "vgg16": (1, 6, 11, 18, 25),  # relu1_1, relu2_1, relu3_1, relu4_1, relu5_1
    "vgg19": (1, 6, 11, 20, 29),  # relu1_1, relu2_1, relu3_1, relu4_1, relu5_1
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ROCM_INSTALL_HINT = (
    "Install PyTorch ROCm wheels in your active Python environment: "
    "python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.1 "
    "(use a fresh venv if CUDA/CPU wheels are already installed). "
    "For RX 6700 XT / gfx1031, try --amd-gfx-override 10.3.0."
)
ROCM_ACCESS_HINT = (
    "Check /dev/kfd and /dev/dri/renderD* access (video/render groups), "
    "the AMD driver, and GPU visibility. For RX 6700 XT / gfx1031, "
    "try --amd-gfx-override 10.3.0 (HSA_OVERRIDE_GFX_VERSION=10.3.0)."
)


def sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw.lower()).strip("-_")
    return (cleaned[:64] or "custom-texture")


def sanitize_name(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip()
    return (cleaned[:80] or "Custom Texture")


def resolve_device(preference: str) -> torch.device:
    pref = preference.lower().strip()
    if pref == "rocm":
        if torch.version.hip is None:
            raise RuntimeError("ROCm requested via --device rocm, but this PyTorch build has no HIP support. " + ROCM_INSTALL_HINT)
        if not torch.cuda.is_available():
            raise RuntimeError("ROCm/HIP is installed, but no AMD GPU is available. " + ROCM_ACCESS_HINT)
        # PyTorch deliberately exposes HIP devices through its cuda API.
        return torch.device("cuda")
    if pref == "cuda":
        if not torch.cuda.is_available():
            if torch.version.hip is not None:
                raise RuntimeError("ROCm/HIP is installed, but no AMD GPU is available. " + ROCM_ACCESS_HINT)
            raise RuntimeError("CUDA requested via --device cuda, but no CUDA GPU is available.")
        return torch.device("cuda")
    if pref == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested via --device mps, but Apple Silicon MPS is unavailable.")
        return torch.device("mps")
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def log_device(device: torch.device, preference: str) -> None:
    override = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    print(f"[offline-nca] torch={torch.__version__} HIP={torch.version.hip} CUDA={torch.version.cuda}")
    print(f"[offline-nca] HSA_OVERRIDE_GFX_VERSION={override if override is not None else 'not set'}")
    if device.type == "cuda":
        backend = f"ROCm/HIP {torch.version.hip}" if torch.version.hip is not None else f"NVIDIA CUDA {torch.version.cuda}"
        print(f"[offline-nca] accelerator={backend} GPU={torch.cuda.get_device_name(0)}")
    else:
        print(f"[offline-nca] accelerator={'Apple MPS' if device.type == 'mps' else 'CPU'}")
    if preference == "auto" and device.type == "cpu":
        if torch.version.hip is not None:
            hint = "ROCm/HIP reports no available GPU. " + ROCM_ACCESS_HINT
        elif sys.platform.startswith("linux"):
            build = f"NVIDIA CUDA {torch.version.cuda}" if torch.version.cuda else "CPU-only"
            hint = f"This {build} PyTorch build has no available GPU and no ROCm/HIP support. AMD GPUs need ROCm wheels. " + ROCM_INSTALL_HINT
        else:
            hint = "PyTorch reports no available CUDA/ROCm or Apple MPS accelerator; check your PyTorch build and GPU drivers."
        print(f"[offline-nca] auto fell back to CPU: {hint}", file=sys.stderr)


def periodic_pad2d(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Circularly pads NCHW tensor along H and W without backend-specific F.pad quirks."""
    if pad <= 0:
        return x
    out = x
    rem_h = pad
    while rem_h > 0:
        step_h = min(rem_h, out.shape[-2])
        out = torch.cat([out[:, :, -step_h:, :], out, out[:, :, :step_h, :]], dim=-2)
        rem_h -= step_h
    rem_w = pad
    while rem_w > 0:
        step_w = min(rem_w, out.shape[-1])
        out = torch.cat([out[:, :, :, -step_w:], out, out[:, :, :, :step_w]], dim=-1)
        rem_w -= step_w
    return out


class QuantizeSTE(torch.autograd.Function):
    """Exact uint8 quantization forward pass matching TextureNcaRuntime; inward saturated grads pass."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, scale: float, center: float) -> torch.Tensor:
        ctx.save_for_backward(value)
        ctx.scale = float(scale)
        ctx.center = float(center)
        byte_val = torch.floor(
            torch.clamp((value / ctx.scale) * 255.0 + ctx.center, 0.0, 255.0) + 0.5
        )
        return ((byte_val - ctx.center) / 255.0) * ctx.scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (original,) = ctx.saved_tensors
        lower = -ctx.center * ctx.scale / 255.0
        upper = (255.0 - ctx.center) * ctx.scale / 255.0
        below = original < lower
        above = original > upper
        allowed = (
            (~(below | above))
            | (below & (grad_output < 0))
            | (above & (grad_output > 0))
        )
        return grad_output * allowed.to(grad_output.dtype), None, None


def quantize_ste(value: torch.Tensor, scale: float, center: float = 127.0, strength: float = 1.0) -> torch.Tensor:
    quantized = QuantizeSTE.apply(value, float(scale), float(center))
    if strength >= 1.0:
        return quantized
    continuous = value.clamp(-center * scale / 255.0, (255.0 - center) * scale / 255.0)
    return continuous + float(strength) * (quantized - continuous)


class StraightThroughClamp(torch.autograd.Function):
    """Clamps RGB channels to [-1, 1] in forward while preserving identity gradient."""

    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return torch.clamp(value, -1.0, 1.0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


class BoundPerSampleGrad(torch.autograd.Function):
    """Clips each batch sample's adjoint norm independently without amplifying small gradients."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, max_norm: float) -> torch.Tensor:
        ctx.max_norm = float(max_norm)
        return value

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        dims = tuple(range(1, grad_output.ndim))
        norm = torch.sqrt(grad_output.pow(2).sum(dim=dims, keepdim=True) + 1e-12)
        factor = torch.clamp(ctx.max_norm / norm, max=1.0)
        return grad_output * factor, None


def quantize_weights_to_bytes(values: np.ndarray, scale: float) -> List[int]:
    bytes_arr = np.clip(np.floor((values / scale) * 255.0 + 127.5), 0, 255).astype(np.uint8)
    return bytes_arr.reshape(-1).tolist()


def load_warm_start_checkpoint(path: Path | str | dict) -> Tuple[List[np.ndarray], Tuple[float, float]]:
    data = path if isinstance(path, dict) else json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Checkpoint must be a JSON object.")
    if data.get("format") != PROFILE:
        raise ValueError(f"Unsupported checkpoint format {data.get('format')!r}; expected {PROFILE!r}.")
    layers = data.get("layers")
    expected_shapes = ([49, 96], [97, 12])
    if not isinstance(layers, list) or len(layers) != 2:
        raise ValueError("Checkpoint must contain exactly 2 layers.")
    weights_out: List[np.ndarray] = []
    scales_out: List[float] = []
    for layer, expected_shape in zip(layers, expected_shapes):
        if not isinstance(layer, dict):
            raise ValueError("Checkpoint layers must be objects.")
        if layer.get("shape") != expected_shape:
            raise ValueError(f"Expected layer shape {expected_shape}, got {layer.get('shape')!r}.")
        try:
            scale = float(layer.get("scale", 0.0))
        except (TypeError, ValueError):
            raise ValueError("Checkpoint layer scale must be numeric.") from None
        if not math.isfinite(scale) or scale <= 0 or scale > 8:
            raise ValueError(f"Invalid layer scale {scale!r}.")
        raw = layer.get("weights", [])
        if not isinstance(raw, list) or len(raw) != expected_shape[0] * expected_shape[1]:
            raise ValueError("Invalid weight byte length in warm-start checkpoint.")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
            raise ValueError("Checkpoint weights must be numeric integer bytes.")
        raw_bytes = np.asarray(raw, dtype=np.float32)
        if not np.isfinite(raw_bytes).all() or np.any(raw_bytes < 0) or np.any(raw_bytes > 255) or np.any(raw_bytes != np.floor(raw_bytes)):
            raise ValueError("Checkpoint weights must be integer bytes in 0..255.")
        coeffs = ((raw_bytes - 127.0) * scale) / 255.0
        weights_out.append(coeffs.reshape(expected_shape))
        scales_out.append(scale)
    return weights_out, (scales_out[0], scales_out[1])


def build_perception_weights(device: torch.device) -> torch.Tensor:
    """Depthwise kernel [48, 1, 3, 3] for 12 channels x 4 perception filters (/8 scaled)."""
    kernel = torch.zeros((CHANNELS * 4, 1, 3, 3), dtype=torch.float32, device=device)
    for band_idx, flat in enumerate(PERCEPTION_FILTERS):
        mat = torch.tensor(flat, dtype=torch.float32, device=device).view(3, 3) / 8.0
        for ch in range(CHANNELS):
            kernel[ch * 4 + band_idx, 0] = mat
    return kernel


class TextureNcaModel(nn.Module):
    """Exact PyTorch counterpart to gl-bench's quantized 12-channel TextureNcaRuntime."""

    def __init__(
        self,
        weight_scales: Tuple[float, float] = DEFAULT_WEIGHT_SCALES,
        warm_weights: Optional[Sequence[np.ndarray]] = None,
        seed: int = 20261006,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.weight_scales = (float(weight_scales[0]), float(weight_scales[1]))
        self.register_buffer("perception_kernel", build_perception_weights(device or torch.device("cpu")))

        gen = torch.Generator(device="cpu").manual_seed(seed)
        if warm_weights is not None:
            w1_init = torch.from_numpy(warm_weights[0].astype(np.float32))
            w2_init = torch.from_numpy(warm_weights[1].astype(np.float32))
        else:
            w1_init = torch.empty((49, 96), dtype=torch.float32).normal_(0.0, 0.22, generator=gen)
            # Small nonzero output weights give the first layer gradients on step 1.
            # Their byte range is intentionally narrow: these are per-step deltas.
            w2_body = torch.empty((96, 12), dtype=torch.float32).normal_(0.0, 0.02, generator=gen)
            w2_bias = torch.empty((1, 12), dtype=torch.float32).normal_(0.0, 0.025, generator=gen)
            w2_init = torch.cat([w2_body, w2_bias], dim=0)

        self.w1 = nn.Parameter(w1_init)
        self.w2 = nn.Parameter(w2_init)

    def prepare_weights(
        self, weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        quantization: float = 1.0,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, float], Tuple[torch.Tensor, torch.Tensor, float]]:
        w1, w2 = weights if weights is not None else (self.w1, self.w2)
        s1, s2 = self.weight_scales
        u1 = quantize_ste(w1, s1, 127.0, quantization) / s1
        u2 = quantize_ste(w2, s2, 127.0, quantization) / s2
        return (u1[:-1], u1[-1:], s1), (u2[:-1], u2[-1:], s2)

    def perceive(self, state: torch.Tensor, quantization: float = 1.0) -> torch.Tensor:
        b, _, h, w = state.shape
        padded = periodic_pad2d(state, 1)
        conv = F.conv2d(padded, self.perception_kernel, groups=CHANNELS)
        # Reorder from channel-major (c * 4 + band) to filter-major (band * 12 + c).
        filter_major = conv.view(b, CHANNELS, 4, h, w).transpose(1, 2).reshape(b, 48, h, w)
        return quantize_ste(filter_major, 4.0, 127.0, quantization)

    def dense(
        self,
        x: torch.Tensor,
        kernel: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        hidden: bool,
        quantization: float = 1.0,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(-1, c)
        out = (flat @ kernel + bias) * scale
        q = quantize_ste(out, 2.0 if hidden else 4.0, 0.0 if hidden else 127.0, quantization)
        return q.view(b, h, w, kernel.shape[1]).permute(0, 3, 1, 2)

    def forward_step(
        self,
        state: torch.Tensor,
        mask: torch.Tensor,
        prepared: Optional[
            Tuple[Tuple[torch.Tensor, torch.Tensor, float], Tuple[torch.Tensor, torch.Tensor, float]]
        ] = None,
        clip_grad_norm: Optional[float] = None,
        quantization: float = 1.0,
    ) -> torch.Tensor:
        p1, p2 = prepared if prepared is not None else self.prepare_weights(quantization=quantization)
        hidden = self.dense(self.perceive(state, quantization), p1[0], p1[1], p1[2], hidden=True, quantization=quantization)
        delta = self.dense(hidden, p2[0], p2[1], p2[2], hidden=False, quantization=quantization)
        next_state = quantize_ste(state + delta * mask, 4.0, 127.0, quantization)
        if clip_grad_norm is not None and clip_grad_norm > 0 and next_state.requires_grad:
            next_state = BoundPerSampleGrad.apply(next_state, clip_grad_norm)
        return next_state

    @torch.no_grad()
    def clamp_weights_(self) -> None:
        for param, scale in zip((self.w1, self.w2), self.weight_scales):
            param.clamp_((-127.0 * scale) / 255.0, (128.0 * scale) / 255.0)

    def build_checkpoint_dict(
        self,
        checkpoint_id: str,
        name: str,
        weights_np: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        *,
        seed: int = 1,
        steps_trained: int = 0,
        target_size: Tuple[int, int] = (128, 128),
        backbone: str = "vgg16",
        validation_loss: Optional[float] = None,
        base_checkpoint_id: Optional[str] = None,
        loss_mode: str = "swl",
    ) -> Dict[str, object]:
        if weights_np is None:
            w1_arr = self.w1.detach().cpu().numpy()
            w2_arr = self.w2.detach().cpu().numpy()
        else:
            w1_arr, w2_arr = weights_np
        layers = [
            {
                "shape": [49, 96],
                "scale": float(self.weight_scales[0]),
                "weights": quantize_weights_to_bytes(w1_arr, self.weight_scales[0]),
            },
            {
                "shape": [97, 12],
                "scale": float(self.weight_scales[1]),
                "weights": quantize_weights_to_bytes(w2_arr, self.weight_scales[1]),
            },
        ]
        source_meta: Dict[str, object] = {
            "objective": f"offline-pytorch-{backbone}-{loss_mode}",
            "backbone": backbone,
            "initialization": "pretrained-NCA" if base_checkpoint_id else "random-first-layer-small-output-layer",
            "initial_checkpoint_id": base_checkpoint_id,
            "trained_steps": int(steps_trained),
            "target_size": [int(target_size[0]), int(target_size[1])],
            "quantization": "RGBA8-STE",
        }
        if validation_loss is not None and math.isfinite(validation_loss):
            source_meta["validation_loss"] = round(float(validation_loss), 6)

        return {
            "format": PROFILE,
            "id": sanitize_id(checkpoint_id),
            "name": sanitize_name(name),
            "source": source_meta,
            "startup": {
                "seedState": "zeros",
                "noiseStd": 0,
                "seed": int(seed) & 0xFFFFFFFF,
                "gridSize": STARTUP_GRID_SIZE,
                "previewSteps": 96,
            },
            "layers": layers,
        }


def compute_gram(features: torch.Tensor) -> torch.Tensor:
    flat = features.flatten(2)
    return torch.bmm(flat, flat.transpose(1, 2)) / float(max(1, flat.shape[-1]))


def sliced_optimal_transport_loss(
    pred_feat: torch.Tensor,
    target_feat: torch.Tensor,
    n_projections: int = 128,
    projections: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sliced Wasserstein distance between spatial feature distributions."""
    b, c, _, _ = pred_feat.shape
    pred_flat = pred_feat.flatten(2)
    target_flat = target_feat.flatten(2).expand(b, -1, -1)
    if projections is None:
        projections = F.normalize(torch.randn((c, n_projections), device=pred_feat.device), dim=0)
    pred_sorted = torch.einsum("bcn,ck->bkn", pred_flat, projections).sort(dim=-1).values
    target_sorted = torch.einsum("bcn,ck->bkn", target_flat, projections).sort(dim=-1).values
    if pred_sorted.shape[-1] != target_sorted.shape[-1]:
        target_sorted = F.interpolate(target_sorted, size=pred_sorted.shape[-1], mode="linear", align_corners=True)
    return F.mse_loss(pred_sorted, target_sorted)


VGG_LAYER_NAMES = ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
DEFAULT_VGG_LAYER_WEIGHTS = (0.5, 1.0, 1.5, 1.5, 1.5)


def parse_vgg_layer_weights(value) -> Tuple[float, ...]:
    """Read five finite, nonnegative layer weights with a positive value."""
    parts = value.split(",") if isinstance(value, str) else value
    try:
        if not isinstance(parts, (list, tuple)) or len(parts) != 5:
            raise ValueError
        if any(isinstance(part, bool) for part in parts):
            raise ValueError
        weights = tuple(float(part) for part in parts)
        if (not all(math.isfinite(weight) and weight >= 0 for weight in weights)
                or not any(weight > 0 for weight in weights)):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("VGG layer weights require five finite, nonnegative values and one positive value.") from None
    return weights


def pad_vgg_input(x: torch.Tensor, pad: int, mode: str) -> torch.Tensor:
    """Pad VGG inputs while preserving gradients at repeated boundary pixels."""
    if mode not in ("circular", "reflect"):
        raise ValueError("VGG padding must be circular or reflect.")
    if pad <= 0:
        return x
    if mode == "circular":
        return periodic_pad2d(x, pad)
    height, width = x.shape[-2:]
    if min(height, width) < 2:
        raise ValueError("Reflect padding requires at least two pixels per axis.")
    indices = []
    for length in (height, width):
        period = 2 * (length - 1)
        position = torch.arange(-pad, length + pad, device=x.device).remainder(period)
        indices.append(torch.minimum(position, period - position))
    return x.index_select(-2, indices[0]).index_select(-1, indices[1])


class VggStyleLoss(nn.Module):
    """Post-ReLU VGG distributions, balanced by target RMS and structural depth."""

    def __init__(self, target_rgb_m11: torch.Tensor, *, backbone: str = "vgg16",
                 vgg_weights: str = "default", device: torch.device, toroidal_pad: int = 16,
                 loss_mode: str = "swl", avg_pool: bool = True, projections: int = 128,
                 layer_weights: Sequence[float] = DEFAULT_VGG_LAYER_WEIGHTS,
                 padding_mode: str = "circular") -> None:
        super().__init__()
        self.backbone, self.pad = backbone, int(toroidal_pad)
        self.layer_weights = parse_vgg_layer_weights(layer_weights)
        self.layer_indices = tuple(idx for idx, weight in enumerate(self.layer_weights) if weight > 0)
        self.taps = tuple(VGG_TAP_INDICES[backbone][idx] for idx in self.layer_indices)
        if padding_mode not in ("circular", "reflect") or self.pad < 0:
            raise ValueError("VGG padding must be circular or reflect, with nonnegative padding.")
        self.padding_mode = padding_mode
        self.loss_mode, self.projections = loss_mode, projections
        loader = tv_models.vgg16 if backbone == "vgg16" else tv_models.vgg19
        self.vgg = loader(weights="DEFAULT" if vgg_weights == "default" else None).features[:max(self.taps) + 1]
        for idx, layer in enumerate(self.vgg):
            if isinstance(layer, nn.MaxPool2d) and avg_pool:
                self.vgg[idx] = nn.AvgPool2d(layer.kernel_size, layer.stride, layer.padding, ceil_mode=layer.ceil_mode)
            if isinstance(layer, nn.ReLU):
                layer.inplace = False
        self.vgg.to(device).eval().requires_grad_(False)
        self.register_buffer("imagenet_mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))
        self.register_buffer("target_rgb_m11", target_rgb_m11.to(device))
        self.target_feats, self.target_stds, self.target_grams = [], [], []
        self.target_gram_scales, self.validation_projections = [], []
        rng = torch.Generator(device="cpu").manual_seed(1729)
        with torch.no_grad():
            for blk in self._extract_blocks(self.target_rgb_m11, random_roll=False):
                scale = blk.square().mean().sqrt().clamp(min=0.1)
                norm = blk / scale
                gram = compute_gram(norm)
                self.target_stds.append(scale)
                self.target_feats.append(norm)
                self.target_grams.append(gram)
                self.target_gram_scales.append(gram.square().mean().clamp(min=1e-4))
                proj = F.normalize(torch.randn((blk.shape[1], projections), generator=rng), dim=0)
                self.validation_projections.append(proj.to(device))

    def _extract_blocks(self, rgb_m11: torch.Tensor, *, random_roll: bool) -> List[torch.Tensor]:
        _, _, h, w = rgb_m11.shape
        x = (rgb_m11 + 1.0) * 0.5
        if random_roll:
            x = torch.roll(x, shifts=(random.randrange(h), random.randrange(w)), dims=(-2, -1))
        if self.pad:
            x = pad_vgg_input(x, self.pad, self.padding_mode)
        cur = (x - self.imagenet_mean) / self.imagenet_std
        outputs, stride = [], 1
        for idx, layer in enumerate(self.vgg):
            cur = layer(cur)
            if isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d)):
                stride *= 2
            if idx in self.taps:
                crop = self.pad // stride
                outputs.append(cur[:, :, crop:-crop, crop:-crop] if crop and min(cur.shape[-2:]) > 2 * crop else cur)
        return outputs

    def style_loss(self, pred_rgb_m11: torch.Tensor, *, random_roll: bool = True,
                   return_layers: bool = False):
        terms = []
        largest = max(self.layer_weights)
        relative_weights = tuple(weight / largest for weight in self.layer_weights)
        layer_losses = {name: pred_rgb_m11.new_zeros(()) for name in VGG_LAYER_NAMES}
        for active_idx, blk in enumerate(self._extract_blocks(pred_rgb_m11, random_roll=random_roll)):
            idx = self.layer_indices[active_idx]
            norm = blk / self.target_stds[active_idx]
            term = norm.new_zeros(())
            if self.loss_mode != "gram":
                fixed = None if random_roll else self.validation_projections[active_idx]
                term = sliced_optimal_transport_loss(norm, self.target_feats[active_idx], self.projections, fixed)
            if self.loss_mode != "swl":
                gram = (compute_gram(norm) - self.target_grams[active_idx]).square().mean() / self.target_gram_scales[active_idx]
                term = term + gram * (0.5 if self.loss_mode == "hybrid" else 1.0)
            weighted = term * (relative_weights[idx] / sum(relative_weights))
            terms.append(weighted)
            layer_losses[VGG_LAYER_NAMES[idx]] = weighted.detach()
        total = torch.stack(terms).sum()
        return (total, layer_losses) if return_layers else total


def native_rgb(state: torch.Tensor) -> torch.Tensor:
    """runtime.js VISUALIZE native RGB, including its soft highlight compression.

    State is decoded already: (byte - 127) * 4 / 255. Palettes, bicubic display
    filtering, and other optional Lab effects are deliberately outside training.
    """
    raw = state[:, :3] * 0.5 + 0.5
    return (raw / (1.0 + F.relu(raw - 0.5) * 0.85)).clamp(0.0, 1.0)


def rgb_overflow_loss(raw_rgb: torch.Tensor) -> torch.Tensor:
    """Penalize raw RGB values outside zero and one."""
    return (F.relu(-raw_rgb).square() + F.relu(raw_rgb - 1.0).square()).mean()


def rgb_mean_loss(rgb: torch.Tensor, target_rgb: torch.Tensor) -> torch.Tensor:
    """Compare each sample's mean color with the target mean color."""
    return (rgb.mean(dim=(2, 3)) - target_rgb.mean(dim=(2, 3))).square().mean()


def rgb_contrast(rgb_m11: torch.Tensor) -> float:
    centered = rgb_m11 - rgb_m11.mean(dim=(2, 3), keepdim=True)
    return float(centered.square().mean().sqrt().item() * 0.5)


def spatially_collapsed(rgb_m11: torch.Tensor, target_rgb_m11: torch.Tensor) -> bool:
    """Reject missing fine/coarse structure relative to this target, not all stripes."""
    min_fine = min(0.02, rgb_contrast(target_rgb_m11) * 0.25)
    min_coarse = rgb_contrast(F.avg_pool2d(target_rgb_m11, 8)) * 0.5
    return (rgb_contrast(rgb_m11) < min_fine
            or rgb_contrast(F.avg_pool2d(rgb_m11, 8)) < min_coarse)


def parse_crop(value) -> Optional[Tuple[float, float, float]]:
    if value is None:
        return None
    try:
        parts = (value["x"], value["y"], value["size"]) if isinstance(value, dict) else (value.split(",") if isinstance(value, str) else value)
        x, y, side = [float(v) for v in parts]
    except (TypeError, ValueError, KeyError):
        raise ValueError("crop must be x,y,size (x/y relative to width/height; size relative to the shorter side).") from None
    if not all(math.isfinite(v) for v in (x, y, side)) or x < 0 or y < 0 or not 0 < side <= 1:
        raise ValueError("crop x/y must be >= 0 and size must be in (0, 1].")
    if x > 1 or y > 1:
        raise ValueError("crop x/y must be in 0..1.")
    return x, y, side


def prepare_target_image(image: Image.Image, size: int, aspect_mode: str = "crop", crop=None) -> torch.Tensor:
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    crop = parse_crop(crop)
    if crop is not None:
        # x/y are normalized image coordinates; size is relative to min(w,h).
        x, y, fraction = crop
        side = fraction * min(w, h)
        left, top = x * w, y * h
        if left + side > w + 1e-6 or top + side > h + 1e-6:
            raise ValueError("Square crop extends beyond the image; move it inside the image.")
        image = image.crop((left, top, left + side, top + side))
    elif aspect_mode == "crop":
        side = min(w, h)
        left, top = (w - side) / 2, (h - side) / 2
        image = image.crop((left, top, left + side, top + side))
    image = image.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.array(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def load_target_image(path: Path | str, size: int, aspect_mode: str = "crop", crop=None) -> torch.Tensor:
    with Image.open(path) as image:
        return prepare_target_image(image, size, aspect_mode, crop)


def rgb_grid_image(rgb_m11: torch.Tensor) -> Image.Image:
    batch = ((rgb_m11.detach().cpu() + 1.0) * 0.5).clamp(0, 1)
    b, _, h, w = batch.shape
    cols, rows = min(b, 2), math.ceil(b / min(b, 2))
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx in range(b):
        r, c = divmod(idx, cols)
        canvas[r*h:(r+1)*h, c*w:(c+1)*w] = (batch[idx].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(canvas)


def png_data_url(rgb_m11: torch.Tensor) -> str:
    stream = io.BytesIO()
    rgb_grid_image(rgb_m11).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def save_rgb_grid_png(rgb_m11: torch.Tensor, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb_grid_image(rgb_m11).save(path)


def make_sparse_mask(batch_size: int, size: int, device: torch.device) -> torch.Tensor:
    return (torch.rand((batch_size, 1, size, size), device=device) < 0.5).to(torch.float32)


def apply_toroidal_damage(state: torch.Tensor, size: int) -> torch.Tensor:
    cx = random.randrange(size)
    cy = random.randrange(size)
    radius = size * (0.08 + random.random() * 0.14)
    ys = torch.arange(size, device=state.device, dtype=torch.float32)
    xs = torch.arange(size, device=state.device, dtype=torch.float32)
    dy = torch.minimum((ys - cy).abs(), size - (ys - cy).abs())[:, None]
    dx = torch.minimum((xs - cx).abs(), size - (xs - cx).abs())[None, :]
    keep = ((dx * dx + dy * dy).sqrt() > radius).to(state.dtype).view(1, 1, size, size)
    return state * keep


@torch.no_grad()
def rollout_state(model: TextureNcaModel, weights_np, *, size: int, seed: int = 1,
                  steps: int = 96, quantization: float = 1.0) -> torch.Tensor:
    device = model.w1.device
    weights = tuple(torch.as_tensor(w, device=device) for w in weights_np)
    prepared = model.prepare_weights(weights, quantization=quantization)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    state = torch.zeros((1, CHANNELS, size, size), device=device)
    for _ in range(steps):
        mask = (torch.rand((1, 1, size, size), generator=rng) < 0.5).to(device=device, dtype=torch.float32)
        state = model.forward_step(state, mask, prepared=prepared, quantization=quantization)
    return state


@torch.no_grad()
def evaluate_quantized_candidate(model: TextureNcaModel, style_loss_fn: VggStyleLoss, weights_np,
                                 *, eval_size: int = 128, seed: int = 1,
                                 ages: Tuple[int, int] = (48, 96)) -> Tuple[float, bool, torch.Tensor]:
    """Fixed masks + fixed SWL projections; never reseeds the training RNG."""
    device = model.w1.device
    prepared = model.prepare_weights(tuple(torch.as_tensor(w, device=device) for w in weights_np))
    rng = torch.Generator(device="cpu").manual_seed(seed)
    state = torch.zeros((1, CHANNELS, eval_size, eval_size), device=device)
    target = style_loss_fn.target_rgb_m11
    losses, collapsed, prev_age = [], False, 0
    for age in ages:
        for _ in range(age - prev_age):
            mask = (torch.rand((1, 1, eval_size, eval_size), generator=rng) < 0.5).to(device=device, dtype=torch.float32)
            state = model.forward_step(state, mask, prepared=prepared)
        prev_age = age
        rgb = native_rgb(state) * 2.0 - 1.0
        losses.append(float(style_loss_fn.style_loss(rgb, random_roll=False).item()))
        if spatially_collapsed(rgb, target):
            collapsed = True
    return sum(losses) / len(losses), collapsed, rgb


def weight_statistics(weights_np, scales) -> dict:
    stats = {}
    for name, values, scale in zip(("layer1", "layer2"), weights_np, scales):
        data = np.asarray(quantize_weights_to_bytes(values, scale), dtype=np.uint8)
        lo, hi = int(data.min()), int(data.max())
        stats[name] = {"shape": [49, 96] if name == "layer1" else [97, 12],
                       "min": lo, "max": hi, "std": float(data.std()),
                       "range_percent": (hi - lo) / 255.0 * 100.0,
                       "histogram": np.histogram(data, bins=32, range=(0, 256))[0].tolist()}
    return stats


def qat_strength(step: int, steps: int, warmup: float) -> float:
    count = int(steps * warmup)
    if count <= 0 or step > count:
        return 1.0
    # First half learns continuous dynamics; second half ramps into exact RGBA8.
    return max(0.0, min(1.0, 2.0 * (step - 1) / count - 1.0))


def cosine_lr_with_hold(step: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    span = max(1, total_steps)
    progress = max(0.0, min(1.0, (2.0 * step) / span - 1.0))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline PyTorch + VGG Texture NCA trainer exporting latent-field-texture-nca-v1 JSON.",
        parents=[_amd_parser],
        allow_abbrev=False,
    )
    parser.add_argument("--target", type=Path, help="Path to target texture image (optional with --ui).")
    parser.add_argument("--out", type=Path, default=None, help="Output .json checkpoint path.")
    parser.add_argument("--name", type=str, default=None, help="Display name embedded in checkpoint.")
    parser.add_argument("--steps", type=int, default=2500, help="Optimizer training steps (default: 2500).")
    parser.add_argument("--size", type=int, default=128, help="Training grid size (default: 128).")
    parser.add_argument("--pool-size", type=int, default=256, help="Persistent state pool size (default: 256).")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size (default: 4).")
    parser.add_argument("--lr", type=float, default=2e-3, help="Initial Adam learning rate (default: 2e-3).")
    parser.add_argument("--warm-start", type=Path, default=None, help="Optional checkpoint JSON to fine-tune from.")
    parser.add_argument("--loss", choices=("swl", "hybrid", "gram"), default="hybrid", help="VGG distribution loss (default: hybrid SWL + Gram).")
    parser.add_argument("--training-mode", choices=("bounded-float", "qat"), default="bounded-float",
                        help="Training quantization mode (default: bounded-float; qat uses --qat-warmup).")
    parser.add_argument("--vgg-layer-weights", type=parse_vgg_layer_weights, default=DEFAULT_VGG_LAYER_WEIGHTS,
                        metavar="W1,W2,W3,W4,W5", help="Weights for conv1_1 through conv5_1 (default: 0.5,1,1.5,1.5,1.5).")
    parser.add_argument("--vgg-padding", choices=("circular", "reflect"), default="circular",
                        help="VGG input padding (default: circular).")
    parser.add_argument("--rgb-overflow-weight", type=float, default=0.0,
                        help="Penalty weight for raw RGB outside zero-to-one (default: 0).")
    parser.add_argument("--rgb-mean-weight", type=float, default=0.0,
                        help="Penalty weight for mean RGB differences (default: 0).")
    parser.add_argument("--avg-pool", action=argparse.BooleanOptionalAction, default=True, help="Use VGG AvgPool instead of MaxPool (default: enabled).")
    parser.add_argument("--projections", type=int, default=128, help="SWL random projections per layer (default: 128).")
    parser.add_argument("--qat-warmup", type=float, default=0.25, help="Fraction of training used for continuous-to-quantized warmup (default: 0.25).")
    parser.add_argument("--aspect-mode", choices=("crop", "stretch"), default="crop")
    parser.add_argument("--crop", type=parse_crop, default=None, metavar="X,Y,SIZE", help="Square crop: x/y relative to width/height, size relative to the shorter side.")
    parser.add_argument("--ui", action="store_true", help="Launch the local debug workbench.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860, help="Workbench port; 0 chooses an available port.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser for --ui.")
    parser.add_argument(
        "--backbone",
        choices=("vgg16", "vgg19"),
        default="vgg16",
        help="VGG backbone for perceptual Sliced OT + Gram loss (default: vgg16).",
    )
    parser.add_argument(
        "--vgg-weights",
        choices=("default", "none"),
        default="default",
        help="VGG pretrained weight mode ('default' downloads/uses ImageNet weights; 'none' for offline test).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "rocm", "mps", "cpu"),
        default="auto",
        help="Compute device (default: auto; rocm requires HIP-enabled PyTorch and uses its cuda API).",
    )
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory for PNG progress snapshots.")
    parser.add_argument("--seed", type=int, default=20261006, help="PRNG seed (default: 20261006).")
    parser.add_argument("--unroll-min", type=int, default=32, help="Minimum unroll steps per iteration (default: 32).")
    parser.add_argument("--unroll-max", type=int, default=96, help="Maximum unroll steps per iteration (default: 96).")
    parser.add_argument("--val-interval", type=int, default=100, help="Quantized fresh-start validation cadence.")
    parser.add_argument("--preview-interval", type=int, default=25, help="Debug rollout/PNG cadence (default: 25).")
    return parser.parse_args(argv)


# Shared CLI/API validation. The API never accepts arbitrary output paths.
TRAINING_PARAMS = ("backbone", "vgg_weights", "loss", "training_mode", "steps", "size", "batch_size", "pool_size",
                   "lr", "unroll_min", "unroll_max", "qat_warmup", "avg_pool", "name", "seed",
                   "projections", "val_interval", "preview_interval", "aspect_mode",
                   "vgg_layer_weights", "vgg_padding", "rgb_overflow_weight", "rgb_mean_weight")


def validate_training_args(args) -> None:
    limits = {"steps": (1, 100000), "size": (16, 512), "batch_size": (1, 32),
              "pool_size": (1, 2048), "unroll_min": (1, 512), "unroll_max": (1, 512),
              "projections": (1, 512), "val_interval": (1, 100000),
              "preview_interval": (1, 100000), "seed": (0, 0xFFFFFFFF)}
    for key, (lo, hi) in limits.items():
        value = getattr(args, key)
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"{key} must be an integer in {lo}..{hi}.")
    if args.size % 8:
        raise ValueError("size must be a multiple of 8.")
    if args.batch_size > args.pool_size:
        raise ValueError("pool_size must be at least batch_size.")
    if args.unroll_min > args.unroll_max:
        raise ValueError("unroll_min must not exceed unroll_max.")
    for key in ("lr", "qat_warmup"):
        value = getattr(args, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not (0 <= value < 1 if key == "qat_warmup" else 0 < value < 1):
            raise ValueError(f"{key} must be finite and {'in [0, 1)' if key == 'qat_warmup' else 'between 0 and 1'}.")
    for key, choices in (("backbone", VGG_TAP_INDICES), ("vgg_weights", ("default", "none")),
                         ("loss", ("swl", "hybrid", "gram")), ("training_mode", ("bounded-float", "qat")),
                         ("aspect_mode", ("crop", "stretch"))):
        if getattr(args, key) not in choices:
            raise ValueError(f"Invalid {key}; choose from {', '.join(choices)}.")
    if type(args.avg_pool) is not bool:
        raise ValueError("avg_pool must be true or false.")
    args.vgg_layer_weights = parse_vgg_layer_weights(args.vgg_layer_weights)
    if args.vgg_padding not in ("circular", "reflect"):
        raise ValueError("vgg_padding must be circular or reflect.")
    for key in ("rgb_overflow_weight", "rgb_mean_weight"):
        value = getattr(args, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
    if args.name is not None and not isinstance(args.name, str):
        raise ValueError("name must be text.")
    args.crop = parse_crop(args.crop)


def train(args, device: torch.device, *, target_rgb=None, warm_checkpoint=None,
          publish=None, stop_event=None, write_output=True) -> dict:
    """One training engine for CLI and UI; publishes JSON-safe CPU snapshots only."""
    validate_training_args(args)
    stop_event = stop_event or threading.Event()
    target_stem = Path(args.target).stem if args.target else "custom-texture"
    out_path = args.out or Path(f"{target_stem}.nca-checkpoint.json")
    display_name = sanitize_name(args.name or out_path.stem.replace(".nca-checkpoint", "").replace("-", " ").replace("_", " "))
    checkpoint_id = sanitize_id(display_name)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    warm_weights, weight_scales, base_checkpoint_id = None, DEFAULT_WEIGHT_SCALES, None
    if warm_checkpoint is None and args.warm_start is not None:
        warm_checkpoint = json.loads(args.warm_start.read_text(encoding="utf-8"))
    if warm_checkpoint is not None:
        warm_weights, weight_scales = load_warm_start_checkpoint(warm_checkpoint)
        base_checkpoint_id = warm_checkpoint.get("id")
    if target_rgb is None:
        target_rgb = load_target_image(args.target, args.size, args.aspect_mode, args.crop)
    if publish:
        publish({"previews": {"target": png_data_url(target_rgb)}})
    model = TextureNcaModel(weight_scales=weight_scales, warm_weights=warm_weights, seed=args.seed, device=device).to(device)
    style_loss = VggStyleLoss(target_rgb, backbone=args.backbone, vgg_weights=args.vgg_weights, device=device,
                             loss_mode=args.loss, avg_pool=args.avg_pool, projections=args.projections,
                             layer_weights=args.vgg_layer_weights, padding_mode=args.vgg_padding)
    target_rgb01 = (target_rgb.to(device) + 1.0) * 0.5
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    pool = torch.zeros((args.pool_size, CHANNELS, args.size, args.size), device=device)
    ema = [model.w1.detach().clone(), model.w2.detach().clone()]
    best_score, best_weights, best_kind, best_step, best_val, checkpoint = None, None, "live", 0, None, None
    history, previous_phase = [], None
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        step_started = time.perf_counter()
        strength = 0.0 if args.training_mode == "bounded-float" else qat_strength(step, args.steps, args.qat_warmup)
        phase = "float" if strength == 0 else ("quantized" if strength == 1 else "ramp")
        if previous_phase is not None and phase != previous_phase:
            pool.zero_()  # Pool states from a different quantization regime are stale.
        previous_phase = phase
        lr_now = cosine_lr_with_hold(step - 1, args.steps, args.lr, args.lr * 0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        indices = random.sample(range(args.pool_size), args.batch_size)
        state = pool[indices].clone()
        if args.batch_size > 1 or (step - 1) % 16 == 0:
            state[0] = 0.0  # Preserve pool history between single-sample seed resets.
        if args.batch_size > 1 and (step - 1) % 4 == 0:
            state[1] = apply_toroidal_damage(state[1:2], args.size)[0]
        optimizer.zero_grad(set_to_none=True)
        prepared = model.prepare_weights(quantization=strength)
        cur = state
        for _ in range(random.randint(args.unroll_min, args.unroll_max)):
            cur = model.forward_step(cur, make_sparse_mask(args.batch_size, args.size, device),
                                     prepared=prepared, clip_grad_norm=1.0, quantization=strength)
        overflow = rgb_overflow_loss(cur[:, :3] * 0.5 + 0.5)
        rgb01 = native_rgb(cur)
        mean_color = rgb_mean_loss(rgb01, target_rgb01) if args.rgb_mean_weight else rgb01.new_zeros(())
        rgb = rgb01 * 2 - 1
        s_loss, layer_terms = style_loss.style_loss(rgb, return_layers=True)
        total = (s_loss + F.relu(cur.abs() - 1.7).square().mean() * 0.01
                 + args.rgb_overflow_weight * overflow + args.rgb_mean_weight * mean_color)
        if not torch.isfinite(total):
            raise RuntimeError("Non-finite training loss. Reduce LR or unroll depth; the last validated checkpoint is retained.")
        total.backward()
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.grad is not None:
                    if not torch.isfinite(parameter.grad).all():
                        raise RuntimeError("Non-finite gradient. Reduce LR or unroll depth.")
                    parameter.grad.div_(parameter.grad.norm() + 1e-8)
        optimizer.step()
        model.clamp_weights_()
        with torch.no_grad():
            pool[indices] = cur.detach()
            decay = 0.98 if step >= 30 else 0.0
            for average, parameter in zip(ema, (model.w1, model.w2)):
                average.mul_(decay).add_(parameter.detach(), alpha=1 - decay)
        train_loss = float(total.item())
        preview_due = step == 1 or step % args.preview_interval == 0 or step == args.steps or stop_event.is_set()
        validate_due = step == 1 or step % args.val_interval == 0 or step == args.steps or stop_event.is_set()
        validate_due = validate_due or (preview_due and (publish is not None or args.preview_dir is not None))
        weights = tuple(p.detach().cpu().numpy().copy() for p in (model.w1, model.w2)) if preview_due or validate_due else None
        previews, val_now, live_quant_rgb = {}, None, None
        if validate_due:
            candidates = [("live", weights)]
            if step >= 30:
                candidates.append(("ema", tuple(p.detach().cpu().numpy().copy() for p in ema)))
            for kind, candidate in candidates:
                value, collapsed, quant_rgb = evaluate_quantized_candidate(
                    model, style_loss, candidate, eval_size=STARTUP_GRID_SIZE)
                if kind == "live":
                    val_now = value
                    live_quant_rgb = quant_rgb
                if not math.isfinite(value):
                    continue
                score = (collapsed, value)
                if best_score is None or score < best_score:
                    best_score, best_weights = score, tuple(w.copy() for w in candidate)
                    best_kind, best_step, best_val = kind, step, value
            if best_weights is not None:
                checkpoint = model.build_checkpoint_dict(checkpoint_id, display_name, best_weights, seed=1,
                    steps_trained=best_step, target_size=(args.size, args.size), backbone=args.backbone,
                    validation_loss=best_val, base_checkpoint_id=base_checkpoint_id, loss_mode=args.loss)
                checkpoint["source"].update({"avg_pool": args.avg_pool, "qat_warmup": args.qat_warmup,
                    "unroll": [args.unroll_min, args.unroll_max], "projections": args.projections,
                    "crop": list(args.crop) if args.crop else None, "aspect_mode": args.aspect_mode,
                    "rgb_decode": "runtime-native-with-highlight-compression", "best_source": best_kind,
                    "target_file": str(args.target) if args.target else None, "training_seed": args.seed,
                    "vgg_weights": args.vgg_weights,
                    "training_mode": args.training_mode,
                    "effective_qat_strength": 0.0 if args.training_mode == "bounded-float" else "scheduled",
                    "vgg_layer_weights": list(args.vgg_layer_weights), "vgg_padding": args.vgg_padding,
                    "rgb_overflow_weight": args.rgb_overflow_weight, "rgb_mean_weight": args.rgb_mean_weight,
                    "validation_size": STARTUP_GRID_SIZE,
                    "collapsed": best_score[0]})
            layers_text = " ".join(f"{name}={value.item():.4f}" for name, value in layer_terms.items())
            print(f"step {step:5d}/{args.steps} | train_loss={train_loss:.5f} | best={best_kind}@{best_step} "
                  f"val_loss={best_val} | collapsed={best_score[0] if best_score else True} | qat={strength:.2f} | {layers_text}", flush=True)
        if preview_due and (publish is not None or args.preview_dir is not None):
            with torch.no_grad():
                float_rgb = native_rgb(rollout_state(model, weights, size=STARTUP_GRID_SIZE, quantization=0)) * 2 - 1
                quant_rgb = live_quant_rgb
                samples = pool[indices[:4]]
                if samples.shape[0] < 4:
                    samples = torch.cat([samples, torch.zeros((4 - samples.shape[0], CHANNELS, args.size, args.size), device=device)])
                pool_rgb = native_rgb(samples) * 2 - 1
                previews = {"pool": png_data_url(pool_rgb), "rollout_float": png_data_url(float_rgb),
                            "rollout_quant": png_data_url(quant_rgb)}
                if args.preview_dir is not None:
                    for key, tensor in (("pool", pool_rgb), ("float", float_rgb), ("quant", quant_rgb)):
                        save_rgb_grid_png(tensor, args.preview_dir / f"step_{step:06d}_{key}.png")
        history.append({"step": step, "train_loss": train_loss, "val_loss": val_now})
        if len(history) > 2000:
            history = history[::2]
        elapsed = time.perf_counter() - started
        patch = {"step": step, "total_steps": args.steps, "ms_per_step": (time.perf_counter() - step_started) * 1000,
                 "eta_seconds": elapsed / step * (args.steps - step), "train_loss": train_loss,
                 "val_loss": best_val, "best_source": best_kind, "best_step": best_step,
                 "collapsed": best_score[0] if best_score else None, "lr": lr_now,
                 "qat_active": strength >= 1, "qat_strength": strength,
                 "training_mode": args.training_mode,
                 "layer_losses": {name: float(value.item()) for name, value in layer_terms.items()},
                 "history": history, "previews": previews}
        if weights is not None:
            patch["weight_stats"] = weight_statistics(weights, weight_scales)
        if publish:
            publish(patch, checkpoint=checkpoint if validate_due else None)
        if stop_event.is_set():
            break
    if checkpoint is None:
        raise RuntimeError("No finite quantized validation result; no checkpoint was exported.")
    if write_output:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(checkpoint, separators=(",", ":")), encoding="utf-8")
        print(f"[offline-nca] saved {best_kind} checkpoint (step {best_step}) -> {out_path}", flush=True)
    return checkpoint


SERVER_VERSION = "texture-nca-workbench-v1"
MAX_IMAGE_BYTES = 16 * 1024 * 1024


def read_target(source) -> Image.Image:
    if not isinstance(source, str) or not source:
        raise ValueError("Choose a target image or provide its server file path.")
    if source.startswith("data:"):
        header, separator, encoded = source.partition(",")
        if not separator or not header.startswith("data:image/") or not header.endswith(";base64"):
            raise ValueError("Target must be a base64 image data URL.")
        if len(encoded) > MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise ValueError("Target image must be at most 16 MiB.")
        raw = base64.b64decode(encoded, validate=True)
        stream = io.BytesIO(raw)
    else:
        path = Path(source).expanduser()
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("Target image must be at most 16 MiB.")
        stream = path
    with Image.open(stream) as image:
        if image.width * image.height > 32_000_000:
            raise ValueError("Target image must be at most 32 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")


class RunConflict(ValueError):
    pass


class Workbench:
    def __init__(self, args, device):
        self.args, self.device = args, device
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.checkpoint = None
        self.status = self.idle_status()

    @staticmethod
    def idle_status():
        return {"state": "idle", "error": None, "step": 0, "total_steps": 0, "ms_per_step": None,
                "eta_seconds": None, "train_loss": None, "val_loss": None, "best_source": None,
                "best_step": 0, "collapsed": None, "lr": None, "qat_active": False, "qat_strength": 0,
                "training_mode": "bounded-float",
                "layer_losses": {}, "weight_stats": {}, "history": [], "previews": {}}

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.status)

    def publish(self, patch, checkpoint=None):
        with self.lock:
            images = {**self.status["previews"], **patch.get("previews", {})}
            self.status.update(copy.deepcopy(patch))
            self.status["previews"] = images
            if checkpoint is not None:
                self.checkpoint = copy.deepcopy(checkpoint)

    def info(self):
        available = torch.cuda.is_available()
        mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        gpu = torch.cuda.get_device_name(0) if available else None
        backend = "ROCm/HIP" if torch.version.hip is not None else "NVIDIA CUDA"
        label = f"{backend} · {gpu}" if self.device.type == "cuda" else ("Apple MPS" if self.device.type == "mps" else "CPU")
        defaults = {key: getattr(self.args, key) for key in TRAINING_PARAMS}
        defaults.update({"crop": self.args.crop, "target": str(self.args.target) if self.args.target else None})
        return {"server_version": SERVER_VERSION, "torch_version": torch.__version__, "hip": torch.version.hip,
                "cuda": torch.version.cuda, "cuda_available": available, "mps_available": bool(mps),
                "cpu_available": True, "device": str(self.device), "device_name": gpu,
                "accelerator": label, "hsa_override": os.environ.get("HSA_OVERRIDE_GFX_VERSION"), "defaults": defaults}

    def parse_payload(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        allowed = set(TRAINING_PARAMS) | {"target", "crop", "warm_start", "params"}
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown parameter: {sorted(unknown)[0]}")
        params = payload.get("params", {})
        if not isinstance(params, dict) or set(params) - set(TRAINING_PARAMS):
            raise ValueError("params must contain supported training parameters only.")
        args = copy.copy(self.args)
        for key, value in {**params, **{k: v for k, v in payload.items() if k in TRAINING_PARAMS}}.items():
            setattr(args, key, value)
        args.crop = payload.get("crop", args.crop)
        validate_training_args(args)
        source = payload.get("target") or (str(args.target) if args.target else None)
        image = read_target(source)
        args.target = None if source.startswith("data:") else Path(source).expanduser()
        target = prepare_target_image(image, args.size, args.aspect_mode, args.crop)
        warm = payload.get("warm_start")
        if warm is not None:
            if not isinstance(warm, dict):
                raise ValueError("warm_start must be a checkpoint JSON object.")
            load_warm_start_checkpoint(warm)
        return args, target, warm

    def start(self, payload):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RunConflict("A training run is already active. Stop it before starting another.")
            args, target, warm = self.parse_payload(payload)
            self.status = self.idle_status()
            self.status.update({"state": "running", "total_steps": args.steps,
                                "previews": {"target": png_data_url(target)}})
            self.checkpoint = None
            self.stop_event = threading.Event()
            self.thread = threading.Thread(target=self.worker, args=(args, target, warm), daemon=True)
            self.thread.start()
        return {"state": "running"}

    def worker(self, args, target, warm):
        error = None
        try:
            train(args, self.device, target_rgb=target, warm_checkpoint=warm, publish=self.publish,
                  stop_event=self.stop_event, write_output=self.args.out is not None)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"[offline-nca] {error}", file=sys.stderr, flush=True)
        finally:
            import gc
            gc.collect()
            if self.device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except RuntimeError as exc:
                    error = error or f"GPU cleanup failed: {exc}"
            with self.lock:
                self.status.update({"state": "error" if error else "done", "error": error, "eta_seconds": 0})

    def stop(self):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                self.stop_event.set()
                self.status["state"] = "stopping"
            return {"state": self.status["state"]}

    def close(self):
        self.stop()
        if self.thread is not None:
            self.thread.join()


def create_workbench_server(args, device):
    app = Workbench(args, device)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, body, content_type="application/json", filename=None):
            if not isinstance(body, bytes):
                body = json.dumps(body, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def valid_origin(self):
            host_header = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            try:
                host = urlsplit("//" + host_header)
                host.port  # Validate port syntax and range.
                if (not host.hostname or host.username is not None or host.password is not None
                        or host.path or host.query or host.fragment
                        or any(char.isspace() for char in host_header)):
                    raise ValueError("Invalid Host header.")
                parsed_origin = urlsplit(origin) if origin else None
                if parsed_origin:
                    parsed_origin.port
            except ValueError:
                self.send(400, {"error": "Malformed Host or Origin header."})
                return False
            if args.host in ("localhost", "127.0.0.1") and host.hostname not in ("localhost", "127.0.0.1"):
                self.send(403, {"error": "Use the local workbench address."})
                return False
            if parsed_origin and (parsed_origin.scheme != "http" or parsed_origin.netloc != host_header
                                  or parsed_origin.path or parsed_origin.query or parsed_origin.fragment):
                self.send(403, {"error": "Cross-origin requests are not allowed."})
                return False
            return True

        def do_GET(self):
            if not self.valid_origin():
                return
            route = urlsplit(self.path).path
            if route == "/":
                self.send(200, WORKBENCH_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif route == "/api/info":
                self.send(200, app.info())
            elif route == "/api/status":
                self.send(200, app.snapshot())
            elif route == "/api/target":
                if args.target is None:
                    self.send(404, {"error": "No CLI target selected."})
                else:
                    try:
                        image = read_target(str(args.target))
                        stream = io.BytesIO()
                        image.save(stream, format="PNG")
                        self.send(200, stream.getvalue(), "image/png")
                    except (OSError, ValueError) as exc:
                        self.send(400, {"error": str(exc)})
            elif route == "/api/checkpoint":
                with app.lock:
                    checkpoint = copy.deepcopy(app.checkpoint)
                if checkpoint is None:
                    self.send(404, {"error": "No validated checkpoint yet."})
                else:
                    self.send(200, checkpoint, filename=sanitize_id(checkpoint["name"]) + ".json")
            else:
                self.send(404, {"error": "Route not found."})

        def do_POST(self):
            if not self.valid_origin():
                return
            if self.headers.get_content_type() != "application/json":
                self.send(415, {"error": "Use Content-Type: application/json."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 24 * 1024 * 1024:
                    raise ValueError("JSON body must be between 1 byte and 24 MiB.")
                payload = json.loads(self.rfile.read(length))
                route = urlsplit(self.path).path
                if route == "/api/start":
                    self.send(202, app.start(payload))
                elif route == "/api/stop":
                    self.send(200, app.stop())
                elif route == "/api/preview-target":
                    _, target, _ = app.parse_payload(payload)
                    self.send(200, {"target": png_data_url(target)})
                else:
                    self.send(404, {"error": "Route not found."})
            except RunConflict as exc:
                self.send(409, {"error": str(exc)})
            except (ValueError, TypeError, OSError, KeyError, OverflowError) as exc:
                self.send(400, {"error": str(exc)})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    return server, app


def serve_workbench(args, device) -> int:
    server, app = create_workbench_server(args, device)
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"[offline-nca] workbench={url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()
    return 0


WORKBENCH_HTML = r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>Texture NCA · Local Workbench</title>
    <style>
      :root {
        color-scheme: dark;
        --bg: #0e1118;
        --panel: #171c27;
        --line: #2a3243;
        --text: #e9edf6;
        --muted: #9daac0;
        --accent: #85e3cf;
        --purple: #b2a4ff;
        --red: #ffa6ad;
      }
      * {
        box-sizing: border-box;
      }
      body {
        margin: 0;
        background: var(--bg);
        color: var(--text);
        font:
          14px/1.5 system-ui,
          sans-serif;
      }
      header {
        padding: 24px 32px;
        border-bottom: 1px solid var(--line);
        display: flex;
        gap: 24px;
        align-items: center;
        flex-wrap: wrap;
      }
      h1 {
        font-size: 22px;
        letter-spacing: -0.5px;
        margin: 0;
      }
      h2 {
        font-size: 14px;
        letter-spacing: 0.03em;
        margin: 0 0 12px;
      }
      p {
        margin: 6px 0;
      }
      .sub,
      small {
        color: var(--muted);
      }
      .eyebrow {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.16em;
        color: var(--accent);
      }
      .badge {
        display: inline-block;
        padding: 5px 11px;
        background: #21352f;
        border: 1px solid #36584c;
        border-radius: 20px;
        color: var(--accent);
        font-size: 12px;
      }
      .metrics {
        margin-left: auto;
        display: flex;
        gap: 24px;
      }
      .metric b {
        font-size: 17px;
        display: block;
        font-variant-numeric: tabular-nums;
      }
      .metric span {
        font-size: 11px;
        text-transform: uppercase;
        color: var(--muted);
      }
      main {
        max-width: 1800px;
        margin: auto;
        padding: 24px 32px;
        display: grid;
        grid-template-columns: 320px minmax(0, 1fr);
        gap: 24px;
      }
      .panel {
        padding: 18px;
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 12px;
      }
      .sidebar {
        display: flex;
        flex-direction: column;
        gap: 16px;
      }
      .content {
        min-width: 0;
        display: flex;
        flex-direction: column;
        gap: 18px;
      }
      label {
        display: block;
        color: var(--muted);
        font-size: 12px;
      }
      input,
      select,
      button,
      .button {
        font: inherit;
      }
      input:not([type="checkbox"]):not([type="file"]):not([type="range"]),
      select {
        width: 100%;
        background: #10151e;
        color: var(--text);
        border: 1px solid #394258;
        border-radius: 6px;
        padding: 8px;
        margin-top: 4px;
      }
      input[type="file"] {
        width: 100%;
        font-size: 12px;
        margin: 8px 0;
      }
      input[type="range"] {
        width: 100%;
        accent-color: var(--accent);
      }
      input[type="checkbox"] {
        accent-color: var(--accent);
      }
      .fields {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
      }
      .wide {
        grid-column: 1/-1;
      }
      fieldset {
        border: 0;
        padding: 0;
        margin: 0;
        min-width: 0;
      }
      button,
      .button {
        padding: 9px 14px;
        border-radius: 7px;
        border: 1px solid #485268;
        background: #273044;
        color: var(--text);
        cursor: pointer;
        text-decoration: none;
        text-align: center;
        display: inline-block;
      }
      button.primary {
        background: var(--accent);
        border-color: var(--accent);
        color: #0d2922;
        font-weight: 700;
      }
      button:disabled,
      .button[aria-disabled="true"] {
        opacity: 0.4;
        pointer-events: none;
      }
      .actions {
        display: flex;
        gap: 8px;
        margin: 14px 0 10px;
      }
      .actions > * {
        flex: 1;
      }
      .download {
        display: block;
        width: 100%;
      }
      .notice {
        white-space: pre-wrap;
        color: var(--red);
        font-size: 12px;
        min-height: 18px;
        overflow-wrap: anywhere;
      }
      details {
        margin-top: 14px;
      }
      summary {
        cursor: pointer;
        color: var(--muted);
        font-size: 12px;
        margin-bottom: 12px;
      }
      .drop {
        border: 1px dashed #46516a;
        border-radius: 8px;
        padding: 10px;
      }
      .drop.over {
        border-color: var(--accent);
        background: #21352f;
      }
      .cropper {
        display: block;
        width: 100%;
        height: auto;
        background: #0b0e14;
        touch-action: none;
        border-radius: 6px;
        cursor: move;
      }
      .crop-meta {
        font-size: 11px;
        color: var(--muted);
        font-variant-numeric: tabular-nums;
      }
      .visuals {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
      }
      .visual {
        padding: 12px;
        min-width: 0;
      }
      .visual h2 {
        font-size: 12px;
        margin-bottom: 4px;
      }
      .visual .sub {
        font-size: 11px;
        min-height: 32px;
      }
      .image-slot {
        aspect-ratio: 1;
        background: repeating-conic-gradient(#10151e 0% 25%, #141b25 0% 50%)
          50%/18px 18px;
        border: 1px solid var(--line);
        margin-top: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
        border-radius: 6px;
      }
      .image-slot img {
        width: 100%;
        height: 100%;
        object-fit: contain;
        image-rendering: pixelated;
      }
      .image-slot img:not([src]) {
        display: none;
      }
      .charts {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 16px;
      }
      .charts .loss {
        grid-column: 1/-1;
      }
      .chart {
        display: block;
        width: 100%;
        height: 170px;
      }
      .chart.layer {
        height: 200px;
      }
      .legend {
        display: flex;
        gap: 18px;
        color: var(--muted);
        font-size: 11px;
      }
      .legend .train {
        color: var(--accent);
      }
      .legend .validation {
        color: var(--purple);
      }
      .run-note {
        color: var(--muted);
        font-size: 12px;
        display: flex;
        gap: 16px;
        flex-wrap: wrap;
      }
      .dot {
        color: var(--accent);
      }
      :focus-visible {
        outline: 2px solid var(--accent);
        outline-offset: 3px;
      }
      @media (max-width: 1100px) {
        .visuals {
          grid-template-columns: 1fr 1fr;
        }
        main {
          padding: 18px;
          gap: 16px;
          grid-template-columns: 290px minmax(0, 1fr);
        }
      }
      @media (max-width: 760px) {
        header {
          padding: 20px;
        }
        .metrics {
          margin-left: 0;
          gap: 20px;
        }
        main {
          grid-template-columns: 1fr;
        }
        .charts {
          grid-template-columns: 1fr;
        }
        .charts .loss {
          grid-column: auto;
        }
        .visual .sub {
          min-height: 0;
        }
      }
    </style>
  </head>
  <body>
    <header>
      <div>
        <div class="eyebrow">Local GPU training</div>
        <h1>Texture NCA Workbench</h1>
        <p class="sub">
          Crop a texture. Follow its structure. Compare the exported result.
        </p>
      </div>
      <div>
        <span id="accelerator" class="badge">Connecting…</span>
        <div
          id="override"
          class="sub"
          style="font-size: 11px; margin: 6px 0"
        ></div>
      </div>
      <div class="metrics">
        <div class="metric">
          <b id="runState">Idle</b><span>Run state</span>
        </div>
        <div class="metric"><b id="stepMetric">0 / 0</b><span>Step</span></div>
        <div class="metric"><b id="speed">—</b><span>ms / step</span></div>
        <div class="metric"><b id="eta">—</b><span>Remaining</span></div>
      </div>
    </header>
    <main>
      <aside class="sidebar">
        <section class="panel">
          <h2>01 · Target patch</h2>
          <fieldset id="targetFields" disabled>
            <div class="drop" id="dropZone">
              <label for="targetFile">Choose an image or drop it here</label
              ><input id="targetFile" type="file" accept="image/*" /><canvas
                id="cropCanvas"
                class="cropper"
                width="640"
                height="440"
                aria-label="Target image square cropper"
              ></canvas>
            </div>
            <label for="cropSize" style="margin-top: 10px"
              >Crop size · drag the box to move, corner to resize</label
            ><input
              id="cropSize"
              type="range"
              min="0.05"
              max="1"
              step="0.01"
              value="1"
            />
            <div id="cropMeta" class="crop-meta">No image selected</div>
          </fieldset>
        </section>
        <section class="panel">
          <h2>02 · Training settings</h2>
          <fieldset id="paramFields" disabled>
            <div class="fields">
              <label
                >Loss<select id="loss">
                  <option value="swl">SWL</option>
                  <option value="hybrid" selected>SWL + Gram</option>
                  <option value="gram">Gram</option>
                </select></label
              ><label
                >Backbone<select id="backbone">
                  <option>vgg16</option>
                  <option>vgg19</option>
                </select></label
              ><label class="wide"
                >Training mode<select id="training_mode">
                  <option value="bounded-float" selected>Bounded float (quantized export)</option>
                  <option value="qat">QAT ramp</option>
                </select></label
              >
              <label
                >Steps<input
                  id="steps"
                  type="number"
                  min="1"
                  max="100000"
                  value="2500" /></label
              ><label
                >Grid size<input
                  id="size"
                  type="number"
                  min="16"
                  max="512"
                  step="8"
                  value="128" /></label
              ><label
                >Learning rate<input
                  id="lr"
                  type="number"
                  min="0.000001"
                  step="0.0001"
                  value="0.002" /></label
              ><label
                >QAT warmup fraction<input
                  id="qat_warmup"
                  type="number"
                  min="0"
                  max="0.99"
                  step="0.05"
                  value="0.25" /></label
              ><label
                >Unroll min<input
                  id="unroll_min"
                  type="number"
                  min="1"
                  max="512"
                  value="32" /></label
              ><label
                >Unroll max<input
                  id="unroll_max"
                  type="number"
                  min="1"
                  max="512"
                  value="96" /></label
              ><label class="wide"
                ><input id="avg_pool" type="checkbox" checked /> Use VGG average
                pooling</label
              >
            </div>
            <details>
              <summary>Pool, diagnostics &amp; initialization</summary>
              <div class="fields">
                <label
                  >Batch size<input
                    id="batch_size"
                    type="number"
                    min="1"
                    max="32"
                    value="4" /></label
                ><label
                  >Pool size<input
                    id="pool_size"
                    type="number"
                    min="1"
                    max="2048"
                    value="256" /></label
                ><label
                  >SWL projections<input
                    id="projections"
                    type="number"
                    min="1"
                    max="512"
                    value="128" /></label
                ><label
                  >Validation cadence<input
                    id="val_interval"
                    type="number"
                    min="1"
                    value="100" /></label
                ><label
                  >Preview cadence<input
                    id="preview_interval"
                    type="number"
                    min="1"
                    value="25" /></label
                ><label
                  >Seed<input
                    id="seed"
                    type="number"
                    min="0"
                    value="20261006" /></label
                ><label
                  >Aspect mode<select id="aspect_mode">
                    <option value="crop">Square crop</option>
                    <option value="stretch">Stretch full image</option>
                  </select></label
                ><label
                  >VGG weights<select id="vgg_weights">
                    <option value="default">ImageNet</option>
                    <option value="none">Random (test)</option>
                  </select></label
                ><label
                  >VGG padding<select id="vgg_padding">
                    <option value="circular">Circular</option>
                    <option value="reflect">Reflect</option>
                  </select></label
                ><label class="wide"
                  >Layer weights (conv1_1 to conv5_1)<input
                    id="vgg_layer_weights"
                    type="text"
                    value="0.5,1,1.5,1.5,1.5" /></label
                ><label
                  >RGB overflow weight<input
                    id="rgb_overflow_weight"
                    type="number"
                    min="0"
                    step="0.01"
                    value="0" /></label
                ><label
                  >RGB mean weight<input
                    id="rgb_mean_weight"
                    type="number"
                    min="0"
                    step="0.01"
                    value="0" /></label
                ><label class="wide"
                  >Checkpoint name<input
                    id="name"
                    type="text"
                    placeholder="Custom texture" /></label
                ><label class="wide"
                  >Warm-start checkpoint (optional)<input
                    id="warmFile"
                    type="file"
                    accept=".json,application/json"
                /></label>
              </div>
            </details>
          </fieldset>
          <div class="actions">
            <button id="start" class="primary" disabled>Start training</button
            ><button id="stop" disabled>Stop</button>
          </div>
          <a
            href="/api/checkpoint"
            id="download"
            class="button download"
            aria-disabled="true"
            >Download best JSON</a
          >
          <p class="sub" style="font-size: 11px">
            Settings apply to the next run. Stop finishes the current update and
            keeps the best validated export.
          </p>
          <p id="notice" class="notice" role="alert"></p>
        </section>
      </aside>
      <section class="content">
        <div class="visuals">
          <section class="panel visual">
            <h2>Target</h2>
            <p class="sub">Exact crop fed to VGG</p>
            <div class="image-slot">
              <img id="preview_target" alt="Exact training target crop" />
            </div>
          </section>
          <section class="panel visual">
            <h2>Sample pool</h2>
            <p class="sub">Four recent training states</p>
            <div class="image-slot">
              <img id="preview_pool" alt="Two by two live sample pool" />
            </div>
          </section>
          <section class="panel visual">
            <h2>Float rollout</h2>
            <p class="sub">Current weights · 96 fresh steps</p>
            <div class="image-slot">
              <img
                id="preview_rollout_float"
                alt="96-step float weight rollout"
              />
            </div>
          </section>
          <section class="panel visual">
            <h2>Quantized rollout</h2>
            <p class="sub">Current uint8 · same 96-step masks</p>
            <div class="image-slot">
              <img
                id="preview_rollout_quant"
                alt="96-step uint8 quantized rollout"
              />
            </div>
          </section>
        </div>
        <div class="run-note">
          <span id="best">Best validation: —</span
          ><span id="qat">Quantization: —</span><span id="structure"></span>
        </div>
        <div class="charts">
          <section class="panel loss">
            <h2>Loss over time <small>· logarithmic scale</small></h2>
            <div class="legend">
              <span class="train">● Training</span
              ><span class="validation">● Quantized validation</span>
            </div>
            <canvas
              id="lossChart"
              class="chart"
              aria-label="Training and validation loss curve"
            ></canvas>
          </section>
          <section class="panel">
            <h2>VGG contribution by layer</h2>
            <canvas
              id="layerChart"
              class="chart layer"
              aria-label="Per-layer VGG loss chart"
            ></canvas>
          </section>
          <section class="panel">
            <h2>Export diagnostics</h2>
            <p class="sub">
              Float and quantized previews use identical masks. A gap reveals
              sensitivity to quantization.
            </p>
            <p class="sub">
              A narrow weight range can be healthy: Layer 2 learns small
              per-step updates. Judge structure and fresh-start rollouts
              together.
            </p>
            <p id="diagnostic" class="sub"></p>
          </section>
          <section class="panel">
            <h2>Layer 1 <small>· [49, 96]</small></h2>
            <p id="stats_layer1" class="sub">No weights yet</p>
            <canvas
              id="hist_layer1"
              class="chart"
              aria-label="Layer 1 uint8 weight histogram"
            ></canvas>
          </section>
          <section class="panel">
            <h2>Layer 2 <small>· [97, 12]</small></h2>
            <p id="stats_layer2" class="sub">No weights yet</p>
            <canvas
              id="hist_layer2"
              class="chart"
              aria-label="Layer 2 uint8 weight histogram"
            ></canvas>
          </section>
        </div>
      </section>
    </main>
    <script>
      "use strict";
      const $ = (id) => document.getElementById(id);
      const numeric = [
        "steps",
        "size",
        "lr",
        "qat_warmup",
        "unroll_min",
        "unroll_max",
        "batch_size",
        "pool_size",
        "projections",
        "val_interval",
        "preview_interval",
        "seed",
        "rgb_overflow_weight",
        "rgb_mean_weight",
      ];
      let image = null,
        targetSource = null,
        crop = { x: 0, y: 0, size: 1 },
        warmCheckpoint = null,
        active = false,
        initializing = true,
        draftChanged = false,
        drag = null,
        view = null,
        previewTimer = null,
        previewSerial = 0,
        lastSnapshot = {};
      function notify(message = "") {
        $("notice").textContent = message;
      }
      async function api(route, body) {
        const response = await fetch(
          route,
          body === undefined
            ? {}
            : {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
              },
        );
        const data = await response.json();
        if (!response.ok) throw Error(data.error || "Request failed");
        return data;
      }
      function params() {
        const p = {};
        for (const key of numeric) p[key] = Number($(key).value);
        for (const key of ["loss", "backbone", "training_mode", "aspect_mode", "vgg_weights", "vgg_padding", "vgg_layer_weights"])
          p[key] = $(key).value;
        p.avg_pool = $("avg_pool").checked;
        p.name = $("name").value || null;
        return p;
      }
      function payload() {
        return {
          target: targetSource,
          crop: $("aspect_mode").value === "stretch" ? null : crop,
          params: params(),
          warm_start: warmCheckpoint,
        };
      }
      function clampCrop() {
        if (!image) return;
        const side = crop.size * Math.min(image.width, image.height);
        crop.x = Math.max(0, Math.min(1 - side / image.width, crop.x));
        crop.y = Math.max(0, Math.min(1 - side / image.height, crop.y));
        $("cropSize").value = crop.size;
      }
      function drawCrop() {
        const canvas = $("cropCanvas"),
          ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (!image) {
          ctx.fillStyle = "#9daac0";
          ctx.fillText("Your target texture appears here", 170, 220);
          return;
        }
        const scale = Math.min(
            canvas.width / image.width,
            canvas.height / image.height,
          ),
          dx = (canvas.width - image.width * scale) / 2,
          dy = (canvas.height - image.height * scale) / 2;
        view = { scale, dx, dy };
        ctx.drawImage(image, dx, dy, image.width * scale, image.height * scale);
        const stretch = $("aspect_mode").value === "stretch";
        const side = crop.size * Math.min(image.width, image.height) * scale,
          x = dx + crop.x * image.width * scale,
          y = dy + crop.y * image.height * scale;
        if (!stretch) {
          ctx.fillStyle = "#0009";
          ctx.beginPath();
          ctx.rect(0, 0, canvas.width, canvas.height);
          ctx.rect(x, y, side, side);
          ctx.fill("evenodd");
          ctx.strokeStyle = "#85e3cf";
          ctx.lineWidth = 3;
          ctx.strokeRect(x, y, side, side);
          ctx.fillStyle = "#85e3cf";
          ctx.fillRect(x + side - 8, y + side - 8, 16, 16);
        }
        $("cropSize").disabled = stretch;
        $("cropMeta").textContent =
          `${image.width} × ${image.height} · x ${crop.x.toFixed(3)}, y ${crop.y.toFixed(3)}, size ${crop.size.toFixed(3)}`;
      }
      function queueTargetPreview() {
        draftChanged = true;
        clearTimeout(previewTimer);
        const serial = ++previewSerial;
        if (!targetSource || active) return;
        previewTimer = setTimeout(async () => {
          try {
            const result = await api("/api/preview-target", payload());
            if (serial === previewSerial && !active)
              $("preview_target").src = result.target;
            notify();
          } catch (error) {
            notify(error.message);
          }
        }, 180);
      }
      async function loadTarget(source, initialCrop = null) {
        const next = new Image();
        await new Promise((resolve, reject) => {
          next.onload = resolve;
          next.onerror = () => reject(Error("Could not decode this image."));
          next.src = source;
        });
        image = next;
        targetSource = source;
        crop = initialCrop
          ? { x: initialCrop[0], y: initialCrop[1], size: initialCrop[2] }
          : {
              x:
                (image.width - Math.min(image.width, image.height)) /
                2 /
                image.width,
              y:
                (image.height - Math.min(image.width, image.height)) /
                2 /
                image.height,
              size: 1,
            };
        clampCrop();
        drawCrop();
        queueTargetPreview();
        $("start").disabled = active;
      }
      function fileData(file) {
        return new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = () => reject(Error("Could not read file."));
          reader.readAsDataURL(file);
        });
      }
      async function chooseFile(file) {
        try {
          if (!file) return;
          if (file.size > 16 * 1024 * 1024)
            throw Error("Choose an image smaller than 16 MiB.");
          await loadTarget(await fileData(file));
          notify();
        } catch (error) {
          notify(error.message);
        }
      }
      $("targetFile").addEventListener("change", (event) =>
        chooseFile(event.target.files[0]),
      );
      for (const type of ["dragenter", "dragover"])
        $("dropZone").addEventListener(type, (event) => {
          event.preventDefault();
          if (!active) $("dropZone").classList.add("over");
        });
      for (const type of ["dragleave", "drop"])
        $("dropZone").addEventListener(type, (event) => {
          event.preventDefault();
          $("dropZone").classList.remove("over");
          if (type === "drop" && !active)
            chooseFile(event.dataTransfer.files[0]);
        });
      function pointer(event) {
        const box = $("cropCanvas").getBoundingClientRect();
        return {
          x: ((event.clientX - box.left) * 640) / box.width,
          y: ((event.clientY - box.top) * 440) / box.height,
        };
      }
      $("cropCanvas").addEventListener("pointerdown", (event) => {
        if (!image || active || $("aspect_mode").value === "stretch") return;
        const p = pointer(event),
          side = crop.size * Math.min(image.width, image.height) * view.scale,
          x = view.dx + crop.x * image.width * view.scale,
          y = view.dy + crop.y * image.height * view.scale;
        drag = {
          p,
          crop: { ...crop },
          mode:
            Math.hypot(p.x - x - side, p.y - y - side) < 30 ? "resize" : "move",
        };
        $("cropCanvas").setPointerCapture(event.pointerId);
      });
      $("cropCanvas").addEventListener("pointermove", (event) => {
        if (!drag) return;
        const p = pointer(event),
          dx = (p.x - drag.p.x) / view.scale,
          dy = (p.y - drag.p.y) / view.scale;
        if (drag.mode === "resize") {
          const maxSize =
            Math.min(image.width * (1 - crop.x), image.height * (1 - crop.y)) /
            Math.min(image.width, image.height);
          crop.size = Math.max(
            0.05,
            Math.min(
              1,
              maxSize,
              drag.crop.size +
                Math.max(dx, dy) / Math.min(image.width, image.height),
            ),
          );
        } else {
          crop.x = drag.crop.x + dx / image.width;
          crop.y = drag.crop.y + dy / image.height;
        }
        clampCrop();
        drawCrop();
        queueTargetPreview();
      });
      for (const event of ["pointerup", "pointercancel", "lostpointercapture"])
        $("cropCanvas").addEventListener(event, () => {
          drag = null;
        });
      $("cropSize").addEventListener("input", () => {
        crop.size = Number($("cropSize").value);
        clampCrop();
        drawCrop();
        queueTargetPreview();
      });
      for (const key of ["size", "aspect_mode"])
        $(key).addEventListener("change", () => {
          drawCrop();
          queueTargetPreview();
        });
      $("warmFile").addEventListener("change", async (event) => {
        try {
          warmCheckpoint = event.target.files[0]
            ? JSON.parse(await event.target.files[0].text())
            : null;
          notify();
        } catch (error) {
          warmCheckpoint = null;
          event.target.value = "";
          notify("Invalid checkpoint JSON: " + error.message);
        }
      });
      $("start").addEventListener("click", async () => {
        try {
          notify();
          $("start").disabled = true;
          await api("/api/start", payload());
          draftChanged = false;
          for (const key of ["pool", "rollout_float", "rollout_quant"])
            $("preview_" + key).removeAttribute("src");
          await poll();
        } catch (error) {
          notify(error.message);
          $("start").disabled = active || !image;
        }
      });
      $("stop").addEventListener("click", async () => {
        try {
          await api("/api/stop", {});
          await poll();
        } catch (error) {
          notify(error.message);
        }
      });
      function chart(id) {
        const canvas = $(id),
          ratio = window.devicePixelRatio || 1,
          w = canvas.clientWidth || 300,
          h = canvas.clientHeight || 170;
        canvas.width = Math.round(w * ratio);
        canvas.height = Math.round(h * ratio);
        const c = canvas.getContext("2d");
        c.scale(ratio, ratio);
        c.font = "11px system-ui";
        c.fillStyle = "#9daac0";
        return { c, w, h };
      }
      function drawLoss(history = []) {
        const { c, w, h } = chart("lossChart");
        const all = history
          .flatMap((p) => [p.train_loss, p.val_loss])
          .filter((v) => Number.isFinite(v) && v > 0);
        if (!all.length) {
          c.fillText("Loss appears after the first update", 12, 32);
          return;
        }
        let min = Math.log10(Math.min(...all)),
          max = Math.log10(Math.max(...all));
        if (max - min < 0.1) max = min + 0.1;
        const left = 52,
          top = 15,
          bottom = h - 24,
          right = w - 12;
        for (let i = 0; i < 4; i++) {
          const y = top + ((bottom - top) * i) / 3;
          c.strokeStyle = "#2a3243";
          c.beginPath();
          c.moveTo(left, y);
          c.lineTo(right, y);
          c.stroke();
          c.fillText(
            (10 ** (max - ((max - min) * i) / 3)).toPrecision(2),
            2,
            y + 4,
          );
        }
        const last = history.at(-1).step || 1;
        for (const [key, color] of [
          ["train_loss", "#85e3cf"],
          ["val_loss", "#b2a4ff"],
        ]) {
          c.strokeStyle = color;
          c.lineWidth = 2;
          c.beginPath();
          let begun = false;
          for (const p of history) {
            const value = p[key];
            if (!Number.isFinite(value) || value <= 0) continue;
            const x = left + ((right - left) * p.step) / last,
              y =
                bottom -
                ((Math.log10(value) - min) / (max - min)) * (bottom - top);
            if (!begun) c.moveTo(x, y);
            else c.lineTo(x, y);
            begun = true;
          }
          c.stroke();
        }
        c.fillText("0", left, bottom + 18);
        c.fillText("step " + last, Math.max(left, right - 65), bottom + 18);
      }
      function drawLayers(losses = {}) {
        const { c, w } = chart("layerChart"),
          names = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"],
          max = Math.max(0.000001, ...Object.values(losses));
        names.forEach((name, i) => {
          const y = 20 + i * 35,
            value = losses[name] || 0;
          c.fillStyle = "#9daac0";
          c.fillText(name, 0, y + 10);
          c.fillStyle = "#85e3cf";
          c.fillRect(64, y, Math.max(0, ((w - 125) * value) / max), 14);
          c.fillStyle = "#e9edf6";
          c.fillText(value.toFixed(4), w - 52, y + 11);
        });
      }
      function drawHistogram(name, stats) {
        const { c, w, h } = chart("hist_" + name);
        if (!stats) {
          $("stats_" + name).textContent = "No weights yet";
          c.fillText("Weights appear after validation", 8, 32);
          return;
        }
        const max = Math.max(1, ...stats.histogram),
          bar = (w - 16) / 32;
        stats.histogram.forEach((v, i) => {
          const height = ((h - 35) * v) / max;
          c.fillStyle = name === "layer1" ? "#85e3cf" : "#b2a4ff";
          c.fillRect(
            8 + i * bar,
            h - 25 - height,
            Math.max(1, bar - 1),
            height,
          );
        });
        c.fillStyle = "#9daac0";
        c.fillText("0", 8, h - 7);
        c.fillText("127", w / 2 - 10, h - 7);
        c.fillText("255", w - 30, h - 7);
        $("stats_" + name).textContent =
          `${stats.min}–${stats.max} · σ ${stats.std.toFixed(2)} · ${stats.range_percent.toFixed(1)}% range used`;
      }
      function render(status) {
        lastSnapshot = status;
        active = ["running", "stopping"].includes(status.state);
        $("runState").textContent =
          status.state[0].toUpperCase() + status.state.slice(1);
        $("stepMetric").textContent = `${status.step} / ${status.total_steps}`;
        $("speed").textContent =
          status.ms_per_step == null
            ? "—"
            : Math.round(status.ms_per_step).toLocaleString();
        const seconds = status.eta_seconds;
        $("eta").textContent =
          seconds == null
            ? "—"
            : `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`;
        $("targetFields").disabled = active || initializing;
        $("paramFields").disabled = active || initializing;
        $("start").disabled = active || initializing || !image;
        $("stop").disabled = !active || status.state === "stopping";
        $("download").setAttribute(
          "aria-disabled",
          status.best_step ? "false" : "true",
        );
        $("best").textContent =
          status.val_loss == null
            ? "Best validation: —"
            : `Best ${status.best_source} · step ${status.best_step} · loss ${status.val_loss.toFixed(5)}`;
        $("qat").textContent =
          status.training_mode === "bounded-float"
            ? "Training: Bounded float"
            : "Quantization: " +
              (status.step ? Math.round(status.qat_strength * 100) + "%" : "—");
        $("structure").textContent =
          status.collapsed === true
            ? "Low spatial structure"
            : status.collapsed === false
              ? "Spatial structure detected"
              : "";
        $("diagnostic").textContent = status.step
          ? "Loss values are weighted per-layer contributions. Best JSON is always validated with full uint8 quantization."
          : "";
        for (const [key, value] of Object.entries(status.previews || {})) {
          if (key === "target" && draftChanged && !active) continue;
          const img = $("preview_" + key);
          if (img && img.getAttribute("src") !== value) img.src = value;
        }
        drawLoss(status.history);
        drawLayers(status.layer_losses);
        for (const name of ["layer1", "layer2"])
          drawHistogram(name, status.weight_stats[name]);
        if (status.error) notify(status.error);
      }
      async function poll() {
        try {
          render(await api("/api/status"));
        } catch (error) {
          $("runState").textContent = "Disconnected";
          notify(error.message);
        }
      }
      window.addEventListener("resize", () => {
        if (lastSnapshot.state) render(lastSnapshot);
      });
      $("download").addEventListener("click", (event) => {
        if ($("download").getAttribute("aria-disabled") === "true")
          event.preventDefault();
      });
      (async () => {
        try {
          const info = await api("/api/info");
          $("accelerator").textContent = info.accelerator;
          $("override").textContent = info.hsa_override
            ? "HSA override " + info.hsa_override
            : "";
          for (const [key, value] of Object.entries(info.defaults)) {
            const input = $(key);
            if (input) {
              if (input.type === "checkbox") input.checked = value;
              else if (value != null) input.value = Array.isArray(value) ? value.join(",") : value;
            }
          }
          drawCrop();
          await poll();
          if (info.defaults.target) {
            const response = await fetch("/api/target");
            if (!response.ok)
              throw Error("Could not load the CLI target image.");
            await loadTarget(
              await fileData(await response.blob()),
              info.defaults.crop,
            );
          }
        } catch (error) {
          notify(error.message);
        }
        initializing = false;
        await poll();
        setInterval(poll, 750);
      })();
    </script>
  </body>
</html>
'''


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        validate_training_args(args)
        if not args.ui and args.target is None:
            raise ValueError("--target is required for CLI training; use --ui to choose an image interactively.")
        if not 0 <= args.port <= 65535:
            raise ValueError("--port must be in 0..65535.")
        device = resolve_device(args.device)
        log_device(device, args.device)
        if args.ui:
            return serve_workbench(args, device)
        print(f"[offline-nca] device={device} backbone={args.backbone} loss={args.loss} avg_pool={args.avg_pool} size={args.size} steps={args.steps}", flush=True)
        train(args, device)
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"[offline-nca] error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
