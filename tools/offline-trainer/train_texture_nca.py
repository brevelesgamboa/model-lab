#!/usr/bin/env python3
"""Standalone PyTorch + VGG Texture NCA trainer exporting gl-bench checkpoints.

Trains a 12-channel quantized Neural Cellular Automata matching gl-bench's exact
WebGL2 TextureNcaRuntime (identity, Sobel X, Sobel Y, Laplacian perception,
[49, 96] + [97, 12] dense layers with uint8 straight-through quantization, and
asynchronous 50% half-grid updates) using multi-layer VGG16 or VGG19 Sliced
Optimal Transport + Gram style loss.

Zero repository files are required at runtime. Download this single file and run:
  pip install torch torchvision pillow numpy
  python train_texture_nca.py --target texture.png --out custom.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
    from PIL import Image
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


def quantize_ste(value: torch.Tensor, scale: float, center: float = 127.0) -> torch.Tensor:
    return QuantizeSTE.apply(value, float(scale), float(center))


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


def load_warm_start_checkpoint(path: Path | str) -> Tuple[List[np.ndarray], Tuple[float, float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != PROFILE:
        raise ValueError(f"Unsupported checkpoint format {data.get('format')!r}; expected {PROFILE!r}.")
    layers = data.get("layers")
    expected_shapes = ([49, 96], [97, 12])
    if not isinstance(layers, list) or len(layers) != 2:
        raise ValueError("Checkpoint must contain exactly 2 layers.")
    weights_out: List[np.ndarray] = []
    scales_out: List[float] = []
    for layer, expected_shape in zip(layers, expected_shapes):
        if layer.get("shape") != expected_shape:
            raise ValueError(f"Expected layer shape {expected_shape}, got {layer.get('shape')!r}.")
        scale = float(layer.get("scale", 0.0))
        if not math.isfinite(scale) or scale <= 0 or scale > 8:
            raise ValueError(f"Invalid layer scale {scale!r}.")
        raw_bytes = np.asarray(layer.get("weights", []), dtype=np.float32)
        if raw_bytes.size != expected_shape[0] * expected_shape[1]:
            raise ValueError("Invalid weight byte length in warm-start checkpoint.")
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
            w2_body = torch.zeros((96, 12), dtype=torch.float32)
            w2_bias = torch.empty((1, 12), dtype=torch.float32).normal_(0.0, 0.025, generator=gen)
            w2_init = torch.cat([w2_body, w2_bias], dim=0)

        self.w1 = nn.Parameter(w1_init)
        self.w2 = nn.Parameter(w2_init)

    def prepare_weights(
        self, weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, float], Tuple[torch.Tensor, torch.Tensor, float]]:
        w1, w2 = weights if weights is not None else (self.w1, self.w2)
        s1, s2 = self.weight_scales
        u1 = quantize_ste(w1, s1, 127.0) / s1
        u2 = quantize_ste(w2, s2, 127.0) / s2
        return (u1[:-1], u1[-1:], s1), (u2[:-1], u2[-1:], s2)

    def perceive(self, state: torch.Tensor) -> torch.Tensor:
        b, _, h, w = state.shape
        padded = periodic_pad2d(state, 1)
        conv = F.conv2d(padded, self.perception_kernel, groups=CHANNELS)
        # Reorder from channel-major (c * 4 + band) to filter-major (band * 12 + c).
        filter_major = conv.view(b, CHANNELS, 4, h, w).transpose(1, 2).reshape(b, 48, h, w)
        return quantize_ste(filter_major, 4.0, 127.0)

    def dense(
        self,
        x: torch.Tensor,
        kernel: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        hidden: bool,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(-1, c)
        out = (flat @ kernel + bias) * scale
        q = quantize_ste(out, 2.0 if hidden else 4.0, 0.0 if hidden else 127.0)
        return q.view(b, h, w, kernel.shape[1]).permute(0, 3, 1, 2)

    def forward_step(
        self,
        state: torch.Tensor,
        mask: torch.Tensor,
        prepared: Optional[
            Tuple[Tuple[torch.Tensor, torch.Tensor, float], Tuple[torch.Tensor, torch.Tensor, float]]
        ] = None,
        clip_grad_norm: Optional[float] = None,
    ) -> torch.Tensor:
        p1, p2 = prepared if prepared is not None else self.prepare_weights()
        hidden = self.dense(self.perceive(state), p1[0], p1[1], p1[2], hidden=True)
        delta = self.dense(hidden, p2[0], p2[1], p2[2], hidden=False)
        next_state = quantize_ste(state + delta * mask, 4.0, 127.0)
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
            "objective": f"offline-pytorch-{backbone}-swl-gram",
            "backbone": backbone,
            "initialization": "pretrained-NCA" if base_checkpoint_id else "random-first-layer-zero-output-layer",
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
                "gridSize": 128,
                "previewSteps": 96,
            },
            "layers": layers,
        }


def compute_gram(features: torch.Tensor) -> torch.Tensor:
    b, c, h, w = features.shape
    flat = features.view(b, c, h * w)
    return torch.bmm(flat, flat.transpose(1, 2)) / float(max(1, h * w))


def sliced_optimal_transport_loss(
    pred_feat: torch.Tensor,
    target_feat: torch.Tensor,
    n_projections: int = 64,
) -> torch.Tensor:
    """1D sliced Wasserstein distance between spatial feature point clouds."""
    b, c, hp, wp = pred_feat.shape
    _, _, ht, wt = target_feat.shape
    pred_flat = pred_feat.view(b, c, hp * wp)
    target_flat = target_feat.view(1, c, ht * wt).expand(b, -1, -1)

    proj = torch.randn((c, n_projections), device=pred_feat.device, dtype=pred_feat.dtype)
    proj = F.normalize(proj, dim=0)

    pred_proj = torch.einsum("bcn,ck->bkn", pred_flat, proj)
    target_proj = torch.einsum("bcn,ck->bkn", target_flat, proj)

    pred_sorted, _ = torch.sort(pred_proj, dim=-1)
    target_sorted, _ = torch.sort(target_proj, dim=-1)

    if pred_sorted.shape[-1] != target_sorted.shape[-1]:
        target_sorted = F.interpolate(
            target_sorted, size=pred_sorted.shape[-1], mode="linear", align_corners=True
        )
    return F.mse_loss(pred_sorted, target_sorted)


class VggStyleLoss(nn.Module):
    """Multi-layer VGG16/VGG19 Sliced Optimal Transport + Gram style objective with toroidal padding."""

    def __init__(
        self,
        target_rgb_m11: torch.Tensor,
        *,
        backbone: str = "vgg16",
        vgg_weights: str = "default",
        device: torch.device,
        toroidal_pad: int = 16,
    ) -> None:
        super().__init__()
        if backbone not in VGG_TAP_INDICES:
            raise ValueError(f"Unsupported backbone {backbone!r}; choose 'vgg16' or 'vgg19'.")
        self.backbone = backbone
        self.pad = int(toroidal_pad)
        self.taps = VGG_TAP_INDICES[backbone]

        weights_arg = "DEFAULT" if vgg_weights == "default" else None
        loader = tv_models.vgg16 if backbone == "vgg16" else tv_models.vgg19
        vgg = loader(weights=weights_arg).features[: max(self.taps) + 1].to(device).eval()
        for mod in vgg.modules():
            if isinstance(mod, nn.ReLU):
                mod.inplace = False
        for param in vgg.parameters():
            param.requires_grad_(False)
        self.vgg = vgg

        mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean)
        self.register_buffer("imagenet_std", std)
        self.register_buffer("target_rgb_m11", target_rgb_m11.to(device))

        with torch.no_grad():
            blocks = self._extract_blocks(self.target_rgb_m11, random_roll=False)
            self.target_feats: List[torch.Tensor] = []
            self.target_stds: List[torch.Tensor] = []
            self.target_grams: List[torch.Tensor] = []
            self.target_gram_scales: List[torch.Tensor] = []
            for idx, blk in enumerate(blocks):
                feat_mean = blk.mean(dim=(2, 3), keepdim=True)
                feat_std = torch.clamp((blk - feat_mean).pow(2).mean().sqrt(), min=0.1)
                norm_blk = blk / feat_std
                gram = compute_gram(norm_blk)
                gram_scale = gram.pow(2).mean() + 0.01
                self.target_stds.append(feat_std)
                self.target_feats.append(norm_blk)
                self.target_grams.append(gram)
                self.target_gram_scales.append(gram_scale)

            self.target_mean_rgb = self.target_rgb_m11.mean(dim=(2, 3))
            self.target_dx, self.target_dy = self._spatial_diffs(self.target_rgb_m11)
            self.target_diff_scale = (
                0.5 * (self.target_dx.pow(2).mean() + self.target_dy.pow(2).mean()) + 0.005
            )

    @staticmethod
    def _spatial_diffs(rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dx = torch.roll(rgb, shifts=-1, dims=-1) - rgb
        dy = torch.roll(rgb, shifts=-1, dims=-2) - rgb
        return dx, dy

    def _extract_blocks(self, rgb_m11: torch.Tensor, *, random_roll: bool) -> List[torch.Tensor]:
        _, _, h, w = rgb_m11.shape
        x = (rgb_m11 + 1.0) * 0.5
        if random_roll:
            sy = random.randrange(h)
            sx = random.randrange(w)
            if sy or sx:
                x = torch.roll(x, shifts=(sy, sx), dims=(-2, -1))
        if self.pad > 0:
            x = periodic_pad2d(x, self.pad)
        x = (x - self.imagenet_mean) / self.imagenet_std

        outputs: List[torch.Tensor] = []
        stride = 1
        cur = x
        tap_set = set(self.taps)
        for idx, layer in enumerate(self.vgg):
            cur = layer(cur)
            if isinstance(layer, nn.MaxPool2d):
                stride *= 2
            if idx in tap_set:
                crop = self.pad // stride if self.pad > 0 else 0
                if crop > 0 and cur.shape[-2] > 2 * crop and cur.shape[-1] > 2 * crop:
                    cropped = cur[:, :, crop:-crop, crop:-crop]
                else:
                    cropped = cur
                outputs.append(cropped)
        return outputs

    def style_loss(self, pred_rgb_m11: torch.Tensor, *, random_roll: bool = True) -> torch.Tensor:
        blocks = self._extract_blocks(pred_rgb_m11, random_roll=random_roll)
        layer_weights = (0.35, 1.0, 1.0, 1.0, 0.85)
        terms: List[torch.Tensor] = []
        for idx, blk in enumerate(blocks):
            norm_pred = blk / self.target_stds[idx]
            gram_pred = compute_gram(norm_pred)
            gram_loss = (
                (gram_pred - self.target_grams[idx]).pow(2).mean() / self.target_gram_scales[idx]
            )
            sw_loss = sliced_optimal_transport_loss(norm_pred, self.target_feats[idx], n_projections=64)
            terms.append((sw_loss + 0.5 * gram_loss) * layer_weights[idx])

        dx, dy = self._spatial_diffs(pred_rgb_m11)
        dx_m = dx.pow(2).mean(dim=(2, 3)) - self.target_dx.pow(2).mean(dim=(2, 3))
        dy_m = dy.pow(2).mean(dim=(2, 3)) - self.target_dy.pow(2).mean(dim=(2, 3))
        smooth_loss = (0.5 * (dx_m.pow(2).mean() + dy_m.pow(2).mean())) / self.target_diff_scale
        color_loss = (pred_rgb_m11.mean(dim=(2, 3)) - self.target_mean_rgb).pow(2).mean() * 0.5

        return torch.stack(terms).mean() + smooth_loss * 0.25 + color_loss


def rgb_contrast(rgb_m11: torch.Tensor) -> float:
    centered = rgb_m11 - rgb_m11.mean(dim=(2, 3), keepdim=True)
    return float(torch.sqrt(centered.pow(2).mean() + 1e-12).item() * 0.5)


def load_target_image(path: Path | str, size: int) -> torch.Tensor:
    img = Image.open(Path(path)).convert("RGB")
    w, h = img.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def save_rgb_grid_png(rgb_m11: torch.Tensor, path: Path | str) -> None:
    out_file = Path(path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    batch = torch.clamp((rgb_m11.detach().cpu() + 1.0) * 0.5, 0.0, 1.0)
    b, _, h, w = batch.shape
    cols = min(b, 2)
    rows = math.ceil(b / cols)
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx in range(b):
        r, c = divmod(idx, cols)
        tile = (batch[idx].permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile
    Image.fromarray(canvas).save(out_file)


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
def evaluate_quantized_candidate(
    model: TextureNcaModel,
    style_loss_fn: VggStyleLoss,
    weights_np: Tuple[np.ndarray, np.ndarray],
    *,
    eval_size: int = 128,
    seed: int = 1,
    ages: Tuple[int, int] = (48, 96),
) -> Tuple[float, bool, torch.Tensor]:
    """Evaluates quantized weights on deterministic fresh zeros rollouts at ages 48 & 96."""
    device = model.w1.device
    s1, s2 = model.weight_scales
    w1_bytes = torch.tensor(quantize_weights_to_bytes(weights_np[0], s1), dtype=torch.float32, device=device).view(49, 96)
    w2_bytes = torch.tensor(quantize_weights_to_bytes(weights_np[1], s2), dtype=torch.float32, device=device).view(97, 12)
    w1_u = (w1_bytes - 127.0) / 255.0
    w2_u = (w2_bytes - 127.0) / 255.0
    prepared = ((w1_u[:-1], w1_u[-1:], s1), (w2_u[:-1], w2_u[-1:], s2))

    rng = torch.Generator(device="cpu").manual_seed(seed)
    state = torch.zeros((1, CHANNELS, eval_size, eval_size), dtype=torch.float32, device=device)

    target_rgb = style_loss_fn.target_rgb_m11
    min_contrast = min(0.015, rgb_contrast(target_rgb) * 0.2)
    min_coarse = min(0.01, rgb_contrast(F.avg_pool2d(target_rgb, 4)) * 0.15)

    losses: List[float] = []
    collapsed = False
    prev_age = 0
    for age in ages:
        for _ in range(age - prev_age):
            rand_cpu = (torch.rand((1, 1, eval_size, eval_size), generator=rng) < 0.5).to(torch.float32)
            mask = rand_cpu.to(device)
            state = model.forward_step(state, mask, prepared=prepared)
        prev_age = age
        rgb = torch.clamp(state[:, :3], -1.0, 1.0)
        # Fixed seeded projection evaluation for deterministic comparison across checkpoints.
        torch.manual_seed(seed + age)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + age)
        val_loss = float(style_loss_fn.style_loss(rgb, random_roll=False).item())
        c_fine = rgb_contrast(rgb)
        c_coarse = rgb_contrast(F.avg_pool2d(rgb, 4))
        losses.append(val_loss)
        if c_fine < min_contrast or c_coarse < min_coarse:
            collapsed = True

    return sum(losses) / len(losses), collapsed, torch.clamp(state[:, :3], -1.0, 1.0)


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
    parser.add_argument("--target", required=True, type=Path, help="Path to target texture image.")
    parser.add_argument("--out", type=Path, default=None, help="Output .json checkpoint path.")
    parser.add_argument("--name", type=str, default=None, help="Display name embedded in checkpoint.")
    parser.add_argument("--steps", type=int, default=2500, help="Optimizer training steps (default: 2500).")
    parser.add_argument("--size", type=int, default=128, help="Training grid size (default: 128).")
    parser.add_argument("--pool-size", type=int, default=256, help="Persistent state pool size (default: 256).")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size (default: 4).")
    parser.add_argument("--lr", type=float, default=2e-3, help="Initial Adam learning rate (default: 2e-3).")
    parser.add_argument("--warm-start", type=Path, default=None, help="Optional checkpoint JSON to fine-tune from.")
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
    parser.add_argument("--unroll-max", type=int, default=64, help="Maximum unroll steps per iteration (default: 64).")
    parser.add_argument("--val-interval", type=int, default=100, help="Quantized fresh-start validation cadence.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.steps < 1:
        raise ValueError("--steps must be >= 1.")
    if args.size < 16 or args.size > 512 or args.size % 8 != 0:
        raise ValueError("--size must be a multiple of 8 between 16 and 512.")
    if args.pool_size < args.batch_size:
        args.pool_size = args.batch_size

    try:
        device = resolve_device(args.device)
    except RuntimeError as exc:
        print(f"[offline-nca] error: {exc}", file=sys.stderr)
        return 1
    log_device(device, args.device)
    print(f"[offline-nca] device={device} backbone={args.backbone} size={args.size} steps={args.steps}")

    out_path = args.out or Path(f"{args.target.stem}.nca-checkpoint.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    display_name = sanitize_name(args.name or out_path.stem.replace(".nca-checkpoint", "").replace("-", " ").replace("_", " "))
    checkpoint_id = sanitize_id(args.name or out_path.stem.replace(".nca-checkpoint", ""))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    warm_weights = None
    weight_scales = DEFAULT_WEIGHT_SCALES
    base_checkpoint_id = None
    if args.warm_start is not None:
        warm_weights, weight_scales = load_warm_start_checkpoint(args.warm_start)
        warm_json = json.loads(args.warm_start.read_text(encoding="utf-8"))
        base_checkpoint_id = warm_json.get("id")
        print(f"[offline-nca] warm-started from {args.warm_start} ({base_checkpoint_id})")

    target_rgb = load_target_image(args.target, args.size)
    model = TextureNcaModel(
        weight_scales=weight_scales,
        warm_weights=warm_weights,
        seed=args.seed,
        device=device,
    ).to(device)
    style_loss = VggStyleLoss(
        target_rgb,
        backbone=args.backbone,
        vgg_weights=args.vgg_weights,
        device=device,
        toroidal_pad=16,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    pool = torch.zeros((args.pool_size, CHANNELS, args.size, args.size), dtype=torch.float32, device=device)

    ema_w1 = model.w1.detach().clone()
    ema_w2 = model.w2.detach().clone()
    ema_warmup = 30
    ema_decay = 0.98

    best_score: Optional[Tuple[bool, float]] = None  # (collapsed, val_loss)
    best_weights_np: Optional[Tuple[np.ndarray, np.ndarray]] = None
    best_kind = "live"
    best_step = 0
    best_val_loss: Optional[float] = None

    started_at = time.time()
    unroll_hi = max(args.unroll_min, args.unroll_max)

    for step_idx in range(1, args.steps + 1):
        lr_now = cosine_lr_with_hold(step_idx - 1, args.steps, args.lr, args.lr * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        batch_indices = random.sample(range(args.pool_size), args.batch_size)
        state = pool[batch_indices].clone()
        if (step_idx - 1) % 16 == 0:
            state[0] = 0.0
        if args.batch_size >= 2 and (step_idx - 1) % 4 == 0:
            state[1] = apply_toroidal_damage(state[1 : 2], args.size)[0]

        unroll = random.randint(args.unroll_min, unroll_hi)
        optimizer.zero_grad(set_to_none=True)
        prepared = model.prepare_weights()
        cur = state
        for _ in range(unroll):
            mask = make_sparse_mask(args.batch_size, args.size, device)
            cur = model.forward_step(cur, mask, prepared=prepared, clip_grad_norm=1.0)

        rgb_raw = cur[:, :3]
        rgb_clamped = StraightThroughClamp.apply(rgb_raw)
        s_loss = style_loss.style_loss(rgb_clamped, random_roll=True)
        state_overflow = F.relu(cur.abs() - 1.7).pow(2).mean() * 0.01
        rgb_overflow = F.relu(rgb_raw.abs() - 0.98).pow(2).mean() * 0.2
        total_loss = s_loss + state_overflow + rgb_overflow
        total_loss.backward()

        # Per-parameter L2 gradient normalization matching Texture NCA.
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(param.grad.norm() + 1e-8)

        optimizer.step()
        model.clamp_weights_()

        with torch.no_grad():
            pool[batch_indices] = cur.detach()
            decay = 0.0 if step_idx < ema_warmup else ema_decay
            ema_w1.mul_(decay).add_(model.w1.detach(), alpha=1.0 - decay)
            ema_w2.mul_(decay).add_(model.w2.detach(), alpha=1.0 - decay)

        should_validate = (
            step_idx == 1
            or step_idx % max(1, args.val_interval) == 0
            or step_idx == args.steps
        )
        if should_validate:
            eval_grid = 128 if args.size >= 64 else args.size
            candidates: List[Tuple[str, Tuple[np.ndarray, np.ndarray]]] = [
                ("live", (model.w1.detach().cpu().numpy(), model.w2.detach().cpu().numpy()))
            ]
            if step_idx >= ema_warmup:
                candidates.append(
                    ("ema", (ema_w1.detach().cpu().numpy(), ema_w2.detach().cpu().numpy()))
                )

            best_preview_rgb = None
            for kind, cand_np in candidates:
                val_loss, collapsed, preview_rgb = evaluate_quantized_candidate(
                    model, style_loss, cand_np, eval_size=eval_grid, seed=1
                )
                score = (collapsed, val_loss)
                if best_score is None or (best_score[0] and not collapsed) or (
                    best_score[0] == collapsed and val_loss < best_score[1]
                ):
                    best_score = score
                    best_weights_np = (cand_np[0].copy(), cand_np[1].copy())
                    best_kind = kind
                    best_step = step_idx
                    best_val_loss = val_loss
                    best_preview_rgb = preview_rgb

            elapsed = time.time() - started_at
            print(
                f"step {step_idx:5d}/{args.steps} | train_loss={total_loss.item():.5f} "
                f"| best={best_kind}@{best_step} val_loss={best_val_loss:.5f} "
                f"| collapsed={best_score[0]} | lr={lr_now:.6f} | {elapsed:.1f}s"
            )
            if args.preview_dir is not None:
                save_rgb_grid_png(
                    rgb_clamped, args.preview_dir / f"step_{step_idx:06d}_batch.png"
                )
                if best_preview_rgb is not None:
                    save_rgb_grid_png(
                        best_preview_rgb, args.preview_dir / f"step_{step_idx:06d}_best_{best_kind}.png"
                    )

    if best_weights_np is None:
        best_weights_np = (model.w1.detach().cpu().numpy(), model.w2.detach().cpu().numpy())

    checkpoint = model.build_checkpoint_dict(
        checkpoint_id=checkpoint_id,
        name=display_name,
        weights_np=best_weights_np,
        seed=1,
        steps_trained=best_step or args.steps,
        target_size=(args.size, args.size),
        backbone=args.backbone,
        validation_loss=best_val_loss,
        base_checkpoint_id=base_checkpoint_id,
    )
    out_path.write_text(json.dumps(checkpoint, separators=(",", ":")), encoding="utf-8")
    print(
        f"[offline-nca] saved {best_kind} checkpoint (step {best_step or args.steps}) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
