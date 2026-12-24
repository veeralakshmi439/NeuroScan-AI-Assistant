from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from ai.preprocessing.transforms import pil_to_rgb


def _find_target_layer(model: nn.Module, architecture: str) -> nn.Module | None:
    """Return the final spatial convolutional block suitable for Grad-CAM."""
    arch = architecture.lower()
    if arch == "resnet18" and hasattr(model, "layer4"):
        layer4 = getattr(model, "layer4")
        if len(layer4) > 0:
            return layer4[-1]
    if arch == "efficientnet_b0" and hasattr(model, "features"):
        features = getattr(model, "features")
        if len(features) > 0:
            return features[-1]
    # Generic fallback: last Conv2d module in the network
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def _blue_yellow_red_rgba(cam_01: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] attention values to Blue -> Yellow -> Red RGBA uint8.

    - Low attention (0.0): Blue
    - Medium attention (0.5): Yellow
    - High attention (1.0): Red
    Alpha scales gently with attention so background MRI anatomy stays crisp.
    """
    v = np.clip(cam_01.astype(np.float32), 0.0, 1.0)
    r = np.zeros_like(v)
    g = np.zeros_like(v)
    b = np.zeros_like(v)

    low = v < 0.5
    t_low = v[low] * 2.0  # 0 -> 1 over [0, 0.5]
    # Blue (30, 90, 255) -> Yellow (255, 230, 30)
    r[low] = 30.0 + (255.0 - 30.0) * t_low
    g[low] = 90.0 + (230.0 - 90.0) * t_low
    b[low] = 255.0 + (30.0 - 255.0) * t_low

    high = ~low
    t_high = (v[high] - 0.5) * 2.0  # 0 -> 1 over [0.5, 1.0]
    # Yellow (255, 230, 30) -> Red (225, 25, 25)
    r[high] = 255.0 + (225.0 - 255.0) * t_high
    g[high] = 230.0 + (25.0 - 230.0) * t_high
    b[high] = 30.0 + (25.0 - 30.0) * t_high

    # Smooth alpha curve so very low values stay unobtrusive
    alpha = np.clip(50.0 + 205.0 * (v ** 0.85), 0.0, 255.0)
    rgba = np.stack([r, g, b, alpha], axis=-1).astype(np.uint8)
    return rgba


def _pil_to_png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _describe_attention_region(cam_01: np.ndarray, predicted_class: str, confidence: float) -> str:
    """Summarize where the model's Grad-CAM attention peaked without claiming a lesion."""
    h, w = cam_01.shape
    peak_y, peak_x = np.unravel_index(int(np.argmax(cam_01)), cam_01.shape)

    vert = "upper" if peak_y < h / 3 else ("lower" if peak_y > 2 * h / 3 else "middle")
    horiz = "left" if peak_x < w / 3 else ("right" if peak_x > 2 * w / 3 else "central")
    location = "central" if (vert == "middle" and horiz == "central") else f"{vert}-{horiz}"

    high_attn_pct = float(np.mean(cam_01 >= 0.65) * 100.0)
    return (
        f"Grad-CAM model attention for '{predicted_class}' ({confidence * 100:.1f}% confidence) "
        f"peaked in the {location} image quadrant; higher-attention regions (>=65% of peak) "
        f"span {high_attn_pct:.1f}% of the image frame. This reflects model focus only, not a confirmed lesion."
    )


def generate_gradcam_for_image(
    model: nn.Module,
    architecture: str,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class_idx: int,
    predicted_class: str,
    confidence: float,
    max_side: int = 512,
    default_overlay_alpha: float = 0.45,
) -> dict[str, Any]:
    """Compute genuine Grad-CAM visualizations from actual model activations and gradients.

    Returns original, standalone RGBA heatmap, and blended overlay PNG data URLs,
    all matching the original image aspect ratio and orientation.
    """
    display_orig = pil_to_rgb(original_image).copy()
    display_orig.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    disp_w, disp_h = display_orig.size

    target_layer = _find_target_layer(model, architecture)
    if target_layer is None:
        return {
            "visualization_available": False,
            "visualization_type": None,
            "original_image": _pil_to_png_data_url(display_orig),
            "heatmap_image": None,
            "overlay_image": None,
            "attention_summary": "Abnormal region localization is currently unavailable for this model.",
        }

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_in, grad_out):
        if grad_out and grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        x = input_tensor.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            score = logits[0, target_class_idx]
            score.backward()

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        act = activations[0][0]   # [C, H, W]
        grad = gradients[0][0]    # [C, H, W]
        weights = grad.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

        cam_min = float(cam.min())
        cam_max = float(cam.max())
        if cam_max - cam_min < 1e-8:
            # Flat/zero activation map — do not fabricate a heatmap
            return {
                "visualization_available": False,
                "visualization_type": None,
                "original_image": _pil_to_png_data_url(display_orig),
                "heatmap_image": None,
                "overlay_image": None,
                "attention_summary": "Abnormal region localization is currently unavailable for this model output (flat activation map).",
            }

        cam_norm = (cam - cam_min) / (cam_max - cam_min)
        cam_pil = Image.fromarray((cam_norm * 255.0).astype(np.uint8), mode="L").resize(
            (disp_w, disp_h), Image.Resampling.BILINEAR
        )
        cam_resized = np.asarray(cam_pil, dtype=np.float32) / 255.0

        heatmap_rgba = Image.fromarray(_blue_yellow_red_rgba(cam_resized), mode="RGBA")
        # Scale alpha by default_overlay_alpha for the downloadable blended overlay
        overlay_rgba = heatmap_rgba.copy()
        alpha_arr = np.asarray(overlay_rgba.getchannel("A"), dtype=np.float32) * float(default_overlay_alpha)
        overlay_rgba.putalpha(Image.fromarray(np.clip(alpha_arr, 0, 255).astype(np.uint8), mode="L"))
        blended = Image.alpha_composite(display_orig.convert("RGBA"), overlay_rgba).convert("RGB")

        return {
            "visualization_available": True,
            "visualization_type": "gradcam",
            "original_image": _pil_to_png_data_url(display_orig),
            "heatmap_image": _pil_to_png_data_url(heatmap_rgba),
            "overlay_image": _pil_to_png_data_url(blended),
            "attention_summary": _describe_attention_region(cam_resized, predicted_class, confidence),
        }
    except Exception:
        return {
            "visualization_available": False,
            "visualization_type": None,
            "original_image": _pil_to_png_data_url(display_orig),
            "heatmap_image": None,
            "overlay_image": None,
            "attention_summary": "Abnormal region localization is currently unavailable for this model.",
        }
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)
