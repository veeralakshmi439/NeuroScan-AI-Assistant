from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageOps

# Stage 1 protection: decompression bomb cap (25 megapixels)
Image.MAX_IMAGE_PIXELS = 25_000_000

# Stage 2: dimension bounds
MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 4096

# Stage 3: blank / uniform / noise thresholds
MIN_GRAY_STD = 3.0
MIN_DYNAMIC_RANGE_P99_P1 = 10.0
MIN_UNIQUE_VALUES = 2  # Exactly 1 unique value = solid colour; 2+ high-contrast values go to Stage 4 graphic check

EXTREME_DARK_MEAN = 3.0
EXTREME_DARK_P99 = 25.0
EXTREME_BRIGHT_MEAN = 248.0
EXTREME_BRIGHT_P1 = 225.0

NOISE_ADJ_DIFF_MIN = 45.0
NOISE_STD_MIN = 55.0
NOISE_UNIQUE_MIN = 180

# Stage 4: drawing / geometric shape / flat graphic / gradient detection
# All measured inside the non-background foreground so dark MRI borders NEVER cause false rejections.
GRAPHIC_FG_TOP3_BIN_SHARE = 0.68      # >= 68% of foreground pixels in just 3 quantized bins (bin width 4)
GRAPHIC_FG_ENTROPY_MIN = 2.9          # Shannon entropy (bits) of foreground pixel intensities
GRAPHIC_INTERIOR_PATCH_STD_MIN = 3.0  # Median std of interior 8x8 foreground patches (flat shapes & smooth gradients)
GRAPHIC_FLAT_PATCH_RATIO_MAX = 0.72   # Share of interior 8x8 patches with std < 2.0 (flat fills/cartoons/shapes)
GRAPHIC_UNIQUE_FG_MIN = 20            # Too few unique gray values inside foreground (diagrams/icons/shapes)
GRAPHIC_GRADIENT_HF_MIN = 1.2         # High-frequency residual std inside interior (catches pure synthetic gradients)
SKETCH_SPARSE_FG_MAX = 0.14           # Very sparse bright/dark strokes on uniform background

# Stage 5: heuristic domain validation (NOT a trained MRI-vs-non-MRI classifier!)
DOMAIN_COLOR_DIFF_REJECT = 25.0
DOMAIN_COLOR_DIFF_WARN = 15.0
DOMAIN_WHITE_BG_REJECT = 0.78

# Stage 6: non-blocking image quality warning thresholds
LOW_CONTRAST_STD = 12.0
LOW_CONTRAST_RANGE = 35.0
LOW_BLUR_LAPLACIAN_VAR = 8.0


@dataclass
class ValidationResult:
    is_valid: bool
    status: str  # VALIDATION_PASSED | VALIDATION_WARNING | VALIDATION_FAILED
    reason_code: str
    category: str
    message: str
    stages_passed: list[str] = field(default_factory=list)
    warnings: list[dict[str, str]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    domain_check: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_rgb_and_gray(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    img = ImageOps.exif_transpose(image)
    if img.mode in ("I;16", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = np.percentile(arr, [1, 99])
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            u8 = np.zeros(arr.shape, dtype=np.uint8)
        else:
            u8 = (np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
        return np.stack([u8, u8, u8], axis=-1), u8

    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    return rgb, gray


def _laplacian_variance(gray: np.ndarray) -> float:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    g = gray.astype(np.float32)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def _shannon_entropy(values: np.ndarray, num_bins: int = 64) -> float:
    if values.size == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=num_bins, range=(0, 256))
    probs = hist[hist > 0].astype(np.float64) / float(values.size)
    return float(-np.sum(probs * np.log2(probs)))


def _interior_texture_stats(gray: np.ndarray, fg_mask: np.ndarray) -> dict[str, float]:
    """Compute patch-level texture strictly INSIDE the foreground region (ignoring dark MRI background)."""
    h, w = gray.shape
    patch = 8
    stds: list[float] = []
    hf_vals: list[float] = []
    g = gray.astype(np.float32)

    for y in range(0, h - patch + 1, patch):
        for x in range(0, w - patch + 1, patch):
            pm = fg_mask[y : y + patch, x : x + patch]
            # Consider only strictly interior foreground patches (avoids outer skull/shape boundary edge!)
            if float(pm.mean()) < 0.98:
                continue
            pg = g[y : y + patch, x : x + patch]
            stds.append(float(pg.std()))
            # High-frequency residual = deviation from local 2D average (zero on flat fills & linear gradients!)
            if patch >= 4:
                lap = (
                    pg[:-2, 1:-1]
                    + pg[2:, 1:-1]
                    + pg[1:-1, :-2]
                    + pg[1:-1, 2:]
                    - 4.0 * pg[1:-1, 1:-1]
                )
                hf_vals.append(float(lap.std()))

    if not stds:
        return {
            "interior_patch_count": 0,
            "interior_patch_std_median": 0.0,
            "interior_flat_patch_ratio": 1.0,
            "interior_hf_std_median": 0.0,
        }

    arr_std = np.asarray(stds, dtype=np.float32)
    arr_hf = np.asarray(hf_vals, dtype=np.float32) if hf_vals else np.zeros(1, dtype=np.float32)
    return {
        "interior_patch_count": len(stds),
        "interior_patch_std_median": round(float(np.median(arr_std)), 3),
        "interior_flat_patch_ratio": round(float(np.mean(arr_std < 2.0)), 4),
        "interior_hf_std_median": round(float(np.median(arr_hf)), 3),
    }


def check_drawing_or_graphic(gray: np.ndarray) -> dict[str, Any]:
    """Stage 4: Detect drawings, geometric shapes (circles/squares/triangles), sketches,
    icons, logos, cartoons, artificial gradients, diagrams, and simple graphics.

    Evaluates foreground-only texture, entropy, quantized tone concentration, and
    interior high-frequency detail so valid dark-background brain MRI slices pass cleanly.
    """
    # Choose foreground opposite to the dominant background corner intensity
    corners = np.array([gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]], dtype=np.float32)
    bg_is_light = float(np.median(corners)) > 180.0
    if bg_is_light:
        fg_mask = gray < 235
    else:
        fg_mask = gray > 15

    fg_ratio = float(fg_mask.mean())
    fg_pixels = gray[fg_mask]
    if fg_pixels.size < 64:
        return {
            "is_graphic": True,
            "reason_code": "NON_MRI_GRAPHIC",
            "category": "Empty or minimal graphic",
            "message": "The uploaded image does not contain enough anatomical structure to be a brain MRI scan.",
            "stats": {"fg_ratio": round(fg_ratio, 4)},
        }

    fg_unique = int(np.unique(fg_pixels).size)
    fg_entropy = _shannon_entropy(fg_pixels, num_bins=64)

    # Quantized tone concentration (bin width 4 -> absorbs minor JPEG ringing around flat fills!)
    q_bins = (fg_pixels // 4).astype(np.int32)
    counts = np.bincount(q_bins, minlength=64)
    top3_share = float(np.sort(counts)[-3:].sum()) / float(fg_pixels.size)

    # Work at capped 256px resolution for consistent patch scale
    small_gray = Image.fromarray(gray, mode="L")
    small_mask = Image.fromarray((fg_mask.astype(np.uint8) * 255), mode="L")
    small_gray.thumbnail((256, 256), Image.Resampling.BILINEAR)
    small_mask.thumbnail((256, 256), Image.Resampling.NEAREST)
    sg = np.asarray(small_gray, dtype=np.uint8)
    sm = np.asarray(small_mask, dtype=np.uint8) > 127
    tex = _interior_texture_stats(sg, sm)

    # Also measure overall unique quantized values on light-bg charts/sketches
    stats = {
        "bg_is_light": bg_is_light,
        "fg_ratio": round(fg_ratio, 4),
        "fg_unique_values": fg_unique,
        "fg_entropy_bits": round(fg_entropy, 3),
        "fg_top3_bin_share": round(top3_share, 4),
        **tex,
    }

    # Case 1: Flat geometric shapes (circle, square, triangle, rectangle, icon, logo, flat cartoon)
    # Interior is overwhelmingly flat / few distinct intensity tones / ultra-low entropy
    if (
        fg_unique < GRAPHIC_UNIQUE_FG_MIN
        or (top3_share >= GRAPHIC_FG_TOP3_BIN_SHARE and fg_entropy < GRAPHIC_FG_ENTROPY_MIN + 0.6)
        or (
            tex["interior_patch_count"] >= 10
            and tex["interior_flat_patch_ratio"] >= GRAPHIC_FLAT_PATCH_RATIO_MAX
            and fg_entropy < 4.8
        )
    ):
        return {
            "is_graphic": True,
            "reason_code": "NON_MRI_GRAPHIC",
            "category": "Drawing or geometric graphic",
            "message": "The uploaded image appears to be a simple drawing or geometric graphic, not a brain MRI scan.",
            "stats": stats,
        }

    # Case 2: Smooth artificial gradients (linear/radial gradients have many unique values
    # and high entropy, yet ZERO interior high-frequency anatomical micro-texture!)
    if (
        tex["interior_patch_count"] >= 20
        and tex["interior_hf_std_median"] < GRAPHIC_GRADIENT_HF_MIN
        and tex["interior_patch_std_median"] < 6.0
    ):
        return {
            "is_graphic": True,
            "reason_code": "NON_MRI_GRAPHIC",
            "category": "Artificial gradient or computer-generated graphic",
            "message": "The uploaded image appears to be a smooth computer-generated graphic or gradient without brain MRI texture.",
            "stats": stats,
        }

    # Case 3: Sparse hand-drawn sketches, wireframes, simple diagrams, line charts
    if fg_ratio < SKETCH_SPARSE_FG_MAX and fg_entropy < 4.0:
        return {
            "is_graphic": True,
            "reason_code": "NON_MRI_GRAPHIC",
            "category": "Sketch, diagram, or line graphic",
            "message": "The uploaded image appears to be a sparse drawing, sketch, or diagram rather than a brain MRI scan.",
            "stats": stats,
        }

    # Case 4: Light-background charts / flat illustrations / cartoons with quantized palette
    if bg_is_light and (top3_share >= 0.55 or fg_entropy < 4.2) and fg_unique < 120:
        return {
            "is_graphic": True,
            "reason_code": "NON_MRI_GRAPHIC",
            "category": "Illustration, chart, or graphic",
            "message": "The uploaded image appears to be a cartoon, chart, or flat graphic rather than a brain MRI scan.",
            "stats": stats,
        }

    return {
        "is_graphic": False,
        "reason_code": "TEXTURE_CHECK_PASS",
        "category": "Passed texture check",
        "message": "Image contains continuous foreground texture consistent with non-flat imaging.",
        "stats": stats,
    }


def check_mri_domain(rgb: np.ndarray, gray: np.ndarray) -> dict[str, Any]:
    """Stage 5: Separated heuristic Brain MRI domain-validation component.

    Honesty note:
    Pixel statistics and texture checks alone CANNOT reliably catch every grayscale
    non-MRI photograph (e.g., grayscale portrait, animal, or chest X-ray).
    A dedicated trained MRI-vs-non-MRI classifier evaluated with precision, recall,
    F1, and confusion matrix on labelled negatives is recommended for production.
    """
    ch_diff = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))
    white_bg_ratio = float(np.mean(gray > 240))
    dark_bg_ratio = float(np.mean(gray < 15))

    outcome = "pass"
    reason_code = "DOMAIN_HEURISTIC_PASS"
    category = "Brain MRI heuristic pass"
    message = "Passed basic MRI domain heuristics (near-grayscale, non-document background)."

    if ch_diff >= DOMAIN_COLOR_DIFF_REJECT:
        outcome = "reject"
        reason_code = "LIKELY_NON_MRI_COLOR_IMAGE"
        category = "Colour photograph or non-MRI image"
        message = (
            "The uploaded image contains significant colour information and does not appear "
            "to be a standard grayscale brain MRI scan. Please upload a valid brain MRI image."
        )
    elif white_bg_ratio >= DOMAIN_WHITE_BG_REJECT:
        outcome = "reject"
        reason_code = "LIKELY_NON_MRI_DOCUMENT"
        category = "Document, screenshot, or chart"
        message = (
            "The uploaded image has a mostly bright white background typical of a document, "
            "chart, or screenshot rather than a brain MRI scan. Please upload a valid brain MRI image."
        )
    elif ch_diff >= DOMAIN_COLOR_DIFF_WARN:
        outcome = "warning"
        reason_code = "COLOR_TINT_WARNING"
        category = "Tinted image warning"
        message = (
            "The uploaded image has noticeable colour tinting. Standard brain MRI scans are "
            "grayscale; verify this is a valid MRI before relying on analysis."
        )

    return {
        "outcome": outcome,
        "reason_code": reason_code,
        "category": category,
        "message": message,
        "trained_domain_detector_available": False,
        "note": (
            "Multi-stage heuristic check (texture, flatness, colour saturation, white-background ratio). "
            "A dedicated trained binary Brain-MRI vs. Non-MRI classifier is recommended to reliably reject "
            "grayscale photographs and unrelated medical modalities."
        ),
        "rgb_channel_diff_mean": round(ch_diff, 3),
        "white_background_ratio": round(white_bg_ratio, 4),
        "dark_background_ratio": round(dark_bg_ratio, 4),
    }


def validate_mri_image(image: Image.Image) -> ValidationResult:
    """Multi-stage pre-inference MRI validation pipeline (Stages 2–6).
    Stage 1 (file format, size, corruption, decompression bombs) runs in preprocessing/validation.
    """
    stages_passed: list[str] = ["file_integrity"]
    warnings: list[dict[str, str]] = []

    # Stage 2: Dimensions & pixel data
    try:
        width, height = image.size
    except Exception:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="CORRUPTED_OR_UNREADABLE_IMAGE",
            category="Corrupted file",
            message="Unable to read the uploaded image. The file may be corrupted or unsupported. Please upload a valid MRI image.",
            stages_passed=stages_passed,
        )

    if width <= 0 or height <= 0:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="INVALID_DIMENSIONS",
            category="Invalid dimensions",
            message="Unable to read the uploaded image. The file may be corrupted or unsupported. Please upload a valid MRI image.",
            stages_passed=stages_passed,
        )

    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="IMAGE_TOO_SMALL",
            category="Insufficient resolution",
            message=(
                f"Invalid MRI image: resolution ({width}x{height}px) is too small for reliable "
                f"analysis (minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}px). Please upload a valid brain MRI scan."
            ),
            stages_passed=stages_passed,
            metrics={"width": width, "height": height},
        )

    if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="IMAGE_TOO_LARGE",
            category="Invalid dimensions",
            message=f"Invalid MRI image: dimensions ({width}x{height}px) exceed maximum supported resolution ({MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}px).",
            stages_passed=stages_passed,
            metrics={"width": width, "height": height},
        )

    try:
        rgb, gray = _to_rgb_and_gray(image)
    except Exception:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="CORRUPTED_OR_UNREADABLE_IMAGE",
            category="Corrupted file",
            message="Unable to read the uploaded image. The file may be corrupted or unsupported. Please upload a valid MRI image.",
            stages_passed=stages_passed,
        )

    if gray.size == 0 or not np.isfinite(gray).all():
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="INVALID_PIXEL_DATA",
            category="Invalid pixel data",
            message="Invalid MRI image: pixel data is empty or corrupted. Please upload a valid brain MRI scan.",
            stages_passed=stages_passed,
        )
    stages_passed.append("dimensions_and_pixels")

    gray_mean = float(gray.mean())
    gray_std = float(gray.std())
    p1, p99 = [float(x) for x in np.percentile(gray, [1, 99])]
    dyn_range = p99 - p1
    unique_count = int(np.unique(gray).size)
    rgb_ch_diff_mean = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))
    rgb_std_max = float(max(rgb[..., 0].std(), rgb[..., 1].std(), rgb[..., 2].std()))

    dx = float(np.mean(np.abs(np.diff(gray.astype(np.float32), axis=1)))) if width > 1 else 0.0
    dy = float(np.mean(np.abs(np.diff(gray.astype(np.float32), axis=0)))) if height > 1 else 0.0
    adj_diff = 0.5 * (dx + dy)

    small = Image.fromarray(gray, mode="L")
    small.thumbnail((256, 256), Image.Resampling.BILINEAR)
    lap_var = _laplacian_variance(np.asarray(small, dtype=np.uint8))

    metrics: dict[str, Any] = {
        "width": width,
        "height": height,
        "gray_mean": round(gray_mean, 2),
        "gray_std": round(gray_std, 2),
        "p1": round(p1, 2),
        "p99": round(p99, 2),
        "dynamic_range": round(dyn_range, 2),
        "unique_gray_values": unique_count,
        "adj_pixel_diff": round(adj_diff, 2),
        "laplacian_var": round(lap_var, 2),
        "rgb_channel_diff_mean": round(rgb_ch_diff_mean, 2),
    }

    # Stage 3: Blank, single-colour, extreme dark/bright, pure noise
    if (
        unique_count < MIN_UNIQUE_VALUES
        or (gray_std < MIN_GRAY_STD and rgb_std_max < MIN_GRAY_STD)
        or (dyn_range < MIN_DYNAMIC_RANGE_P99_P1 and rgb_std_max < MIN_GRAY_STD)
    ):
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="EMPTY_OR_UNIFORM_IMAGE",
            category="Empty or single-colour image",
            message="The uploaded image appears empty or contains a single colour. Please upload a valid brain MRI scan.",
            stages_passed=stages_passed,
            metrics=metrics,
        )

    if gray_mean < EXTREME_DARK_MEAN and p99 < EXTREME_DARK_P99:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="EXTREMELY_DARK_IMAGE",
            category="Extremely dark image",
            message="Invalid MRI image: the uploaded image is extremely dark with no visible tissue structure. Please upload a valid brain MRI scan.",
            stages_passed=stages_passed,
            metrics=metrics,
        )

    if gray_mean > EXTREME_BRIGHT_MEAN and p1 > EXTREME_BRIGHT_P1:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="EXTREMELY_BRIGHT_IMAGE",
            category="Extremely bright image",
            message="Invalid MRI image: the uploaded image is extremely bright or washed out. Please upload a valid brain MRI scan.",
            stages_passed=stages_passed,
            metrics=metrics,
        )

    if adj_diff >= NOISE_ADJ_DIFF_MIN and gray_std >= NOISE_STD_MIN and unique_count >= NOISE_UNIQUE_MIN:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code="EXCESSIVE_NOISE_IMAGE",
            category="Random noise image",
            message="Invalid MRI image: the uploaded image appears to contain random noise rather than anatomical MRI structure.",
            stages_passed=stages_passed,
            metrics=metrics,
        )
    stages_passed.append("blank_and_uniform")

    # Stage 4: Drawing, geometric shape, sketch, cartoon, gradient, chart detection
    # Run domain check FIRST for obvious vivid color photos so they get the clearest reason_code!
    domain = check_mri_domain(rgb, gray)
    if domain["outcome"] == "reject":
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code=domain["reason_code"],
            category=domain["category"],
            message=domain["message"],
            stages_passed=stages_passed,
            metrics=metrics,
            domain_check=domain,
        )

    graphic = check_drawing_or_graphic(gray)
    metrics["graphic_check"] = graphic["stats"]
    if graphic["is_graphic"]:
        return ValidationResult(
            is_valid=False,
            status="VALIDATION_FAILED",
            reason_code=graphic["reason_code"],
            category=graphic["category"],
            message=graphic["message"],
            stages_passed=stages_passed,
            metrics=metrics,
            domain_check=domain,
        )
    stages_passed.append("drawing_and_graphic")

    # Stage 5: Remaining domain warnings
    if domain["outcome"] == "warning":
        warnings.append({"code": domain["reason_code"], "message": domain["message"]})
    stages_passed.append("mri_domain_heuristic")

    # Stage 6: Image quality warnings (non-blocking for valid low-contrast / slightly soft MRIs)
    if dyn_range < LOW_CONTRAST_RANGE or gray_std < LOW_CONTRAST_STD:
        warnings.append(
            {
                "code": "LOW_CONTRAST_IMAGE",
                "message": "The uploaded image has low contrast. Results may be less reliable; consider uploading a clearer MRI scan.",
            }
        )

    if lap_var < LOW_BLUR_LAPLACIAN_VAR:
        warnings.append(
            {
                "code": "EXTREMELY_BLURRY_IMAGE",
                "message": "The uploaded image appears blurry. Results may be less reliable; consider uploading a sharper MRI scan.",
            }
        )
    stages_passed.append("image_quality")

    status = "VALIDATION_WARNING" if warnings else "VALIDATION_PASSED"
    msg = (
        "Image passed required checks with quality warnings."
        if warnings
        else "Valid brain MRI image checks passed."
    )
    return ValidationResult(
        is_valid=True,
        status=status,
        reason_code="OK_WITH_WARNINGS" if warnings else "VALID_MRI",
        category="Passed validation",
        message=msg,
        stages_passed=stages_passed,
        warnings=warnings,
        metrics=metrics,
        domain_check=domain,
    )
