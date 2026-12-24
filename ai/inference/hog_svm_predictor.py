from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageOps


def _to_grayscale_uint8(image: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(image)
    if img.mode in ("I;16", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = np.percentile(arr, [1, 99])
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            return np.zeros(arr.shape, dtype=np.uint8)
        return (np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.asarray(img.convert("L"), dtype=np.uint8)


def crop_brain_roi(gray: np.ndarray, pad: int = 8) -> np.ndarray:
    """Crop near-black background margins around the brain MRI slice using Otsu contour."""
    import cv2

    if gray.size == 0:
        return gray
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if int(thresh.sum()) == 0:
        _, thresh = cv2.threshold(blur, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w < 16 or h < 16:
        return gray
    return gray[
        max(0, y - pad) : min(gray.shape[0], y + h + pad),
        max(0, x - pad) : min(gray.shape[1], x + w + pad),
    ]


def letterbox_resize(gray: np.ndarray, size: int = 128) -> np.ndarray:
    """Resize preserving aspect ratio with zero-padding to size x size."""
    import cv2

    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.uint8)
    scale = min(size / float(w), size / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size), dtype=np.uint8)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def enhance_mri(gray: np.ndarray) -> np.ndarray:
    """3x3 Gaussian blur + CLAHE contrast enhancement."""
    import cv2

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(blurred)


def extract_hog_features(enhanced: np.ndarray, nbins: int = 9, cell: int = 8) -> np.ndarray:
    """Pure-NumPy row-major Dalal-Triggs HOG (128x128 -> 8,100 features, L2-Hys)."""
    f = enhanced.astype(np.float32)
    gx = np.zeros_like(f)
    gy = np.zeros_like(f)
    gx[:, 1:-1] = f[:, 2:] - f[:, :-2]
    gy[1:-1, :] = f[2:, :] - f[:-2, :]

    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    bin_idx = np.floor(ang / (180.0 / nbins)).astype(np.int32) % nbins

    ny, nx = enhanced.shape[0] // cell, enhanced.shape[1] // cell
    hists = np.zeros((ny, nx, nbins), dtype=np.float32)
    for cy in range(ny):
        y0, y1 = cy * cell, (cy + 1) * cell
        for cx in range(nx):
            x0, x1 = cx * cell, (cx + 1) * cell
            np.add.at(hists[cy, cx], bin_idx[y0:y1, x0:x1], mag[y0:y1, x0:x1])

    out: list[np.ndarray] = []
    eps_sq = 1e-12
    for by in range(ny - 1):
        for bx in range(nx - 1):
            v = hists[by : by + 2, bx : bx + 2].reshape(-1)
            v = v / np.sqrt(float(np.sum(v * v)) + eps_sq)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt(float(np.sum(v * v)) + eps_sq)
            out.append(v)
    return np.concatenate(out).astype(np.float32)


def preprocess_mri_stages(image: Image.Image, img_size: int = 128) -> dict[str, np.ndarray]:
    gray = _to_grayscale_uint8(image)
    roi = crop_brain_roi(gray, pad=8)
    resized = letterbox_resize(roi, img_size)
    enhanced = enhance_mri(resized)
    return {"gray": gray, "roi": roi, "resized": resized, "enhanced": enhanced}


class HogPcaSvmPredictor:
    """Loads and runs the trained HOG (8100) + StandardScaler + PCA (300) + RBF-SVM model."""

    def __init__(self, artifact_path: str | Path):
        self.artifact_path = Path(artifact_path)
        self.ready: bool = False
        self.error: str | None = None
        self.architecture: str = "hog_pca_svm"
        self.model_name: str = "hog8100_pca300_rbf_c5_robustaug"
        self.classes: list[str] = ["glioma", "meningioma", "notumor", "pituitary"]
        self.class_display_names: dict[str, str] = {}
        self.img_size: int = 128
        self.conf_threshold: float = 0.70
        self.margin_threshold: float = 0.20
        self.metadata: dict[str, Any] = {}
        self.pipeline = None
        self.load()

    def load(self) -> bool:
        if not self.artifact_path.exists():
            self.ready = False
            self.pipeline = None
            self.error = f"HOG+PCA+SVM model artifact not found at '{self.artifact_path}'."
            return False
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.ready = False
            self.pipeline = None
            self.error = "OpenCV ('opencv-python-headless') is required for HOG+PCA+SVM inference."
            return False

        try:
            artifact = joblib.load(self.artifact_path)
            self.pipeline = artifact["pipeline"]
            self.model_name = str(artifact.get("selected_model_name", self.model_name))
            self.classes = list(artifact.get("class_order", self.classes))
            self.class_display_names = dict(artifact.get("class_display_names", {}))
            self.img_size = int(artifact.get("img_size", 128))
            unc = artifact.get("uncertainty_thresholds", {}) or {}
            self.conf_threshold = float(unc.get("conf_threshold", 0.70))
            self.margin_threshold = float(unc.get("margin_threshold", 0.20))
            self.metadata = {
                "selected_model_name": self.model_name,
                "train_sample_count_raw": artifact.get("train_sample_count_raw"),
                "train_sample_count_fitted": artifact.get("train_sample_count_fitted"),
                "feature_dim": artifact.get("feature_dim"),
                "pca_explained_variance_sum": artifact.get("pca_explained_variance_sum"),
                "uncertainty_thresholds": unc,
                "trained_at_utc": artifact.get("trained_at_utc"),
                "sklearn_version": artifact.get("sklearn_version"),
            }
            self.ready = True
            self.error = None
            return True
        except Exception as exc:
            self.ready = False
            self.pipeline = None
            self.error = f"Failed to load HOG+PCA+SVM model: {exc}"
            return False

    def predict_images(
        self,
        images: list[Image.Image],
        abnormal_threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        if not self.ready or self.pipeline is None:
            raise RuntimeError(self.error or "HOG+PCA+SVM model is not ready.")

        feats = np.vstack(
            [extract_hog_features(preprocess_mri_stages(img, self.img_size)["enhanced"]) for img in images]
        )
        probs = self.pipeline.predict_proba(feats)
        normal_idx = self.classes.index("notumor") if "notumor" in self.classes else None

        results: list[dict[str, Any]] = []
        for idx, row in enumerate(probs):
            sorted_p = np.sort(row)
            pred_idx = int(np.argmax(row))
            pred_class = self.classes[pred_idx]
            confidence = float(row[pred_idx])
            margin = float(sorted_p[-1] - sorted_p[-2]) if len(sorted_p) >= 2 else confidence
            is_uncertain = (confidence < self.conf_threshold) or (margin < self.margin_threshold)
            prob_map = {cls: round(float(row[i]), 6) for i, cls in enumerate(self.classes)}
            abnormal_prob = round(1.0 - float(row[normal_idx]), 6) if normal_idx is not None else None
            flagged = (
                (pred_class != "notumor" and abnormal_prob is not None and abnormal_prob >= abnormal_threshold)
                if normal_idx is not None
                else False
            )
            results.append(
                {
                    "slice_index": idx,
                    "predicted_class": pred_class,
                    "confidence": round(confidence, 6),
                    "probabilities": prob_map,
                    "abnormal_probability": abnormal_prob,
                    "flagged": bool(flagged),
                    "prediction_margin": round(margin, 6),
                    "is_uncertain": bool(is_uncertain),
                    "confidence_tier": (
                        "Uncertain — review carefully" if is_uncertain else "Confident"
                    ),
                }
            )
        return results
