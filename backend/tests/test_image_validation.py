from __future__ import annotations

import io
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.image_validation import validate_mri_image
from ai.training.model import build_model
from app.config import settings
from app.main import app
from app.services.inference import inference_service


def _img_bytes(pil_img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return buf.getvalue()


def make_grey_circle_on_black(size: tuple[int, int] = (256, 256)) -> Image.Image:
    """Exact reproduction of a black background + single flat grey circle graphic."""
    img = Image.new("L", size, color=0)
    d = ImageDraw.Draw(img)
    w, h = size
    d.ellipse((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)), fill=135)
    return img.convert("RGB")


def make_textured_mri_phantom(size: tuple[int, int] = (256, 256), bg: int = 0) -> Image.Image:
    """DEMO/TEST synthetic textured brain MRI-like phantom (strictly for unit tests)."""
    rng = np.random.default_rng(7)
    arr = np.full((size[1], size[0]), bg, dtype=np.float32)
    yy, xx = np.ogrid[: size[1], : size[0]]
    cy, cx = size[1] / 2.0, size[0] / 2.0
    ry, rx = size[1] * 0.38, size[0] * 0.30
    mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    # Smooth sulci-like sinusoidal folds + realistic soft-tissue texture variance
    folds = 35.0 * np.sin(xx / 5.5) * np.cos(yy / 6.0) + 22.0 * np.sin((xx + yy) / 8.0)
    tissue = 115.0 + folds + rng.normal(0.0, 14.0, size=arr.shape)
    arr[mask] = np.clip(tissue[mask], 20, 235)
    return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")


@pytest.fixture()
def val_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "hog_svm_model_path", str(tmp_path / "missing.joblib"))
    ckpt_path = tmp_path / "temp_resnet18.pt"
    model = build_model("resnet18", num_classes=4, pretrained=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": "resnet18",
            "classes": ["glioma", "meningioma", "notumor", "pituitary"],
            "image_size": 224,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "epoch": 1,
        },
        ckpt_path,
    )
    monkeypatch.setattr(settings, "model_path", str(ckpt_path))
    inference_service.reload()
    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"name": "Dr. QA", "email": "qa@clinic.org", "password": "password123", "role": "doctor"},
        )
        headers = {"Authorization": f"Bearer {reg.json()['token']}"}
        yield client, tmp_path, headers


def test_drawings_graphics_and_all_invalid_categories_rejected():
    # 1. Exact attached case: black background + flat grey circle
    c_res = validate_mri_image(make_grey_circle_on_black())
    assert c_res.is_valid is False
    assert c_res.reason_code == "NON_MRI_GRAPHIC"
    assert c_res.category == "Drawing or geometric graphic"

    # 2. Black / 3. White / 4. Uniform grey / Single colour
    assert validate_mri_image(Image.new("RGB", (256, 256), (0, 0, 0))).reason_code == "EMPTY_OR_UNIFORM_IMAGE"
    assert validate_mri_image(Image.new("RGB", (256, 256), (255, 255, 255))).reason_code == "EMPTY_OR_UNIFORM_IMAGE"
    assert validate_mri_image(Image.new("RGB", (256, 256), (128, 128, 128))).reason_code == "EMPTY_OR_UNIFORM_IMAGE"
    assert validate_mri_image(Image.new("RGB", (256, 256), (220, 40, 40))).reason_code == "EMPTY_OR_UNIFORM_IMAGE"

    # 5. Square drawing
    sq = Image.new("L", (256, 256), 0)
    ImageDraw.Draw(sq).rectangle((50, 50, 206, 206), fill=150)
    assert validate_mri_image(sq.convert("RGB")).reason_code == "NON_MRI_GRAPHIC"

    # 6. Triangle drawing
    tri = Image.new("L", (256, 256), 0)
    ImageDraw.Draw(tri).polygon([(128, 30), (40, 220), (216, 220)], fill=140)
    assert validate_mri_image(tri.convert("RGB")).reason_code == "NON_MRI_GRAPHIC"

    # 7. Hand-drawn sketch (sparse strokes on black or white)
    sketch = Image.new("L", (256, 256), 0)
    sd = ImageDraw.Draw(sketch)
    sd.line([(30, 40), (120, 100), (200, 60), (210, 200)], fill=210, width=3)
    sd.arc((60, 60, 190, 190), 0, 270, fill=180, width=2)
    assert validate_mri_image(sketch.convert("RGB")).is_valid is False

    # 8. Artificial smooth gradient
    grad = np.tile(np.linspace(20, 220, 256, dtype=np.uint8), (256, 1))
    assert validate_mri_image(Image.fromarray(grad, mode="L").convert("RGB")).reason_code == "NON_MRI_GRAPHIC"

    # 9. Cartoon / multi-shape flat illustration (grayscale!)
    cartoon = Image.new("L", (256, 256), 240)
    cd = ImageDraw.Draw(cartoon)
    cd.ellipse((50, 40, 206, 210), fill=190, outline=40, width=5)
    cd.ellipse((90, 95, 115, 120), fill=50)
    cd.ellipse((145, 95, 170, 120), fill=50)
    cd.arc((95, 130, 165, 180), 0, 180, fill=35, width=4)
    assert validate_mri_image(cartoon.convert("RGB")).is_valid is False

    # 10 & 11. Colour photograph / landscape
    photo = Image.new("RGB", (256, 256), (40, 145, 235))
    pd = ImageDraw.Draw(photo)
    pd.rectangle((0, 150, 256, 256), fill=(45, 175, 65))
    pd.ellipse((35, 30, 105, 100), fill=(255, 220, 45))
    assert validate_mri_image(photo).reason_code == "LIKELY_NON_MRI_COLOR_IMAGE"

    # 12. Document screenshot / 13. Chart or graph
    doc = Image.new("L", (256, 256), 255)
    dd = ImageDraw.Draw(doc)
    for i, y in enumerate(range(20, 200, 18)):
        dd.rectangle((20, y, 220, y + 4), fill=15 + i * 8)
    assert validate_mri_image(doc.convert("RGB")).is_valid is False

    chart = Image.new("L", (256, 256), 250)
    chd = ImageDraw.Draw(chart)
    chd.line([(30, 220), (230, 220)], fill=20, width=3)
    chd.line([(30, 30), (30, 220)], fill=20, width=3)
    for i, h_bar in enumerate([80, 140, 110, 170]):
        x0 = 50 + i * 42
        chd.rectangle((x0, 220 - h_bar, x0 + 28, 220), fill=70 + i * 25)
    assert validate_mri_image(chart.convert("RGB")).is_valid is False

    # Pure random noise rejected
    rng = np.random.default_rng(42)
    noise = Image.fromarray(rng.integers(0, 256, size=(256, 256), dtype=np.uint8), mode="L")
    assert validate_mri_image(noise).reason_code == "EXCESSIVE_NOISE_IMAGE"

    # 14 & 15. Valid textured brain MRI phantom with dark background PASSES!
    valid = validate_mri_image(make_textured_mri_phantom((256, 256), bg=0))
    assert valid.is_valid is True
    assert valid.domain_check["trained_domain_detector_available"] is False


def test_real_mri_dataset_acceptance():
    """Verify real Brain MRI scans from all 4 classes are NOT falsely rejected as graphics."""
    ds_root = PROJECT_ROOT / "dataset" / "Mars-Shot-X-Dataset-" / "Training"
    if not ds_root.exists():
        pytest.skip("Dataset not present locally")
    rejected = []
    checked = 0
    for cls in ("glioma", "meningioma", "notumor", "pituitary"):
        files = sorted((ds_root / cls).glob("*.jpg"))[:15]  # 60 real MRIs total
        for p in files:
            with Image.open(p) as im:
                vr = validate_mri_image(im)
            checked += 1
            if not vr.is_valid:
                rejected.append((cls, p.name, vr.reason_code, vr.metrics.get("graphic_check")))
    assert checked > 0
    # Allow inspecting any edge-case rejections explicitly
    assert len(rejected) <= 2, f"Too many real MRIs rejected ({len(rejected)}/{checked}): {rejected[:5]}"


def test_integration_grey_circle_never_reaches_model(val_client):
    client, _, headers = val_client
    with patch.object(inference_service, "predict_with_gradcam") as spy:
        res = client.post(
            "/api/upload",
            files={"file": ("circle.png", _img_bytes(make_grey_circle_on_black()), "image/png")},
            headers=headers,
        )
        assert res.status_code == 422
        body = res.json()
        assert body["success"] is False
        assert body["status"] == "VALIDATION_FAILED"
        assert body["prediction_available"] is False
        assert body["prediction"] is None
        assert body["confidence"] is None
        assert body["gradcam_available"] is False
        assert body["validation"]["reason_code"] == "NON_MRI_GRAPHIC"
        assert body["validation"]["category"] == "Drawing or geometric graphic"

        # Corrupted file rejected too
        assert client.post("/api/upload", files={"file": ("bad.jpg", b"not-a-jpg", "image/jpeg")}, headers=headers).status_code == 400

        # Model & Grad-CAM never called!
        spy.assert_not_called()
        assert client.get("/api/history", headers=headers).json() == []


def test_integration_low_confidence_and_nan_safeguards(val_client):
    client, _, headers = val_client
    valid_bytes = _img_bytes(make_textured_mri_phantom((256, 256), bg=0), "PNG")

    up = client.post("/api/upload", files={"file": ("mri.png", valid_bytes, "image/png")}, headers=headers)
    assert up.status_code == 201
    low_conf_out = [{
        "slice_index": 0,
        "predicted_class": "meningioma",
        "confidence": 0.30,
        "probabilities": {"glioma": 0.25, "meningioma": 0.30, "notumor": 0.25, "pituitary": 0.20},
        "abnormal_probability": 0.75,
        "flagged": True,
        "visualization_available": False,
    }]
    with patch.object(inference_service, "predict_with_gradcam", return_value=low_conf_out):
        an = client.post("/api/analyze", json={"upload_id": up.json()["upload_id"]}, headers=headers)
        assert an.status_code == 200
        assert an.json()["status"] == "LOW_CONFIDENCE"
        assert an.json()["prediction"] is None

    up2 = client.post("/api/upload", files={"file": ("mri2.png", valid_bytes, "image/png")}, headers=headers)
    nan_out = [{
        "slice_index": 0,
        "predicted_class": "glioma",
        "confidence": math.nan,
        "probabilities": {"glioma": math.nan, "meningioma": 0.0, "notumor": 0.0, "pituitary": 0.0},
        "abnormal_probability": 0.0,
        "flagged": False,
    }]
    with patch.object(inference_service, "predict_with_gradcam", return_value=nan_out):
        an2 = client.post("/api/analyze", json={"upload_id": up2.json()["upload_id"]}, headers=headers)
        assert an2.status_code == 500
        assert an2.json()["status"] == "INFERENCE_ERROR"
        assert an2.json()["prediction"] is None
