from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.training.model import build_model
from app.config import settings
from app.main import app
from app.services.inference import inference_service


def make_test_jpeg_bytes(size=(128, 128), color=(90, 90, 90)) -> bytes:
    import numpy as np
    rng = np.random.default_rng(7)
    arr = np.zeros((size[1], size[0]), dtype=np.float32)
    yy, xx = np.ogrid[: size[1], : size[0]]
    cy, cx = size[1] / 2.0, size[0] / 2.0
    mask = ((yy - cy) / (size[1] * 0.38)) ** 2 + ((xx - cx) / (size[0] * 0.30)) ** 2 <= 1.0
    arr[mask] = np.clip(115.0 + 35.0 * np.sin(xx / 5.5) * np.cos(yy / 6.0) + rng.normal(0.0, 14.0, arr.shape), 20, 235)[mask]
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "model_path", str(tmp_path / "missing_model.pt"))
    monkeypatch.setattr(settings, "hog_svm_model_path", str(tmp_path / "missing_svm.joblib"))
    monkeypatch.setattr(settings, "evaluation_path", str(tmp_path / "missing_eval.json"))
    inference_service.reload()
    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"name": "Test Doctor", "email": "td@clinic.org", "password": "password123", "role": "doctor"},
        )
        headers = {"Authorization": f"Bearer {reg.json()['token']}"}
        yield client, tmp_path, headers


def test_health_model_not_ready(isolated_env):
    client, _, _ = isolated_env
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_ready"] is False
    assert body["model_status"] == "not_loaded"
    assert body["model_error"]


def test_model_info_without_evaluation(isolated_env):
    client, _, _ = isolated_env
    res = client.get("/api/model-info")
    assert res.status_code == 200
    body = res.json()
    assert body["evaluation_available"] is False
    assert body["evaluation"] is None
    assert body["dataset_info"]["total_images"] == 5712
    assert body["dataset_info"]["has_patient_ids"] is False


def test_upload_rejections(isolated_env):
    client, _, headers = isolated_env

    # Unauthenticated upload rejected
    assert client.post("/api/upload", files={"file": ("a.jpg", make_test_jpeg_bytes(), "image/jpeg")}).status_code == 401

    bad_ext = client.post("/api/upload", files={"file": ("script.exe", b"mz", "application/octet-stream")}, headers=headers)
    assert bad_ext.status_code == 415

    empty = client.post("/api/upload", files={"file": ("empty.jpg", b"", "image/jpeg")}, headers=headers)
    assert empty.status_code == 400

    spoofed = client.post("/api/upload", files={"file": ("fake.jpg", b"not-an-image-payload", "image/jpeg")}, headers=headers)
    assert spoofed.status_code == 400


def test_valid_upload_and_analyze_returns_503_when_model_missing(isolated_env):
    client, _, headers = isolated_env
    up = client.post("/api/upload", files={"file": ("slice_01.jpg", make_test_jpeg_bytes(), "image/jpeg")}, headers=headers)
    assert up.status_code == 201
    upload_id = up.json()["upload_id"]
    assert up.json()["slices_detected"] == 1

    an = client.post("/api/analyze", json={"upload_id": upload_id}, headers=headers)
    assert an.status_code == 503
    assert an.json()["detail"]["code"] == "MODEL_NOT_READY"


def test_end_to_end_real_inference_with_temp_checkpoint(isolated_env, monkeypatch: pytest.MonkeyPatch):
    client, tmp_path, headers = isolated_env

    ckpt_path = tmp_path / "test_resnet18.pt"
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    model = build_model(architecture="resnet18", num_classes=4, pretrained=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": "resnet18",
            "classes": classes,
            "image_size": 224,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "epoch": 1,
        },
        ckpt_path,
    )
    monkeypatch.setattr(settings, "model_path", str(ckpt_path))
    monkeypatch.setattr(settings, "low_confidence_threshold", 0.0)
    assert inference_service.reload() is True

    health = client.get("/api/health").json()
    assert health["model_ready"] is True
    assert health["architecture"] == "resnet18"

    up = client.post("/api/upload", files={"file": ("test_mri.png", make_test_jpeg_bytes((256, 256)), "image/png")}, headers=headers)
    assert up.status_code == 201
    upload_id = up.json()["upload_id"]

    an = client.post("/api/analyze", json={"upload_id": upload_id, "abnormal_threshold": 0.5}, headers=headers)
    assert an.status_code == 200
    result = an.json()
    assert result["id"].startswith("MRI-")
    assert result["slices_analyzed"] == 1
    assert result["overall_prediction"] in classes
    assert pytest.approx(sum(result["overall_probabilities"].values()), abs=1e-3) == 1.0
    assert result["slice_predictions"][0]["preview_data_url"].startswith("data:image/png;base64,")
    assert result["scan_id"] == result["id"]
    assert result["prediction"] == result["overall_prediction"]
    assert result["confidence"] == result["overall_confidence"]
    assert result["model_version"]
    assert result["visualization_available"] is True
    assert result["visualization_type"] == "gradcam"
    assert result["original_image"].startswith("data:image/png;base64,")
    assert result["heatmap_image"].startswith("data:image/png;base64,")
    assert result["overlay_image"].startswith("data:image/png;base64,")
    assert result["model_explanation"]
    assert "BRAIN MRI – AI-ASSISTED REVIEW" in result["review_summary"]
    assert result["id"] in result["review_summary"]

    # Temp upload should be cleaned up automatically
    assert list((tmp_path / "data" / "uploads").glob("*")) == []

    # History & result retrieval require auth
    assert client.get("/api/history").status_code == 401
    assert client.get(f"/api/results/{result['id']}").status_code == 401

    hist = client.get("/api/history", headers=headers)
    assert hist.status_code == 200
    assert len(hist.json()) == 1
    assert hist.json()[0]["id"] == result["id"]

    fetched = client.get(f"/api/results/{result['id']}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["id"] == result["id"]

    missing = client.get("/api/results/MRI-DOESNOTEXIST", headers=headers)
    assert missing.status_code == 404

    deleted = client.delete(f"/api/history/{result['id']}", headers=headers)
    assert deleted.status_code == 200
    assert client.get("/api/history", headers=headers).json() == []
