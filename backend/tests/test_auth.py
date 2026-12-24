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


def make_jpeg() -> bytes:
    import numpy as np
    rng = np.random.default_rng(7)
    arr = np.zeros((160, 160), dtype=np.float32)
    yy, xx = np.ogrid[:160, :160]
    mask = ((yy - 80.0) / 60.0) ** 2 + ((xx - 80.0) / 48.0) ** 2 <= 1.0
    arr[mask] = np.clip(115.0 + 35.0 * np.sin(xx / 5.5) * np.cos(yy / 6.0) + rng.normal(0.0, 14.0, arr.shape), 20, 235)[mask]
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def auth_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "hog_svm_model_path", str(tmp_path / "missing.joblib"))
    monkeypatch.setattr(settings, "low_confidence_threshold", 0.0)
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
        },
        ckpt_path,
    )
    monkeypatch.setattr(settings, "model_path", str(ckpt_path))
    inference_service.reload()
    with TestClient(app) as client:
        yield client


def test_doctor_and_patient_auth_flow(auth_client: TestClient):
    # Register doctor
    doc_reg = auth_client.post(
        "/api/auth/register",
        json={
            "name": "Dr. Maya Rao",
            "email": "maya@hospital.org",
            "password": "password123",
            "role": "doctor",
            "specialty": "Neuroradiology",
            "license_id": "MED-991",
        },
    )
    assert doc_reg.status_code == 201
    doc_data = doc_reg.json()
    assert doc_data["user"]["role"] == "doctor"
    assert "password_hash" not in doc_data["user"]
    doc_headers = {"Authorization": f"Bearer {doc_data['token']}"}

    # Duplicate email rejected
    dup = auth_client.post(
        "/api/auth/register",
        json={"name": "Dup", "email": "maya@hospital.org", "password": "password123", "role": "doctor"},
    )
    assert dup.status_code == 409

    # Wrong role on login rejected cleanly
    wrong_role = auth_client.post(
        "/api/auth/login",
        json={"email": "maya@hospital.org", "password": "password123", "role": "patient"},
    )
    assert wrong_role.status_code == 401

    # Register patient 1 & patient 2
    p1 = auth_client.post(
        "/api/auth/register",
        json={"name": "Alice", "email": "alice@example.com", "password": "password123", "role": "patient", "phone": "555-0101"},
    ).json()
    p2 = auth_client.post(
        "/api/auth/register",
        json={"name": "Bob", "email": "bob@example.com", "password": "password123", "role": "patient"},
    ).json()
    p1_headers = {"Authorization": f"Bearer {p1['token']}"}
    p2_headers = {"Authorization": f"Bearer {p2['token']}"}

    # /me check
    assert auth_client.get("/api/auth/me", headers=doc_headers).json()["email"] == "maya@hospital.org"
    assert auth_client.get("/api/auth/me").status_code == 401

    # Doctor registers Patient 1 and links Patient 1's login account securely
    pat_rec = auth_client.post(
        "/api/doctor/patients",
        json={"full_name": "Alice", "date_of_birth": "1995-04-12"},
        headers=doc_headers,
    ).json()
    code = auth_client.post(f"/api/patients/{pat_rec['patient_id']}/invite", headers=doc_headers).json()["link_code"]
    assert auth_client.post("/api/patients/link-account", json={"link_code": code}, headers=p1_headers).status_code == 200

    # Patient 1 uploads & analyzes a scan
    up = auth_client.post("/api/upload", files={"file": ("p1.jpg", make_jpeg(), "image/jpeg")}, headers=p1_headers)
    assert up.status_code == 201
    res = auth_client.post("/api/analyze", json={"upload_id": up.json()["upload_id"]}, headers=p1_headers)
    assert res.status_code == 200
    scan_id = res.json()["id"]
    assert res.json()["owner_user_id"] == p1["user"]["id"]
    assert res.json()["patient_summary"]

    # Patient 1 sees own scan; Patient 2 cannot see it; linked Doctor sees it
    assert len(auth_client.get("/api/history", headers=p1_headers).json()) == 1
    assert len(auth_client.get("/api/history", headers=p2_headers).json()) == 0
    assert auth_client.get(f"/api/results/{scan_id}", headers=p2_headers).status_code == 403
    assert len(auth_client.get("/api/history", headers=doc_headers).json()) == 1
    assert auth_client.get(f"/api/results/{scan_id}", headers=doc_headers).status_code == 200

    # Logout invalidates session token
    assert auth_client.post("/api/auth/logout", headers=p1_headers).status_code == 200
    assert auth_client.get("/api/auth/me", headers=p1_headers).status_code == 401
