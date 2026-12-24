from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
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


def _make_mri_jpeg() -> bytes:
    rng = np.random.default_rng(19)
    arr = np.zeros((160, 160), dtype=np.float32)
    yy, xx = np.ogrid[:160, :160]
    mask = ((yy - 80.0) / 60.0) ** 2 + ((xx - 80.0) / 48.0) ** 2 <= 1.0
    arr[mask] = np.clip(
        115.0 + 35.0 * np.sin(xx / 5.5) * np.cos(yy / 6.0) + rng.normal(0.0, 14.0, arr.shape),
        20,
        235,
    )[mask]
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def notif_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
            "epoch": 1,
        },
        ckpt_path,
    )
    monkeypatch.setattr(settings, "model_path", str(ckpt_path))
    inference_service.reload()
    with TestClient(app) as client:
        yield client


def test_notifications_lifecycle_and_strict_isolation(notif_client: TestClient):
    # Unauthenticated blocked
    assert notif_client.get("/api/notifications").status_code == 401
    assert notif_client.get("/api/notifications/unread-count").status_code == 401

    doc1 = notif_client.post(
        "/api/auth/register",
        json={"name": "Dr. One", "email": "d1@clinic.org", "password": "secret123", "role": "doctor"},
    ).json()
    doc2 = notif_client.post(
        "/api/auth/register",
        json={"name": "Dr. Two", "email": "d2@clinic.org", "password": "secret123", "role": "doctor"},
    ).json()
    pat1 = notif_client.post(
        "/api/auth/register",
        json={"name": "Patient One", "email": "p1@example.com", "password": "secret123", "role": "patient"},
    ).json()
    pat2 = notif_client.post(
        "/api/auth/register",
        json={"name": "Patient Two", "email": "p2@example.com", "password": "secret123", "role": "patient"},
    ).json()

    d1_h = {"Authorization": f"Bearer {doc1['token']}"}
    d2_h = {"Authorization": f"Bearer {doc2['token']}"}
    p1_h = {"Authorization": f"Bearer {pat1['token']}"}
    p2_h = {"Authorization": f"Bearer {pat2['token']}"}

    # Empty state check
    assert notif_client.get("/api/notifications", headers=d1_h).json() == []
    assert notif_client.get("/api/notifications/unread-count", headers=d1_h).json()["unread_count"] == 0

    # Doctor 1 registers Patient 1 -> Doc 1 gets notification; Doc 2 gets NONE
    pat = notif_client.post(
        "/api/doctor/patients",
        json={"full_name": "Patient One", "date_of_birth": "1992-01-15"},
        headers=d1_h,
    ).json()
    assert notif_client.get("/api/notifications/unread-count", headers=d1_h).json()["unread_count"] == 1
    assert notif_client.get("/api/notifications/unread-count", headers=d2_h).json()["unread_count"] == 0

    # Patient 1 links account -> both Doc 1 and Patient 1 notified; others NOT notified
    code = notif_client.post(f"/api/patients/{pat['patient_id']}/invite", headers=d1_h).json()["link_code"]
    assert notif_client.post("/api/patients/link-account", json={"link_code": code}, headers=p1_h).status_code == 200
    assert notif_client.get("/api/notifications/unread-count", headers=d1_h).json()["unread_count"] == 2
    assert notif_client.get("/api/notifications/unread-count", headers=p1_h).json()["unread_count"] == 1
    assert notif_client.get("/api/notifications/unread-count", headers=p2_h).json()["unread_count"] == 0

    # Doctor 1 uploads & analyzes MRI -> Doc 1 gets report_ready + review_pending; Patient 1 gets report_ready
    up = notif_client.post("/api/upload", files={"file": ("scan.jpg", _make_mri_jpeg(), "image/jpeg")}, headers=d1_h)
    assert up.status_code == 201
    an = notif_client.post(
        "/api/analyze",
        json={"upload_id": up.json()["upload_id"], "patient_id": pat["patient_id"]},
        headers=d1_h,
    )
    assert an.status_code == 200
    scan_id = an.json()["scan_id"]

    d1_notifs = notif_client.get("/api/notifications", headers=d1_h).json()
    p1_notifs = notif_client.get("/api/notifications", headers=p1_h).json()
    assert len(d1_notifs) == 4  # registered + linked + report_ready + review_pending
    assert len(p1_notifs) == 2  # linked + report_ready
    assert notif_client.get("/api/notifications", headers=d2_h).json() == []
    assert notif_client.get("/api/notifications", headers=p2_h).json() == []

    # Privacy: patient notification never exposes disease class labels
    for n in p1_notifs:
        low = (n["title"] + " " + n["message"]).lower()
        for label in ("glioma", "meningioma", "pituitary"):
            assert label not in low

    # Doctor updates clinical review -> Patient 1 receives report_reviewed notification
    rev = notif_client.post(
        f"/api/scans/{scan_id}/review",
        json={"status": "Reviewed", "comments": "Looks clear."},
        headers=d1_h,
    )
    assert rev.status_code == 200
    assert notif_client.get("/api/notifications/unread-count", headers=p1_h).json()["unread_count"] == 3

    # Security: Doctor 2 and Patient 2 cannot mark read or delete Doctor 1's notification
    target_id = d1_notifs[0]["id"]
    assert notif_client.patch(f"/api/notifications/{target_id}/read", headers=d2_h).status_code == 404
    assert notif_client.patch(f"/api/notifications/{target_id}/read", headers=p1_h).status_code == 404
    assert notif_client.delete(f"/api/notifications/{target_id}", headers=p2_h).status_code == 404

    # Mark single read + unread count accuracy
    r = notif_client.patch(f"/api/notifications/{target_id}/read", headers=d1_h)
    assert r.status_code == 200 and r.json()["is_read"] is True
    assert notif_client.get("/api/notifications/unread-count", headers=d1_h).json()["unread_count"] == 3

    # Mark all read + delete
    ra = notif_client.patch("/api/notifications/read-all", headers=d1_h)
    assert ra.status_code == 200 and ra.json()["unread_count"] == 0
    assert notif_client.delete(f"/api/notifications/{target_id}", headers=d1_h).status_code == 200
    assert len(notif_client.get("/api/notifications", headers=d1_h).json()) == 3
