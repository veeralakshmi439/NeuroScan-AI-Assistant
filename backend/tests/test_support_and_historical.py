from __future__ import annotations

import io
import sys
from pathlib import Path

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

from ai.training.model import build_model
from app.config import settings
from app.main import app
from app.services.inference import inference_service


def _make_mri_jpeg() -> bytes:
    rng = np.random.default_rng(23)
    arr = np.zeros((160, 160), dtype=np.float32)
    yy, xx = np.ogrid[:160, :160]
    mask = ((yy - 80.0) / 60.0) ** 2 + ((xx - 80.0) / 48.0) ** 2 <= 1.0
    arr[mask] = np.clip(
        118.0 + 34.0 * np.sin(xx / 5.5) * np.cos(yy / 6.0) + rng.normal(0.0, 14.0, arr.shape),
        20,
        235,
    )[mask]
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


def _make_circle_png() -> bytes:
    im = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(im).ellipse((40, 40, 160, 160), fill=135)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def sh_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "hog_svm_model_path", str(tmp_path / "missing.joblib"))
    monkeypatch.setattr(settings, "low_confidence_threshold", 0.0)
    ckpt_path = tmp_path / "temp_resnet18.pt"
    torch.manual_seed(1)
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


def test_support_requests_and_privacy(sh_client: TestClient):
    assert sh_client.get("/api/support").status_code == 401
    p1 = sh_client.post(
        "/api/auth/register",
        json={"name": "Pat One", "email": "p1@sup.org", "password": "secret123", "role": "patient"},
    ).json()
    p2 = sh_client.post(
        "/api/auth/register",
        json={"name": "Pat Two", "email": "p2@sup.org", "password": "secret123", "role": "patient"},
    ).json()
    p1_h = {"Authorization": f"Bearer {p1['token']}"}
    p2_h = {"Authorization": f"Bearer {p2['token']}"}

    r = sh_client.post(
        "/api/support",
        data={
            "subject": "Upload issue",
            "category": "MRI upload problem",
            "description": "Testing support request submission with attachment.",
        },
        files={"attachment": ("note.txt", b"sample log note", "text/plain")},
        headers=p1_h,
    )
    assert r.status_code == 201
    req = r.json()
    assert req["status"] == "Submitted"
    assert req["has_attachment"] is True

    # Owner can view & download; other user cannot
    assert len(sh_client.get("/api/support", headers=p1_h).json()) == 1
    assert sh_client.get(f"/api/support/{req['id']}/attachment", headers=p1_h).status_code == 200
    assert sh_client.get("/api/support", headers=p2_h).json() == []
    assert sh_client.get(f"/api/support/{req['id']}/attachment", headers=p2_h).status_code == 404


def test_historical_scans_isolation_and_explicit_analysis(sh_client: TestClient):
    d1 = sh_client.post("/api/auth/register", json={"name": "Dr A", "email": "da@h.org", "password": "secret123", "role": "doctor"}).json()
    d2 = sh_client.post("/api/auth/register", json={"name": "Dr B", "email": "db@h.org", "password": "secret123", "role": "doctor"}).json()
    p1 = sh_client.post("/api/auth/register", json={"name": "Alice", "email": "a@h.org", "password": "secret123", "role": "patient"}).json()
    p2 = sh_client.post("/api/auth/register", json={"name": "Bob", "email": "b@h.org", "password": "secret123", "role": "patient"}).json()

    d1_h = {"Authorization": f"Bearer {d1['token']}"}
    d2_h = {"Authorization": f"Bearer {d2['token']}"}
    p1_h = {"Authorization": f"Bearer {p1['token']}"}
    p2_h = {"Authorization": f"Bearer {p2['token']}"}

    # Doctors cannot upload patient historical scans directly
    bad = sh_client.post(
        "/api/historical-scans",
        files={"file": ("old.jpg", _make_mri_jpeg(), "image/jpeg")},
        headers=d1_h,
    )
    assert bad.status_code == 403

    # Patient A uploads previous hospital scan BEFORE linking -> NOT automatically classified!
    up = sh_client.post(
        "/api/historical-scans",
        data={
            "original_scan_date": "2024-03-10",
            "previous_hospital_name": "Metro Diagnostics",
            "scan_modality": "MRI",
            "scan_sequence": "Axial T2",
            "patient_notes": "Prior routine scan",
        },
        files={
            "file": ("old_mri.jpg", _make_mri_jpeg(), "image/jpeg"),
            "previous_report": ("old_report.txt", b"Prior hospital report text.", "text/plain"),
        },
        headers=p1_h,
    )
    assert up.status_code == 201
    hist = up.json()
    hid = hist["historical_id"]
    assert hist["record_type"] == "Historical / Previous Hospital Scan"
    assert hist["linked_analysis_scan_id"] is None
    assert hist["has_previous_report"] is True
    assert sh_client.get("/api/history", headers=p1_h).json() == []  # NO automatic AI result!

    # Patient B cannot access Patient A's historical scan, image, or report
    assert sh_client.get("/api/historical-scans", headers=p2_h).json() == []
    assert sh_client.get(f"/api/historical-scans/{hid}/image", headers=p2_h).status_code == 403
    assert sh_client.get(f"/api/historical-scans/{hid}/report", headers=p2_h).status_code == 403
    assert sh_client.delete(f"/api/historical-scans/{hid}", headers=p2_h).status_code == 404

    # Link Patient A to Doctor A -> Doctor A sees it; Doctor B does NOT!
    pat = sh_client.post(
        "/api/doctor/patients",
        json={"full_name": "Alice", "date_of_birth": "1991-02-12"},
        headers=d1_h,
    ).json()
    code = sh_client.post(f"/api/patients/{pat['patient_id']}/invite", headers=d1_h).json()["link_code"]
    assert sh_client.post("/api/patients/link-account", json={"link_code": code}, headers=p1_h).status_code == 200

    assert len(sh_client.get(f"/api/historical-scans?patient_id={pat['patient_id']}", headers=d1_h).json()) == 1
    assert sh_client.get(f"/api/historical-scans/{hid}/image", headers=d1_h).status_code == 200
    assert sh_client.get(f"/api/historical-scans/{hid}/report", headers=d1_h).status_code == 200
    assert sh_client.get(f"/api/historical-scans?patient_id={pat['patient_id']}", headers=d2_h).status_code == 403
    assert sh_client.get(f"/api/historical-scans/{hid}/image", headers=d2_h).status_code == 403

    # Explicit analysis of valid historical scan works & links HIS-AI-* ID
    an = sh_client.post(f"/api/historical-scans/{hid}/analyze", headers=d1_h)
    assert an.status_code == 200
    assert an.json()["scan_id"].startswith("HIS-AI-")
    assert "Historical / Previous Hospital Scan" in an.json()["scan_type"]

    # Drawing uploaded as historical scan is rejected cleanly when explicit analysis is triggered!
    bad_up = sh_client.post(
        "/api/historical-scans",
        files={"file": ("circle.png", _make_circle_png(), "image/png")},
        headers=p1_h,
    )
    assert bad_up.status_code == 201
    bad_hid = bad_up.json()["historical_id"]
    bad_an = sh_client.post(f"/api/historical-scans/{bad_hid}/analyze", headers=p1_h)
    assert bad_an.status_code == 422
    assert bad_an.json()["validation"]["reason_code"] == "NON_MRI_GRAPHIC"

    # Delete historical scan
    assert sh_client.delete(f"/api/historical-scans/{bad_hid}", headers=p1_h).status_code == 200
