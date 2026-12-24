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
def pm_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "low_confidence_threshold", 0.0)
    ckpt_path = tmp_path / "temp_resnet18.pt"
    monkeypatch.setattr(settings, "hog_svm_model_path", str(tmp_path / "missing.joblib"))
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
            "epoch": 2,
        },
        ckpt_path,
    )
    monkeypatch.setattr(settings, "model_path", str(ckpt_path))
    inference_service.reload()
    with TestClient(app) as client:
        yield client


def test_complete_doctor_patient_registration_and_mri_workflow(pm_client: TestClient):
    # Setup two doctors + two patients
    doc1 = pm_client.post(
        "/api/auth/register",
        json={"name": "Dr. One", "email": "doc1@hospital.org", "password": "password1", "role": "doctor"},
    ).json()
    doc2 = pm_client.post(
        "/api/auth/register",
        json={"name": "Dr. Two", "email": "doc2@hospital.org", "password": "password2", "role": "doctor"},
    ).json()
    pat1_user = pm_client.post(
        "/api/auth/register",
        json={"name": "Riya Sharma", "email": "riya@example.com", "password": "password1", "role": "patient"},
    ).json()
    pat2_user = pm_client.post(
        "/api/auth/register",
        json={"name": "Other User", "email": "other@example.com", "password": "password2", "role": "patient"},
    ).json()

    d1_h = {"Authorization": f"Bearer {doc1['token']}"}
    d2_h = {"Authorization": f"Bearer {doc2['token']}"}
    p1_h = {"Authorization": f"Bearer {pat1_user['token']}"}
    p2_h = {"Authorization": f"Bearer {pat2_user['token']}"}

    # TEST 1 & 7: Doctor 1 registers two patients (email & phone optional!)
    r1 = pm_client.post(
        "/api/patients",
        json={"full_name": "Riya Sharma", "date_of_birth": "1996-05-10", "gender": "Female"},
        headers=d1_h,
    )
    assert r1.status_code == 201
    pat1 = r1.json()
    assert pat1["patient_id"].startswith("PAT-")
    assert pat1["patient_id"].endswith("-0001")
    assert pat1["age"] is not None

    r2 = pm_client.post(
        "/api/patients",
        json={"full_name": "Karan Mehta", "date_of_birth": "1985-01-20", "contact_number": "555-0199"},
        headers=d1_h,
    )
    assert r2.status_code == 201
    pat2 = r2.json()
    assert pat2["patient_id"].endswith("-0002")

    # Search works
    searched = pm_client.get("/api/patients?q=Karan", headers=d1_h).json()
    assert len(searched) == 1 and searched[0]["patient_id"] == pat2["patient_id"]

    # TEST 6: Edit patient details
    edited = pm_client.put(
        f"/api/patients/{pat1['patient_id']}",
        json={
            "full_name": "Riya S. Sharma",
            "date_of_birth": "1996-05-10",
            "gender": "Female",
            "clinical_history": "Intermittent headache",
            "symptoms": "Mild dizziness",
        },
        headers=d1_h,
    )
    assert edited.status_code == 200
    assert edited.json()["full_name"] == "Riya S. Sharma"
    assert edited.json()["clinical_history"] == "Intermittent headache"

    # TEST 2: Upload & analyze MRI linked to pat1
    up = pm_client.post("/api/upload", files={"file": ("riya_mri.jpg", make_jpeg(), "image/jpeg")}, headers=d1_h)
    assert up.status_code == 201
    an = pm_client.post(
        "/api/analyze",
        json={
            "upload_id": up.json()["upload_id"],
            "patient_id": pat1["patient_id"],
            "modality": "MRI",
            "scan_type": "Brain MRI T1",
        },
        headers=d1_h,
    )
    assert an.status_code == 200
    scan = an.json()
    assert scan["scan_id"].endswith("-0001")
    assert scan["patient_id"] == pat1["patient_id"]
    assert scan["visualization_available"] is True

    # TEST 3: Patient profile & dashboard stats show linked scan
    prof = pm_client.get(f"/api/patients/{pat1['patient_id']}", headers=d1_h).json()
    assert len(prof["scans"]) == 1 and prof["scans"][0]["scan_id"] == scan["scan_id"]
    prof2 = pm_client.get(f"/api/patients/{pat2['patient_id']}", headers=d1_h).json()
    assert len(prof2["scans"]) == 0

    dash = pm_client.get("/api/doctor/dashboard", headers=d1_h).json()
    assert dash["total_patients"] == 2
    assert dash["total_scans"] == 1
    assert dash["pending_reviews"] == 1

    # TEST 4: One-time secure account linking
    inv = pm_client.post(f"/api/patients/{pat1['patient_id']}/invite", headers=d1_h)
    assert inv.status_code == 200
    code = inv.json()["link_code"]

    linked = pm_client.post("/api/patients/link-account", json={"link_code": code}, headers=p1_h)
    assert linked.status_code == 200
    assert linked.json()["linked"] is True

    # Code cannot be reused
    assert pm_client.post("/api/patients/link-account", json={"link_code": code}, headers=p2_h).status_code == 400

    me = pm_client.get("/api/patient/me", headers=p1_h).json()
    assert me["linked"] is True
    assert len(me["scans"]) == 1 and me["scans"][0]["scan_id"] == scan["scan_id"]

    # TEST 5: Unauthorized access blocked for Doctor 2 & Patient 2
    assert pm_client.get(f"/api/patients/{pat1['patient_id']}", headers=d2_h).status_code == 403
    assert pm_client.get(f"/api/scans/{scan['scan_id']}/report", headers=d2_h).status_code == 403
    assert pm_client.get(f"/api/patients/{pat1['patient_id']}", headers=p2_h).status_code == 403
    assert pm_client.get(f"/api/scans/{scan['scan_id']}/report", headers=p2_h).status_code == 403
    assert pm_client.get("/api/doctor/dashboard", headers=p1_h).status_code == 403

    # TEST 8: Doctor and Patient reports show identical underlying AI results
    doc_rep = pm_client.get(f"/api/scans/{scan['scan_id']}/report", headers=d1_h).json()
    pat_rep = pm_client.get(f"/api/scans/{scan['scan_id']}/report", headers=p1_h).json()
    assert doc_rep["examination"]["patient_id"] == pat1["patient_id"]
    assert doc_rep["examination"]["patient_name"] == "Riya S. Sharma"
    assert doc_rep["prediction"] == pat_rep["prediction"]
    assert doc_rep["confidence"] == pat_rep["confidence"]
    assert doc_rep["flagged_slices"] == pat_rep["flagged_slices"]
    assert doc_rep["slices_analyzed"] == pat_rep["slices_analyzed"]
